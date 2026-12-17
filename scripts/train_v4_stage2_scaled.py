"""Pretrain Stage-2 V4FretboardAssigner on thousands of Guitar Pro tabs + real audio fusion."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from guitar_ml.config import MAX_FRET, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data import TrackRecord, discover_guitarset_tracks, split_tracks_by_player
from guitar_ml.data.alphatex import (
    SymbolicTabTrack,
    load_alphatex_corpus_from_zip,
    rasterize_symbolic_window,
)
from guitar_ml.data.basic_pitch import (
    BASIC_PITCH_FEATURE_DIM,
    BasicPitchExtractor,
    DEFAULT_BASIC_PITCH_ONNX,
    GUITAR_MIN_MIDI,
    GUITAR_NUM_PITCHES,
)
from guitar_ml.data.dataset import _load_track_notes
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.hcqt_dataset import load_or_cache_hcqt_tracks
from guitar_ml.data.idmt import discover_idmt_tracks
from guitar_ml.decoding.fretboard_tracker import FretboardTrackerConfig, track_fretboard_path
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.evaluation.note_events import (
    TabNoteEvent,
    compute_note_event_metrics,
    extract_tab_note_events,
)
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.v3_transcriber import FactorizedOnsetsOffsetsTranscriber
from guitar_ml.models.v4_decoupled import (
    NUM_PLAYABLE_FRETS,
    V4FretboardAssigner,
    V4FretboardConfig,
    compute_pitch_conditioned_assign_loss,
)
from guitar_ml.training.trainer import select_device

# Reuse cached v4 feature loader & helpers cleanly
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_v4_decoupled import (  # noqa: E402
    WINDOW_FRAMES,
    CachedV4Track,
    _discover_egdb_amps,
    _pad_or_slice,
    _shift_stage2_up,
    _targets_to_pitch_and_onset_rolls,
    extract_or_load_v4_tracks,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scale Stage-2 Fretboard Assigner with Guitar Pro tabs.")
    parser.add_argument("--zip-path", type=Path, default=Path("data/hf_guitar_tab/data.zip"))
    parser.add_argument("--max-gp-tracks", type=int, default=6000)
    parser.add_argument("--gp-windows-per-epoch", type=int, default=24000)
    parser.add_argument("--phase1-epochs", type=int, default=6)
    parser.add_argument("--phase2-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--out-checkpoint", type=Path, default=Path("checkpoints/v4_fretboard_scaled.pt"))
    return parser.parse_args()


def _simulate_realistic_pitch_roll(pitch_roll: Tensor, onset_roll: Tensor) -> tuple[Tensor, Tensor]:
    """Perturb clean symbolic pitch rolls so Stage 2 handles real Stage-1 pitch imperfections."""
    # Realistic active confidence (0.65..0.99) + small background noise (0.0..0.06)
    amp = torch.empty_like(pitch_roll).uniform_(0.65, 0.99)
    bg = torch.empty_like(pitch_roll).uniform_(0.0, 0.05)
    # Randomly drop 5% of active pitch bins to mimic real detector misses
    keep = (torch.rand_like(pitch_roll) > 0.05).float()
    noisy_p = torch.where(pitch_roll > 0.5, amp * keep, bg)
    # Occasional stray ghost pitch bin (0.15%)
    ghost = (torch.rand_like(pitch_roll) < 0.0015).float() * torch.empty_like(pitch_roll).uniform_(0.45, 0.75)
    noisy_p = torch.clamp(noisy_p + ghost, 0.0, 1.0)
    noisy_o = torch.clamp(onset_roll * torch.empty_like(onset_roll).uniform_(0.60, 1.0), 0.0, 1.0)
    return noisy_p, noisy_o


class GuitarProSymbolicDataset(Dataset[tuple[Tensor, Tensor, Tensor, Tensor]]):
    """Samples random 4.0-second windows from thousands of real Standard-E Guitar Pro songs."""

    def __init__(
        self,
        tracks: tuple[SymbolicTabTrack, ...],
        samples_per_epoch: int,
        window_frames: int = WINDOW_FRAMES,
        fps: float = 50.0,
    ) -> None:
        self._tracks = tracks
        self._samples = samples_per_epoch
        self._win = window_frames
        self._fps = fps
        self._win_sec = window_frames / fps

    def __len__(self) -> int:
        return self._samples

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        tr = self._tracks[int(torch.randint(0, len(self._tracks), (1,)).item())]
        max_start = max(0.0, tr.duration_sec - self._win_sec)
        start_sec = float(torch.empty(1).uniform_(0.0, max_start).item()) if max_start > 0 else 0.0
        tgt_np, ons_np = rasterize_symbolic_window(tr.notes, start_sec, self._win, self._fps)

        tgt = torch.from_numpy(tgt_np.astype(np.int64))
        ons = torch.from_numpy(ons_np)
        # Random +1..+4 semitone fret-consistent shift for full-neck balance
        if float(torch.rand(1).item()) < 0.35:
            shift = int(torch.randint(1, 5, (1,)).item())
            active = tgt != SILENT_CLASS
            moved = tgt + shift
            overflow = active & (moved > MAX_FRET)
            tgt = torch.where(active & ~overflow, moved, torch.full_like(tgt, SILENT_CLASS))
            ons = torch.where(overflow, torch.zeros_like(ons), ons)

        p_roll, o_roll = _targets_to_pitch_and_onset_rolls(tgt, ons)
        noisy_p, noisy_o = _simulate_realistic_pitch_roll(p_roll, o_roll)
        zero_prefs = torch.zeros((self._win, NUM_STRINGS, NUM_PLAYABLE_FRETS), dtype=torch.float32)
        return noisy_p, noisy_o, zero_prefs, tgt


class MixedSymbolicAndAudioDataset(Dataset[tuple[Tensor, Tensor, Tensor, Tensor]]):
    """50% Universal Guitar Pro symbolic windows + 50% Real Audio windows with v3 string timbre."""

    def __init__(
        self,
        gp_tracks: tuple[SymbolicTabTrack, ...],
        audio_tracks: tuple[CachedV4Track, ...],
        samples_per_epoch: int,
        window_frames: int = WINDOW_FRAMES,
        fps: float = 50.0,
    ) -> None:
        self._gp_ds = GuitarProSymbolicDataset(gp_tracks, samples_per_epoch, window_frames, fps)
        self._audio_tracks = audio_tracks
        self._samples = samples_per_epoch
        self._win = window_frames

        wins: list[tuple[int, int]] = []
        for idx, tr in enumerate(audio_tracks):
            n = len(tr.bp)
            if n < 40:
                continue
            if n < window_frames:
                wins.append((idx, 0))
            else:
                for s in range(0, n - window_frames + 1, 100):
                    wins.append((idx, s))
        self._audio_wins = tuple(wins)

    def __len__(self) -> int:
        return self._samples

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if index % 2 == 0:
            return self._gp_ds[index]

        w_idx = int(torch.randint(0, len(self._audio_wins), (1,)).item())
        tr_idx, s = self._audio_wins[w_idx]
        tr = self._audio_tracks[tr_idx]
        bp = torch.from_numpy(_pad_or_slice(tr.bp, s, self._win).astype(np.float32))
        vp = torch.from_numpy(_pad_or_slice(tr.v3_pitch, s, self._win).astype(np.float32))
        prefs = torch.from_numpy(_pad_or_slice(tr.v3_prefs, s, self._win).astype(np.float32))
        tgt = torch.from_numpy(_pad_or_slice(tr.targets, s, self._win, SILENT_CLASS).astype(np.int64))
        ons = torch.from_numpy(_pad_or_slice(tr.onsets, s, self._win).astype(np.float32))

        if float(torch.rand(1).item()) < 0.45:
            shift = int(torch.randint(1, 6, (1,)).item())
            bp, vp, prefs, tgt, ons = _shift_stage2_up(bp, vp, prefs, tgt, ons, shift)

        # 40% timbre dropout + 25% timbre attenuation so universal GP priors stay active!
        r = float(torch.rand(1).item())
        if r < 0.40:
            prefs = torch.zeros_like(prefs)
        elif r < 0.65:
            scale = float(torch.empty(1).uniform_(0.30, 0.75).item())
            prefs = torch.clamp(prefs * scale + torch.randn_like(prefs) * 0.10, 0.0, 1.0)

        # Feed real blended pitch input (60% BP + 40% v3) mixed with clean GT roll
        if float(torch.rand(1).item()) < 0.60:
            in_p = 0.60 * bp[:, :GUITAR_NUM_PITCHES] + 0.40 * torch.sigmoid(vp)
            in_o = bp[:, GUITAR_NUM_PITCHES:]
        else:
            gt_p, gt_o = _targets_to_pitch_and_onset_rolls(tgt, ons)
            in_p, in_o = _simulate_realistic_pitch_roll(gt_p, gt_o)
        return in_p, in_o, prefs, tgt


@torch.no_grad()
def evaluate_scaled_stage2(
    stage2: V4FretboardAssigner,
    recs: tuple[TrackRecord, ...],
    tracks: tuple[CachedV4Track, ...],
    fps: float,
    device: torch.device,
    use_timbre: bool = True,
    w_bp: float = 0.60,
) -> tuple[float, float, float, float, float, float]:
    """Evaluate Stage 2 with blended (60% BP + 40% v3) pitches (with or without acoustic timbre)."""
    stage2.eval()
    cfg = FretboardTrackerConfig(
        pitch_threshold=0.46,
        onset_pitch_threshold=0.34,
        exit_pitch_threshold=0.32,
        acoustic_weight=2.2,
        acoustic_conf_scale=0.10,
        hand_move_weight=0.25,
        span_weight=0.45,
        same_position_bonus=0.55,
        min_pitch_hold_frames=3,
    )
    preds, tgts, pevs, gevs = [], [], [], []
    offset_sec = 0.0
    for rec, tr in zip(recs, tracks):
        bp_n = tr.bp[:, :GUITAR_NUM_PITCHES].astype(np.float32)
        bp_o = tr.bp[:, GUITAR_NUM_PITCHES:].astype(np.float32)
        v3_p = 1.0 / (1.0 + np.exp(-np.clip(tr.v3_pitch.astype(np.float32), -30, 30)))
        p_all = w_bp * bp_n + (1.0 - w_bp) * v3_p

        a_c = []
        for s in range(0, len(p_all), WINDOW_FRAMES):
            pt = torch.from_numpy(p_all[s : s + WINDOW_FRAMES]).unsqueeze(0).to(device)
            ot = torch.from_numpy(bp_o[s : s + WINDOW_FRAMES]).unsqueeze(0).to(device)
            if use_timbre:
                pr = torch.from_numpy(tr.v3_prefs[s : s + WINDOW_FRAMES].astype(np.float32)).unsqueeze(0).to(device)
            else:
                pr = torch.zeros((1, pt.size(1), NUM_STRINGS, NUM_PLAYABLE_FRETS), device=device)
            a_c.append(stage2(pt, ot, pr)[0].cpu().numpy())

        a_all = np.concatenate(a_c, 0)
        frets = track_fretboard_path(
            p_all, a_all, bp_o, config=cfg, raw_assign_logits=True
        )
        preds.append(frets)
        tgts.append(tr.targets.astype(np.int64))

        str_onsets = 1.0 / (1.0 + np.exp(-np.clip(tr.v3_onset.astype(np.float32), -30, 30)))
        for ev in extract_tab_note_events(frets, str_onsets, fps=fps):
            pevs.append(
                TabNoteEvent(
                    ev.string_index, ev.fret, ev.midi_pitch, ev.onset_frame, ev.offset_frame,
                    ev.onset_sec + offset_sec, ev.offset_sec + offset_sec,
                )
            )
        for n in _load_track_notes(rec.annotation_path):
            gevs.append(
                TabNoteEvent(
                    n.string_index, n.fret, n.midi_pitch, int(round(n.onset_sec * fps)),
                    int(round(n.offset_sec * fps)), n.onset_sec + offset_sec, n.offset_sec + offset_sec,
                )
            )
        offset_sec += len(tr.targets) / fps + 2.0

    fm = compute_frame_metrics(np.concatenate(preds, 0), np.concatenate(tgts, 0))
    nm = compute_note_event_metrics(pevs, gevs)
    return fm.multipitch_f1, fm.tab_f1, fm.tdr, nm.note_pitch_f1, nm.note_tab_f1, nm.note_tdr


def _run_epochs(
    model: V4FretboardAssigner,
    loader: DataLoader[tuple[Tensor, Tensor, Tensor, Tensor]],
    epochs: int,
    lr: float,
    phase_name: str,
    val_recs: tuple[TrackRecord, ...],
    val_tracks: tuple[CachedV4Track, ...],
    fps: float,
    device: torch.device,
    use_timbre_val: bool,
    save_path: Path | None = None,
    cfg: V4FretboardConfig | None = None,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best_tab = -1.0

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tot = 0.0
        for in_p, in_o, prefs, tgt in loader:
            in_p, in_o, prefs, tgt = in_p.to(device), in_o.to(device), prefs.to(device), tgt.to(device)
            opt.zero_grad(set_to_none=True)
            assign = model(in_p, in_o, prefs)
            loss = compute_pitch_conditioned_assign_loss(assign, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        sched.step()
        mp, tab, tdr, _, ntf1, _ = evaluate_scaled_stage2(
            model, val_recs, val_tracks, fps, device, use_timbre=use_timbre_val
        )
        dt = time.perf_counter() - t0
        print(
            f"{phase_name} Epoch {ep:02d}/{epochs:02d} ({dt:.0f}s) | loss={tot/len(loader):.4f} | "
            f"EGDB DI Frame: MP={mp:.3f} Tab={tab:.3f} TDR={tdr:.3f} | Note Tab={ntf1:.3f}",
            flush=True,
        )
        if save_path is not None and cfg is not None and tab > best_tab:
            best_tab = tab
            torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "epoch": ep}, save_path)
    return best_tab


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    device = select_device()

    print(f"Loading up to {args.max_gp_tracks} unique Standard-E Guitar Pro tracks...", flush=True)
    t0 = time.perf_counter()
    gp_tracks = load_alphatex_corpus_from_zip(args.zip_path, max_tracks=args.max_gp_tracks)
    tot_hrs = sum(t.duration_sec for t in gp_tracks) / 3600.0
    print(f"Loaded {len(gp_tracks)} Guitar Pro tracks ({tot_hrs:.1f} hours of tabs) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Load already-cached frozen v3 features (instant!)
    v3_ckpt = torch.load("checkpoints/v3_factorized_conformer.pt", map_location="cpu", weights_only=True)
    hcqt_cfg = HcqtConfig(**v3_ckpt["hcqt_config"])
    conf_cfg = ConformerConfig(**v3_ckpt["conformer_config"])
    v3_model = FactorizedOnsetsOffsetsTranscriber(
        hcqt_cfg, conf_cfg, aux_pitch_dim=BASIC_PITCH_FEATURE_DIM
    ).to(device)
    v3_model.load_state_dict(v3_ckpt["state_dict"])
    v3_model.eval()
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=hcqt_cfg.frame_rate_hz)

    gs_tr_r, gs_val_r = split_tracks_by_player(discover_guitarset_tracks(Path("data/guitarset")), "05")
    egdb_di = discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI")
    egdb_tr_r = tuple(r for r in egdb_di if r.player_id == "egdb_train")
    egdb_val_r = tuple(r for r in egdb_di if r.player_id == "egdb_val")
    egdb_amps_r = _discover_egdb_amps(Path("data/egdb"))
    idmt_r = discover_idmt_tracks(Path("data/idmt_smt_guitar"))
    egset_r = tuple(
        TrackRecord(f"egset12_{w.stem}", "egset12", w, w.with_suffix(".jams"))
        for w in sorted(Path("data/egset12").glob("*.wav"))
        if w.with_suffix(".jams").exists()
    )

    def load_v4(recs: tuple[TrackRecord, ...], label: str) -> tuple[CachedV4Track, ...]:
        hcqt_tr = load_or_cache_hcqt_tracks(recs, Path("data/cache_hcqt_50hz"), hcqt_cfg, bp_ext, label)
        return extract_or_load_v4_tracks(v3_model, hcqt_tr, Path("data/cache_v4_features"), device, f"v4 {label}")

    gs_tr = load_v4(gs_tr_r, "GuitarSet tr")
    gs_val = load_v4(gs_val_r, "GuitarSet p05")
    egdb_tr = load_v4(egdb_tr_r, "EGDB DI tr")
    egdb_val = load_v4(egdb_val_r, "EGDB DI val")
    egdb_amps = load_v4(egdb_amps_r, "EGDB Amps")
    idmt_tr = load_v4(idmt_r, "IDMT Elec")
    egset_val = load_v4(egset_r, "EGSet12")

    audio_train = gs_tr + (egdb_tr * 2) + egdb_amps + idmt_tr
    cfg = V4FretboardConfig()
    model = V4FretboardAssigner(cfg).to(device)
    fps = hcqt_cfg.frame_rate_hz

    print("\n=== PHASE 1: Universal Guitar Pro Pretraining (Zero Audio Timbre) ===", flush=True)
    gp_ds = GuitarProSymbolicDataset(gp_tracks, args.gp_windows_per_epoch, WINDOW_FRAMES, fps)
    gp_loader = DataLoader(gp_ds, batch_size=args.batch_size, shuffle=True)
    _run_epochs(
        model, gp_loader, args.phase1_epochs, lr=1.2e-3, phase_name="Phase1-GP",
        val_recs=egdb_val_r, val_tracks=egdb_val, fps=fps, device=device, use_timbre_val=False,
    )

    print("\n--- After Phase 1: Pure Symbolic (Zero Audio Timbre) Evaluation ---", flush=True)
    for name, recs, trks in [("EGDB Clean DI", egdb_val_r, egdb_val), ("EGSet12", egset_r, egset_val), ("GuitarSet p05", gs_val_r, gs_val)]:
        mp, tab, tdr, npf1, ntf1, ntdr = evaluate_scaled_stage2(model, recs, trks, fps, device, use_timbre=False)
        print(f"  [Pure Symbolic {name:14s}] Frame MP={mp:.3f} Tab={tab:.3f} TDR={tdr:.3f} | Note Tab={ntf1:.3f} TDR={ntdr:.3f}", flush=True)

    print("\n=== PHASE 2: Joint 50% Guitar Pro + 50% Real Audio Timbre Fine-Tuning ===", flush=True)
    mix_ds = MixedSymbolicAndAudioDataset(gp_tracks, audio_train, args.gp_windows_per_epoch, WINDOW_FRAMES, fps)
    mix_loader = DataLoader(mix_ds, batch_size=args.batch_size, shuffle=True)
    _run_epochs(
        model, mix_loader, args.phase2_epochs, lr=6e-4, phase_name="Phase2-Mix",
        val_recs=egdb_val_r, val_tracks=egdb_val, fps=fps, device=device,
        use_timbre_val=True, save_path=args.out_checkpoint, cfg=cfg,
    )

    best = torch.load(args.out_checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(best["state_dict"])
    print("\n=== FINAL 6,000-SONG SCALED v4 STAGE 2 3-BENCHMARK REPORT ===", flush=True)
    for name, recs, trks in [("EGDB Clean DI", egdb_val_r, egdb_val), ("EGSet12 Electric", egset_r, egset_val), ("GuitarSet p05", gs_val_r, gs_val)]:
        mp_s, tab_s, tdr_s, _, ntf1_s, _ = evaluate_scaled_stage2(model, recs, trks, fps, device, use_timbre=False)
        mp_a, tab_a, tdr_a, npf1_a, ntf1_a, ntdr_a = evaluate_scaled_stage2(model, recs, trks, fps, device, use_timbre=True, w_bp=0.60)
        mp_b, tab_b, tdr_b, npf1_b, ntf1_b, ntdr_b = evaluate_scaled_stage2(model, recs, trks, fps, device, use_timbre=True, w_bp=0.50)
        print(f"\n[{name}]", flush=True)
        print(f"  Pure Symbolic (no timbre): Frame Tab={tab_s:.3f} TDR={tdr_s:.3f} | Note Tab={ntf1_s:.3f}", flush=True)
        print(f"  60BP/40v3 + Scaled S2    : Frame MP={mp_a:.3f} Tab={tab_a:.3f} TDR={tdr_a:.3f} | Note Pitch={npf1_a:.3f} Tab={ntf1_a:.3f} TDR={ntdr_a:.3f}", flush=True)
        print(f"  50BP/50v3 + Scaled S2    : Frame MP={mp_b:.3f} Tab={tab_b:.3f} TDR={tdr_b:.3f} | Note Pitch={npf1_b:.3f} Tab={ntf1_b:.3f} TDR={ntdr_b:.3f}", flush=True)


if __name__ == "__main__":
    main()
