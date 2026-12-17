"""Train and benchmark v4 Decoupled Stage 1 (Pitch Combiner) + Stage 2 (Fretboard Assigner)."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from guitar_ml.config import MAX_FRET, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data import TrackRecord, discover_guitarset_tracks, split_tracks_by_player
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
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack, load_or_cache_hcqt_tracks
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
    V4PitchCombiner,
    V4PitchConfig,
    compute_pitch_conditioned_assign_loss,
    extract_relative_string_prefs,
)
from guitar_ml.training.trainer import select_device

WINDOW_FRAMES: int = 200


@dataclass(frozen=True)
class CachedV4Track:
    """Pre-extracted frozen v3 + BasicPitch features for ultra-fast Stage 1 & Stage 2 training."""

    track_id: str
    bp: np.ndarray  # [T, 98] float16
    v3_pitch: np.ndarray  # [T, 49] float16
    v3_onset: np.ndarray  # [T, 6] float16
    v3_offset: np.ndarray  # [T, 6] float16
    v3_prefs: np.ndarray  # [T, 6, 20] float16
    targets: np.ndarray  # [T, 6] int8
    onsets: np.ndarray  # [T, 6] float16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train v4 Decoupled Stage 1 + Stage 2.")
    parser.add_argument("--v3-checkpoint", type=Path, default=Path("checkpoints/v3_factorized_conformer.pt"))
    parser.add_argument("--pitch-out", type=Path, default=Path("checkpoints/v4_pitch_combiner.pt"))
    parser.add_argument("--fret-out", type=Path, default=Path("checkpoints/v4_fretboard_assigner.pt"))
    parser.add_argument("--hcqt-cache", type=Path, default=Path("data/cache_hcqt_50hz"))
    parser.add_argument("--v4-cache", type=Path, default=Path("data/cache_v4_features"))
    parser.add_argument("--stage1-epochs", type=int, default=12)
    parser.add_argument("--stage2-epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def _targets_to_pitch_and_onset_rolls(
    targets: Tensor, onsets: Tensor
) -> tuple[Tensor, Tensor]:
    """Convert [T, 6] targets & onsets into [T, 49] pitch activity and pitch onset rolls."""
    num_frames = targets.size(0)
    pitch_roll = torch.zeros((num_frames, GUITAR_NUM_PITCHES), dtype=torch.float32)
    onset_roll = torch.zeros((num_frames, GUITAR_NUM_PITCHES), dtype=torch.float32)
    for s in range(NUM_STRINGS):
        active = targets[:, s] != SILENT_CLASS
        if not bool(active.any()):
            continue
        rows = torch.nonzero(active, as_tuple=False).squeeze(-1)
        p_idx = targets[rows, s].long() + STANDARD_TUNING_MIDI[s] - GUITAR_MIN_MIDI
        valid = (p_idx >= 0) & (p_idx < GUITAR_NUM_PITCHES)
        rows, p_idx = rows[valid], p_idx[valid]
        pitch_roll[rows, p_idx] = 1.0
        onset_roll[rows, p_idx] = torch.maximum(onset_roll[rows, p_idx], onsets[rows, s])
    return pitch_roll, onset_roll


@torch.no_grad()
def extract_or_load_v4_tracks(
    v3_model: FactorizedOnsetsOffsetsTranscriber,
    tracks: tuple[CachedHcqtTrack, ...],
    cache_dir: Path,
    device: torch.device,
    desc: str,
) -> tuple[CachedV4Track, ...]:
    """Run frozen v3 once per track and cache compact float16 Stage-1/2 inputs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: list[CachedV4Track] = []
    for tr in tqdm(tracks, desc=desc, leave=False):
        path = cache_dir / f"{tr.track_id}.npz"
        if path.exists():
            with np.load(path) as d:
                out.append(
                    CachedV4Track(
                        tr.track_id,
                        d["bp"],
                        d["v3_pitch"],
                        d["v3_onset"],
                        d["v3_offset"],
                        d["v3_prefs"],
                        d["targets"],
                        d["onsets"],
                    )
                )
            continue

        vp_c, von_c, voff_c, pref_c = [], [], [], []
        for s in range(0, len(tr.hcqt), WINDOW_FRAMES):
            h = torch.from_numpy(tr.hcqt[s : s + WINDOW_FRAMES].astype(np.float32)).unsqueeze(0).to(device)
            b = torch.from_numpy(tr.basic_pitch[s : s + WINDOW_FRAMES].astype(np.float32)).unsqueeze(0).to(device)
            res = v3_model(h, b)
            vp_c.append(res.pitch_logits[0].cpu().numpy().astype(np.float16))
            von_c.append(res.onset_logits[0].cpu().numpy().astype(np.float16))
            voff_c.append(res.offset_logits[0].cpu().numpy().astype(np.float16))
            prefs = extract_relative_string_prefs(res.frame_logits[0]).cpu().numpy().astype(np.float16)
            pref_c.append(prefs)

        item = CachedV4Track(
            track_id=tr.track_id,
            bp=tr.basic_pitch.astype(np.float16),
            v3_pitch=np.concatenate(vp_c, 0),
            v3_onset=np.concatenate(von_c, 0),
            v3_offset=np.concatenate(voff_c, 0),
            v3_prefs=np.concatenate(pref_c, 0),
            targets=tr.targets.astype(np.int8),
            onsets=tr.onsets.astype(np.float16),
        )
        np.savez_compressed(
            path,
            bp=item.bp,
            v3_pitch=item.v3_pitch,
            v3_onset=item.v3_onset,
            v3_offset=item.v3_offset,
            v3_prefs=item.v3_prefs,
            targets=item.targets,
            onsets=item.onsets,
        )
        out.append(item)
    return tuple(out)


def _pad_or_slice(arr: np.ndarray, start: int, length: int, pad_val: float = 0.0) -> np.ndarray:
    chunk = arr[start : start + length]
    if len(chunk) >= length:
        return chunk
    pad_spec = [(0, length - len(chunk))] + [(0, 0)] * (chunk.ndim - 1)
    return np.pad(chunk, pad_spec, constant_values=pad_val)


class V4FeatureWindowDataset(Dataset[tuple[Tensor, ...]]):
    """Windowed dataset serving pre-extracted v3+BasicPitch features with modality dropout."""

    def __init__(
        self,
        tracks: tuple[CachedV4Track, ...],
        window_frames: int = WINDOW_FRAMES,
        hop_frames: int = 100,
        augment_stage: int = 0,
    ) -> None:
        self._tracks = tracks
        self._win = window_frames
        self._aug = augment_stage
        windows: list[tuple[int, int]] = []
        for idx, tr in enumerate(tracks):
            n = len(tr.bp)
            if n < 40:
                continue
            if n < window_frames:
                windows.append((idx, 0))
            else:
                for s in range(0, n - window_frames + 1, hop_frames):
                    windows.append((idx, s))
        self._windows = tuple(windows)

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, idx: int) -> tuple[Tensor, ...]:
        tr_idx, s = self._windows[idx]
        tr = self._tracks[tr_idx]
        bp = torch.from_numpy(_pad_or_slice(tr.bp, s, self._win).astype(np.float32))
        vp = torch.from_numpy(_pad_or_slice(tr.v3_pitch, s, self._win).astype(np.float32))
        von = torch.from_numpy(_pad_or_slice(tr.v3_onset, s, self._win).astype(np.float32))
        voff = torch.from_numpy(_pad_or_slice(tr.v3_offset, s, self._win).astype(np.float32))
        prefs = torch.from_numpy(_pad_or_slice(tr.v3_prefs, s, self._win).astype(np.float32))
        tgt = torch.from_numpy(_pad_or_slice(tr.targets, s, self._win, SILENT_CLASS).astype(np.int64))
        ons = torch.from_numpy(_pad_or_slice(tr.onsets, s, self._win).astype(np.float32))

        if self._aug == 1:
            bp, vp, von, voff = _augment_stage1(bp, vp, von, voff)
        elif self._aug == 2:
            bp, vp, prefs, tgt, ons = _augment_stage2(bp, vp, prefs, tgt, ons)

        pitch_roll, onset_roll = _targets_to_pitch_and_onset_rolls(tgt, ons)
        return bp, vp, von, voff, prefs, tgt, pitch_roll, onset_roll


def _augment_stage1(
    bp: Tensor, vp: Tensor, von: Tensor, voff: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Simulate unseen-guitar v3 drop / under-confidence so Stage 1 never ignores BasicPitch."""
    r = float(torch.rand(1).item())
    if r < 0.35:
        # Full v3 modality dropout: must succeed from BasicPitch alone!
        vp = torch.zeros_like(vp)
        von = torch.zeros_like(von)
        voff = torch.zeros_like(voff)
    elif r < 0.65:
        # Unseen bright-pickup recall suppression (like EGSet12): v3 logits shifted negative.
        shift = float(torch.empty(1).uniform_(1.0, 3.5).item())
        vp = vp - shift + torch.randn_like(vp) * 0.4
    elif r < 0.85:
        # Mild BasicPitch level jitter so combiner balances both streams cleanly.
        scale = float(torch.empty(1).uniform_(0.78, 1.15).item())
        bp = torch.clamp(bp * scale, 0.0, 1.0)
    return bp, vp, von, voff


def _augment_stage2(
    bp: Tensor, vp: Tensor, prefs: Tensor, tgt: Tensor, ons: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Fret-consistent +1..+5 shift + 45% timbre dropout so Stage 2 masters chord shapes."""
    if float(torch.rand(1).item()) < 0.50:
        shift = int(torch.randint(1, 6, (1,)).item())
        bp, vp, prefs, tgt, ons = _shift_stage2_up(bp, vp, prefs, tgt, ons, shift)

    r = float(torch.rand(1).item())
    if r < 0.45:
        prefs = torch.zeros_like(prefs)
    elif r < 0.70:
        scale = float(torch.empty(1).uniform_(0.25, 0.70).item())
        prefs = torch.clamp(prefs * scale + torch.randn_like(prefs) * 0.12, 0.0, 1.0)
    return bp, vp, prefs, tgt, ons


def _shift_stage2_up(
    bp: Tensor, vp: Tensor, prefs: Tensor, tgt: Tensor, ons: Tensor, semitones: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    n_p = GUITAR_NUM_PITCHES
    s_bp = torch.zeros_like(bp)
    s_bp[:, semitones:n_p] = bp[:, : n_p - semitones]
    s_bp[:, n_p + semitones :] = bp[:, n_p : 2 * n_p - semitones]
    s_vp = torch.full_like(vp, -4.0)
    s_vp[:, semitones:] = vp[:, :-semitones]

    s_prefs = torch.zeros_like(prefs)
    s_prefs[:, :, semitones:] = prefs[:, :, :-semitones]

    active = tgt != SILENT_CLASS
    moved = tgt + semitones
    overflow = active & (moved > MAX_FRET)
    s_tgt = torch.where(active & ~overflow, moved, torch.full_like(tgt, SILENT_CLASS))
    s_ons = torch.where(overflow, torch.zeros_like(ons), ons)
    return s_bp, s_vp, s_prefs, s_tgt, s_ons


def _eval_stage1_mp(
    model: V4PitchCombiner, tracks: tuple[CachedV4Track, ...], device: torch.device
) -> tuple[float, float]:
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for tr in tracks:
            preds = []
            for s in range(0, len(tr.bp), WINDOW_FRAMES):
                bp = torch.from_numpy(tr.bp[s : s + WINDOW_FRAMES].astype(np.float32)).unsqueeze(0).to(device)
                vp = torch.from_numpy(tr.v3_pitch[s : s + WINDOW_FRAMES].astype(np.float32)).unsqueeze(0).to(device)
                von = torch.from_numpy(tr.v3_onset[s : s + WINDOW_FRAMES].astype(np.float32)).unsqueeze(0).to(device)
                voff = torch.from_numpy(tr.v3_offset[s : s + WINDOW_FRAMES].astype(np.float32)).unsqueeze(0).to(device)
                preds.append(torch.sigmoid(model(bp, vp, von, voff).pitch_logits[0]).cpu().numpy())
            p_prob = np.concatenate(preds, 0)
            gt_roll, _ = _targets_to_pitch_and_onset_rolls(
                torch.from_numpy(tr.targets.astype(np.int64)),
                torch.from_numpy(tr.onsets.astype(np.float32)),
            )
            gt = gt_roll.numpy() > 0.5
            pr = p_prob >= 0.45
            tp += int((pr & gt).sum())
            fp += int((pr & ~gt).sum())
            fn += int((~pr & gt).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return 2 * prec * rec / max(1e-9, prec + rec), rec


def train_stage1(
    train_tracks: tuple[CachedV4Track, ...],
    val_tracks: tuple[CachedV4Track, ...],
    out_path: Path,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> V4PitchCombiner:
    cfg = V4PitchConfig()
    model = V4PitchCombiner(cfg).to(device)
    ds = V4FeatureWindowDataset(train_tracks, hop_frames=100, augment_stage=1)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    pitch_bce = nn.BCEWithLogitsLoss()
    onset_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([8.0], device=device))

    params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Stage 1 V4PitchCombiner ({params:,} params, {len(ds)} windows) ===", flush=True)
    best_f1 = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for bp, vp, von, voff, _, _, p_roll, o_roll in loader:
            bp, vp, von, voff = bp.to(device), vp.to(device), von.to(device), voff.to(device)
            p_roll, o_roll = p_roll.to(device), o_roll.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(bp, vp, von, voff)
            loss = pitch_bce(out.pitch_logits, p_roll) + 0.4 * onset_bce(out.pitch_onset_logits, o_roll)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        sched.step()
        val_f1, val_r = _eval_stage1_mp(model, val_tracks, device)
        print(
            f"Stage1 Epoch {ep:02d}/{epochs:02d} | loss={tot/len(loader):.4f} | "
            f"EGDB DI MP F1={val_f1:.3f} (R={val_r:.3f}) | skip=({model._bp_skip.item():.2f}, {model._v3_skip.item():.2f})",
            flush=True,
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "epoch": ep}, out_path)

    best = torch.load(out_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["state_dict"])
    return model


@torch.no_grad()
def evaluate_v4_pipeline(
    stage1: V4PitchCombiner,
    stage2: V4FretboardAssigner,
    recs: tuple[TrackRecord, ...],
    tracks: tuple[CachedV4Track, ...],
    fps: float,
    device: torch.device,
    causal: bool = False,
) -> tuple[float, float, float, float, float, float]:
    stage1.eval()
    stage2.eval()
    cfg = FretboardTrackerConfig(
        pitch_threshold=0.46,
        onset_pitch_threshold=0.34,
        exit_pitch_threshold=0.32,
        acoustic_weight=4.5,
        acoustic_conf_scale=0.10,
        hand_move_weight=0.25,
        span_weight=0.45,
        same_position_bonus=0.55,
        min_pitch_hold_frames=3,
    )
    preds, tgts, pevs, gevs = [], [], [], []
    offset_sec = 0.0
    for rec, tr in zip(recs, tracks):
        p_c, po_c, a_c = [], [], []
        for s in range(0, len(tr.bp), WINDOW_FRAMES):
            bp = torch.from_numpy(tr.bp[s : s + WINDOW_FRAMES].astype(np.float32)).unsqueeze(0).to(device)
            vp = torch.from_numpy(tr.v3_pitch[s : s + WINDOW_FRAMES].astype(np.float32)).unsqueeze(0).to(device)
            von = torch.from_numpy(tr.v3_onset[s : s + WINDOW_FRAMES].astype(np.float32)).unsqueeze(0).to(device)
            voff = torch.from_numpy(tr.v3_offset[s : s + WINDOW_FRAMES].astype(np.float32)).unsqueeze(0).to(device)
            prefs = torch.from_numpy(tr.v3_prefs[s : s + WINDOW_FRAMES].astype(np.float32)).unsqueeze(0).to(device)

            out1 = stage1(bp, vp, von, voff)
            p_prob = torch.sigmoid(out1.pitch_logits)
            po_prob = torch.sigmoid(out1.pitch_onset_logits)
            assign = stage2(p_prob, po_prob, prefs)
            p_c.append(p_prob[0].cpu().numpy())
            po_c.append(po_prob[0].cpu().numpy())
            a_c.append(assign[0].cpu().numpy())

        p_all = np.concatenate(p_c, 0)
        po_all = np.concatenate(po_c, 0)
        a_all = np.concatenate(a_c, 0)
        # Pad silent class logit with low constant so FretboardPathTracker uses Stage-2 scores cleanly.
        padded_logits = np.concatenate(
            [a_all, np.full((len(a_all), NUM_STRINGS, 1), -6.0, dtype=np.float32)], axis=-1
        )
        frets = track_fretboard_path(p_all, padded_logits, po_all, config=cfg, causal_only=causal)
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


def train_stage2(
    stage1: V4PitchCombiner,
    train_tracks: tuple[CachedV4Track, ...],
    val_recs: tuple[TrackRecord, ...],
    val_tracks: tuple[CachedV4Track, ...],
    out_path: Path,
    epochs: int,
    batch_size: int,
    fps: float,
    device: torch.device,
) -> V4FretboardAssigner:
    cfg = V4FretboardConfig()
    model = V4FretboardAssigner(cfg).to(device)
    ds = V4FeatureWindowDataset(train_tracks, hop_frames=100, augment_stage=2)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    stage1.eval()
    params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Stage 2 V4FretboardAssigner ({params:,} params, {len(ds)} windows) ===", flush=True)
    best_tab = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for bp, vp, von, voff, prefs, tgt, gt_p, gt_o in loader:
            bp, vp, von, voff = bp.to(device), vp.to(device), von.to(device), voff.to(device)
            prefs, tgt = prefs.to(device), tgt.to(device)
            gt_p, gt_o = gt_p.to(device), gt_o.to(device)

            # Mix clean GT pitches with real Stage-1 outputs (50/50) for exposure robustness.
            with torch.no_grad():
                out1 = stage1(bp, vp, von, voff)
                s1_p = torch.sigmoid(out1.pitch_logits)
                s1_o = torch.sigmoid(out1.pitch_onset_logits)
            use_gt = (torch.rand((bp.size(0), 1, 1), device=device) < 0.45).float()
            in_p = use_gt * gt_p + (1.0 - use_gt) * s1_p
            in_o = use_gt * gt_o + (1.0 - use_gt) * s1_o

            opt.zero_grad(set_to_none=True)
            assign = model(in_p, in_o, prefs)
            loss = compute_pitch_conditioned_assign_loss(assign, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        sched.step()

        mp, tab, tdr, npf1, ntf1, ntdr = evaluate_v4_pipeline(
            stage1, model, val_recs, val_tracks, fps, device
        )
        print(
            f"Stage2 Epoch {ep:02d}/{epochs:02d} | loss={tot/len(loader):.4f} | "
            f"EGDB DI Frame: MP={mp:.3f} Tab={tab:.3f} TDR={tdr:.3f} | Note Tab={ntf1:.3f}",
            flush=True,
        )
        if tab > best_tab:
            best_tab = tab
            torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "epoch": ep}, out_path)

    best = torch.load(out_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["state_dict"])
    return model


def _discover_egdb_amps(egdb_root: Path) -> tuple[TrackRecord, ...]:
    extra: list[TrackRecord] = []
    for subdir in ("audio_Ftwin", "audio_JCjazz"):
        if (egdb_root / subdir).exists():
            recs = discover_egdb_tracks(egdb_root, audio_subdir=subdir)
            extra.extend(r for r in recs if r.player_id == "egdb_train")
    return tuple(extra)


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    device = select_device()

    v3_ckpt = torch.load(args.v3_checkpoint, map_location="cpu", weights_only=True)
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
        hcqt_tr = load_or_cache_hcqt_tracks(recs, args.hcqt_cache, hcqt_cfg, bp_ext, label)
        return extract_or_load_v4_tracks(v3_model, hcqt_tr, args.v4_cache, device, f"v4 {label}")

    gs_tr = load_v4(gs_tr_r, "GuitarSet tr")
    gs_val = load_v4(gs_val_r, "GuitarSet p05")
    egdb_tr = load_v4(egdb_tr_r, "EGDB DI tr")
    egdb_val = load_v4(egdb_val_r, "EGDB DI val")
    egdb_amps = load_v4(egdb_amps_r, "EGDB Amps")
    idmt_tr = load_v4(idmt_r, "IDMT Elec")
    egset_val = load_v4(egset_r, "EGSet12")

    train_tracks = gs_tr + (egdb_tr * 2) + egdb_amps + idmt_tr
    stage1 = train_stage1(train_tracks, egdb_val, args.pitch_out, args.stage1_epochs, args.batch_size, device)
    stage2 = train_stage2(
        stage1, train_tracks, egdb_val_r, egdb_val, args.fret_out,
        args.stage2_epochs, args.batch_size, hcqt_cfg.frame_rate_hz, device,
    )

    print("\n=== FINAL v4 DECOUPLED (STAGE 1 -> STAGE 2) 3-BENCHMARK REPORT ===", flush=True)
    for name, recs, trks in [
        ("EGDB Clean DI", egdb_val_r, egdb_val),
        ("EGSet12 Electric", egset_r, egset_val),
        ("GuitarSet (p05)", gs_val_r, gs_val),
    ]:
        s1_f1, s1_r = _eval_stage1_mp(stage1, trks, device)
        mp, tab, tdr, npf1, ntf1, ntdr = evaluate_v4_pipeline(
            stage1, stage2, recs, trks, hcqt_cfg.frame_rate_hz, device, causal=False
        )
        mp_c, tab_c, tdr_c, _, ntf1_c, _ = evaluate_v4_pipeline(
            stage1, stage2, recs, trks, hcqt_cfg.frame_rate_hz, device, causal=True
        )
        print(
            f"[{name:16s}] Stage1 MP={s1_f1:.3f}(R={s1_r:.3f}) | "
            f"Viterbi: Frame MP={mp:.3f} Tab={tab:.3f} TDR={tdr:.3f} · Note Pitch={npf1:.3f} Tab={ntf1:.3f} TDR={ntdr:.3f} | "
            f"Causal: Frame Tab={tab_c:.3f} Note Tab={ntf1_c:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
