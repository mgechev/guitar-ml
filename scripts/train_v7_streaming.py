"""v7 Streaming Semitone-Axial Conformer trainer (Desktop GPU, real-time causal, no BasicPitch)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS
from guitar_ml.data import discover_guitarset_tracks, split_tracks_by_player
from guitar_ml.data.basic_pitch import GUITAR_NUM_PITCHES
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.guitartechs import discover_guitartechs_tracks
from guitar_ml.data.idmt import discover_idmt_tracks
from guitar_ml.data.v7_augment import V7AugmentConfig
from guitar_ml.data.v7_dataset import V7CachedTrack, V7WindowDataset, load_v7_cached_track
from guitar_ml.data.v7_features import V7FeatureConfig
from guitar_ml.decoding.ergonomic import ErgonomicDecodeConfig
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.evaluation.note_events import compute_note_event_metrics, extract_tab_note_events
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v7_streaming import V7StreamingSemitoneTranscriber
from guitar_ml.training import select_device
from guitar_ml.training.v3_trainer import V3DecodeConfig, decode_v3_offset_ergonomic
from guitar_ml.training.v6_losses import build_class_weights
from guitar_ml.training.v7_losses import V7LossConfig, compute_v7_total_loss
from scripts.train_v3_transcriber import _discover_egdb_clean_amps, _discover_egset12_tracks
from scripts.train_v5_multiguitar import _measure_open_string_shift, _sigmoid

V7_PRESETS = {
    "medium": {
        "conformer": V7ConformerConfig(d_model=256, num_heads=8, num_layers=6, dropout=0.18),
        "conv_channels": (48, 64),
        "freq_gru_layers": 2,
        "freq_gru_hidden": 48,
        "per_pitch_dim": 32,
    },
    "large": {
        "conformer": V7ConformerConfig(d_model=320, num_heads=8, num_layers=8, dropout=0.20),
        "conv_channels": (64, 96),
        "freq_gru_layers": 2,
        "freq_gru_hidden": 64,
        "per_pitch_dim": 40,
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train v7 Streaming Semitone-Axial Conformer.")
    p.add_argument("--arch", choices=("medium", "large"), default="large")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hop-frames", type=int, default=180)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--wd", type=float, default=2e-4)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/v7_semitone_large.pt"))
    p.add_argument("--warm-start", type=Path, default=None)
    p.add_argument("--no-synthtab", action="store_true")
    p.add_argument("--no-guitartechs", action="store_true")
    p.add_argument("--no-ir", action="store_true")
    return p.parse_args()


class ModelEMA:
    """Exponential Moving Average shadow weights."""

    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ep, p in zip(self.ema.parameters(), model.parameters()):
            ep.mul_(self.decay).add_(p, alpha=1.0 - self.decay)
        for eb, b in zip(self.ema.buffers(), model.buffers()):
            eb.copy_(b)


def _load_ids(ids: list[str], cache_dir: Path) -> tuple[V7CachedTrack, ...]:
    tracks = [load_v7_cached_track(tid, cache_dir) for tid in ids]
    return tuple(t for t in tracks if t is not None)


def _load_v7_splits(
    cache_dir: Path, include_synth: bool, include_gtechs: bool, include_ir: bool
) -> dict[str, tuple[V7CachedTrack, ...]]:
    gs_tr, gs_va = split_tracks_by_player(discover_guitarset_tracks(Path("data/guitarset")), val_player_id="05")
    egdb_di = discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI")
    egdb_tr = [r.track_id for r in egdb_di if r.player_id == "egdb_train"]
    egdb_va = [r.track_id for r in egdb_di if r.player_id == "egdb_val"]
    egdb_amps = [r.track_id for r in _discover_egdb_clean_amps(Path("data/egdb"))]
    idmt = [r.track_id for r in discover_idmt_tracks(Path("data/idmt_smt_guitar"))]
    egset12 = [r.track_id for r in _discover_egset12_tracks(Path("data/egset12"))]

    gaps_m = json.loads(Path("data/gaps/manifest.json").read_text())
    gaps_tr = [f"gaps_{e['id']}" for e in gaps_m.get("train", [])]
    gaps_te = [f"gaps_{e['id']}" for e in gaps_m.get("test", [])]
    gaps_te_full = [f"gaps_{e['id']}" for e in gaps_m.get("test_full", [])]

    synth_tr: list[str] = []
    if include_synth and Path("data/synthtab/manifest.json").exists():
        sm = json.loads(Path("data/synthtab/manifest.json").read_text())
        synth_tr = [f"gaps_{e['id']}" for e in sm.get("train", [])]

    gtechs_tr: list[str] = []
    if include_gtechs:
        gtechs_tr = [r.track_id for r in discover_guitartechs_tracks(Path("data/guitartechs"), perspectives=("di", "amp", "exo"))]

    ir_tr: list[str] = []
    ir_manifest = cache_dir / "ir_manifest.json"
    if include_ir and ir_manifest.exists():
        ir_tr = json.loads(ir_manifest.read_text()).get("train", [])

    return {
        "gs_train": _load_ids([r.track_id for r in gs_tr], cache_dir),
        "gs_val": _load_ids([r.track_id for r in gs_va], cache_dir),
        "egdb_di_train": _load_ids(egdb_tr, cache_dir),
        "egdb_di_val": _load_ids(egdb_va, cache_dir),
        "egdb_amp_train": _load_ids(egdb_amps, cache_dir),
        "idmt_train": _load_ids(idmt, cache_dir),
        "egset12_val": _load_ids(egset12, cache_dir),
        "gaps_train": _load_ids(gaps_tr, cache_dir),
        "gaps_test": _load_ids(gaps_te, cache_dir),
        "gaps_test_full": _load_ids(gaps_te_full, cache_dir),
        "synth_train": _load_ids(synth_tr, cache_dir),
        "gtechs_train": _load_ids(gtechs_tr, cache_dir),
        "ir_train": _load_ids(ir_tr, cache_dir),
    }


@torch.no_grad()
def predict_v7_track(
    model: nn.Module,
    track: V7CachedTrack,
    device: torch.device,
    window: int = 200,
    stride: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal chunked-lookahead (`80 ms`) sliding-window inference across a full track."""
    model.eval()
    total = track.hspec.shape[0]
    f_sum = np.zeros((total, NUM_STRINGS, 21), dtype=np.float32)
    on_sum = np.zeros((total, NUM_STRINGS), dtype=np.float32)
    off_sum = np.zeros((total, NUM_STRINGS), dtype=np.float32)
    p_sum = np.zeros((total, GUITAR_NUM_PITCHES), dtype=np.float32)
    counts = np.zeros((total, 1), dtype=np.float32)

    starts = list(range(0, max(1, total - window + 1), stride))
    if starts[-1] + window < total:
        starts.append(max(0, total - window))

    for s in starts:
        e = min(total, s + window)
        hs = torch.from_numpy(track.hspec[s:e].astype(np.float32)).unsqueeze(0).to(device)
        lm = torch.from_numpy(track.logmel[s:e].astype(np.float32)).unsqueeze(0).to(device)
        tn = torch.from_numpy(track.tone[s:e].astype(np.float32)).unsqueeze(0).to(device)
        out = model(hs, lm, tn, causal_chunked=True)
        # In causal mode, later frames in each window have fuller past history; downweight first 30 frames except at s==0
        length = e - s
        w = np.ones(length, dtype=np.float32)
        if s > 0 and length > 40:
            w[:40] = np.linspace(0.2, 1.0, 40, dtype=np.float32)
        if e < total and length > 16:
            w[-8:] = np.linspace(1.0, 0.2, 8, dtype=np.float32)
        f_sum[s:e] += out.frame_logits[0].cpu().numpy() * w[:, None, None]
        on_sum[s:e] += out.onset_logits[0].cpu().numpy() * w[:, None]
        off_sum[s:e] += out.offset_logits[0].cpu().numpy() * w[:, None]
        p_sum[s:e] += out.pitch_logits[0].cpu().numpy() * w[:, None]
        counts[s:e] += w[:, None]

    counts = np.maximum(counts, 1e-6)
    return f_sum / counts[:, :, None], on_sum / counts, off_sum / counts, p_sum / counts


def _aggregate_note_metrics(
    preds: list[np.ndarray],
    onset_logits: list[np.ndarray],
    tracks: tuple[V7CachedTrack, ...],
) -> tuple[float, float]:
    all_pe, all_ge = [], []
    t_offset = 0.0
    for pr, onl, tr in zip(preds, onset_logits, tracks):
        pe = extract_tab_note_events(pr, _sigmoid(onl), fps=50.0)
        ge = extract_tab_note_events(tr.targets.astype(np.int64), tr.onsets.astype(np.float32), fps=50.0)
        for ev in pe:
            all_pe.append(type(ev)(ev.string_index, ev.fret, ev.midi_pitch, ev.onset_frame, ev.offset_frame, ev.onset_sec + t_offset, ev.offset_sec + t_offset))
        for ev in ge:
            all_ge.append(type(ev)(ev.string_index, ev.fret, ev.midi_pitch, ev.onset_frame, ev.offset_frame, ev.onset_sec + t_offset, ev.offset_sec + t_offset))
        t_offset += len(tr.targets) / 50.0 + 5.0
    nm = compute_note_event_metrics(all_pe, all_ge, onset_tolerance_sec=0.05)
    return nm.note_tab_f1, nm.note_pitch_f1


def evaluate_v7_splits(
    model: nn.Module,
    eval_splits: dict[str, tuple[V7CachedTrack, ...]],
    device: torch.device,
    label: str,
) -> tuple[float, float]:
    """Evaluate causal 80ms-lookahead Frame & Note-Onset F50 metrics across all splits."""
    print(f"\n--- {label} (Causal 80ms Lookahead) ---", flush=True)
    erg_cfg = V3DecodeConfig(ergonomic_config=ErgonomicDecodeConfig(silent_logit_bias=0.0))
    core_names = ("GAPS Nylon (8)", "EGSet12 Elec (12)", "EGDB DI (40)", "GuitarSet (60)")
    core_tabs, core_mps, core_ntabs, core_npitch = [], [], [], []

    for name, tracks in eval_splits.items():
        if not tracks:
            continue
        preds, onls, targs = [], [], []
        for tr in tracks:
            fl, onl, offl, _ = predict_v7_track(model, tr, device)
            preds.append(decode_v3_offset_ergonomic(fl, onl, offl, erg_cfg))
            onls.append(onl)
            targs.append(tr.targets.astype(np.int64))
        m = compute_frame_metrics(np.vstack(preds), np.vstack(targs))
        ntab, npitch = _aggregate_note_metrics(preds, onls, tracks)
        open_acc, _, _ = _measure_open_string_shift(preds, targs)
        if name in core_names:
            core_tabs.append(m.tab_f1)
            core_mps.append(m.multipitch_f1)
            core_ntabs.append(ntab)
            core_npitch.append(npitch)
        print(
            f"  {name:20s} | Frame: Tab={m.tab_f1:.3f} MP={m.multipitch_f1:.3f} TDR={m.tdr:.3f} "
            f"| Note50: Tab={ntab:.3f} Pitch={npitch:.3f} | Open={100 * open_acc:4.1f}%",
            flush=True,
        )

    avg_tab, avg_mp = float(np.mean(core_tabs)), float(np.mean(core_mps))
    avg_ntab, avg_npitch = float(np.mean(core_ntabs)), float(np.mean(core_npitch))
    print(
        f"  >>> 4-Split Core Avg: Frame Tab={avg_tab:.4f} MP={avg_mp:.4f} | "
        f"Note50 Tab={avg_ntab:.4f} Pitch={avg_npitch:.4f}",
        flush=True,
    )
    return avg_tab, avg_mp


def _train_epoch(
    model: nn.Module,
    ema: ModelEMA,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    class_weights: Tensor,
    onset_pos: Tensor,
    offset_pos: Tensor,
    loss_cfg: V7LossConfig,
    device: torch.device,
) -> float:
    model.train()
    tot_loss, nb = 0.0, 0
    for batch in loader:
        hs, lm, tn, targets, onsets, offsets, pr, po, t_on, has_t = (x.to(device) for x in batch)
        optimizer.zero_grad(set_to_none=True)
        out = model(hs, lm, tn, causal_chunked=True)
        loss = compute_v7_total_loss(
            out, targets, onsets, offsets, pr, po, class_weights, onset_pos, offset_pos, loss_cfg, t_on, has_t
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        ema.update(model)
        tot_loss += float(loss.item())
        nb += 1
    return tot_loss / max(1, nb)


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    device = select_device()
    feat_cfg = V7FeatureConfig()
    cache_dir = Path("data/cache_v7_50hz")
    teacher_dir = Path("data/cache_teacher_yourmt3")

    splits = _load_v7_splits(cache_dir, not args.no_synthtab, not args.no_guitartechs, not args.no_ir)
    eval_splits = {
        "GAPS Nylon (8)": splits["gaps_test"],
        "GAPS Nylon Full (18)": splits["gaps_test_full"],
        "EGSet12 Elec (12)": splits["egset12_val"],
        "EGDB DI (40)": splits["egdb_di_val"],
        "GuitarSet (60)": splits["gs_val"],
    }

    preset = V7_PRESETS[args.arch]
    conf_cfg: V7ConformerConfig = preset["conformer"]
    model = V7StreamingSemitoneTranscriber(
        feat_cfg,
        conf_cfg,
        per_pitch_dim=preset["per_pitch_dim"],
        conv_channels=preset["conv_channels"],
        freq_gru_layers=preset["freq_gru_layers"],
        freq_gru_hidden=preset["freq_gru_hidden"],
    ).to(device)

    if args.warm_start is not None and args.warm_start.exists():
        ck = torch.load(args.warm_start, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
        print(f"Warm-started from {args.warm_start} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"v7 Model: arch={args.arch} params={params_m:.2f}M device={device}", flush=True)

    # Balanced multi-guitar corpus (100% real human tabs + SynthTab + Physical Body/Cab/Room IRs)
    train_tracks = (
        splits["egdb_di_train"]
        + splits["egdb_di_train"]
        + splits["egdb_amp_train"]
        + splits["idmt_train"]
        + splits["gs_train"]
        + splits["gs_train"]
        + splits["gaps_train"]
        + splits["gtechs_train"]
        + splits["synth_train"]
        + splits["ir_train"]
    )
    train_ds = V7WindowDataset(
        train_tracks, teacher_dir, window_frames=200, hop_frames=args.hop_frames,
        random_jitter_frames=140, augment=True,
        aug_cfg=V7AugmentConfig(), feat_cfg=feat_cfg,
    )
    print(
        f"Train tracks={len(train_tracks)} (GAPS={len(splits['gaps_train'])}, "
        f"Guitar-TECHS={len(splits['gtechs_train'])}, GS={len(splits['gs_train'])}, "
        f"EGDB={len(splits['egdb_di_train'])*2 + len(splits['egdb_amp_train'])}, "
        f"IDMT={len(splits['idmt_train'])}, Synth={len(splits['synth_train'])}, "
        f"PhysIR={len(splits['ir_train'])}) | "
        f"teacher_onsets={train_ds.num_teacher_tracks} | windows={len(train_ds)}",
        flush=True,
    )
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    loss_cfg = V7LossConfig()
    class_weights = build_class_weights(loss_cfg.silent_class_weight, device)
    onset_pos = torch.tensor([loss_cfg.onset_pos_weight], device=device)
    offset_pos = torch.tensor([loss_cfg.offset_pos_weight], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    total_steps = max(1, len(loader) * args.epochs)
    warmup_steps = max(1, int(len(loader) * args.warmup_epochs))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=0.996)

    best_tab = -1.0
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        avg_loss = _train_epoch(model, ema, loader, optimizer, scheduler, class_weights, onset_pos, offset_pos, loss_cfg, device)
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {ep:02d}/{args.epochs} | train_loss={avg_loss:.4f} | lr={cur_lr:.2e} | elapsed={time.perf_counter()-t0:.0f}s", flush=True)
        avg_tab, avg_mp = evaluate_v7_splits(ema.ema, eval_splits, device, f"v7 Epoch {ep:02d} (EMA)")
        if avg_tab > best_tab:
            best_tab = avg_tab
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_version": f"v7_streaming_semitone_{args.arch}",
                    "arch": args.arch,
                    "state_dict": ema.ema.state_dict(),
                    "epoch": ep,
                    "feature_config": asdict(feat_cfg),
                    "conformer_config": asdict(conf_cfg),
                    "preset": {k: v for k, v in preset.items() if k != "conformer"},
                    "best_avg_tab_f1": best_tab,
                    "best_avg_mp_f1": avg_mp,
                },
                args.checkpoint,
            )
            print(f"  *** Saved new best v7 checkpoint (Tab={best_tab:.4f}, MP={avg_mp:.4f}) -> {args.checkpoint} ***", flush=True)


if __name__ == "__main__":
    main()
