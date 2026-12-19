"""v9 True 2D Harmonic-Axial + RoPE Conformer Trainer with Drop-D GAPS string-masked supervision."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, BasicPitchExtractor, DEFAULT_BASIC_PITCH_ONNX, GUITAR_MIN_MIDI
from guitar_ml.data.gaps import load_or_cache_gaps_split
from guitar_ml.data.guitartechs import discover_guitartechs_tracks
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.data.v8_dataset import V8HybridDataset
from guitar_ml.decoding.ergonomic import ErgonomicDecodeConfig
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v9_axial import V9AxialHarmonicTranscriber
from guitar_ml.training import select_device
from guitar_ml.training.v3_trainer import V3DecodeConfig, decode_v3_offset_ergonomic
from guitar_ml.training.v6_losses import build_class_weights
from guitar_ml.training.v7_losses import V7LossConfig, compute_v7_total_loss
from scripts.train_v3_transcriber import _load_all_splits
from scripts.train_v5_multiguitar import _measure_open_string_shift
from scripts.train_v8_hybrid import ModelEMA, _aggregate_note_metrics, _load_cached_ids, predict_v8_track


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for v9 Harmonic-Axial training."""
    p = argparse.ArgumentParser(description="Train v9 2D Harmonic-Axial RoPE Conformer.")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=28)
    p.add_argument("--window-frames", type=int, default=250)
    p.add_argument("--lr", type=float, default=5.5e-4)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--dropout", type=float, default=0.22)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--dual-mode-causal-prob", type=float, default=0.50)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/v9_axial_harmonic.pt"))
    p.add_argument("--causal-checkpoint", type=Path, default=Path("checkpoints/v9_axial_harmonic_causal.pt"))
    return p.parse_args()


class V9StringMaskedDataset(Dataset):
    """Composes V8HybridDataset and attaches per-track 6-string supervision masks (for Drop-D)."""

    def __init__(self, base: V8HybridDataset, track_masks: tuple[tuple[float, ...], ...]) -> None:
        self._base = base
        self._masks = tuple(torch.tensor(m, dtype=torch.float32) for m in track_masks)

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, idx: int) -> tuple[Tensor, ...]:
        ti, _ = self._base._windows[idx]
        return (*self._base[idx], self._masks[ti])


def _fuse_pitch_into_frame_logits(fl: np.ndarray, pl: np.ndarray, weight: float = 0.20) -> np.ndarray:
    """Add soft 49-pitch log-odds agreement into each valid (string, fret) logit."""
    if weight == 0.0:
        return fl
    out = fl.copy()
    for s in range(NUM_STRINGS):
        base = STANDARD_TUNING_MIDI[s] - GUITAR_MIN_MIDI
        for f in range(SILENT_CLASS):
            p_idx = min(pl.shape[-1] - 1, base + f)
            out[:, s, f] += weight * pl[:, p_idx]
    return out


def evaluate_v9_splits(
    model: nn.Module,
    eval_splits: dict[str, tuple[CachedHcqtTrack, ...]],
    mel_dir: Path,
    device: torch.device,
    label: str,
    causal_chunked: bool = False,
    window: int = 250,
) -> tuple[float, float]:
    """Evaluate v9 across all 5 splits with pitch-fused ergonomic decoding."""
    mode_tag = "Causal 200ms" if causal_chunked else "Full Context"
    print(f"\n--- {label} ({mode_tag}) ---", flush=True)
    dec_cfg = V3DecodeConfig(
        offset_threshold=0.65,
        ergonomic_config=ErgonomicDecodeConfig(silent_logit_bias=-0.10),
    )
    core_names = ("GAPS Nylon (8)", "EGSet12 Elec (12)", "EGDB DI (40)", "GuitarSet (60)")
    core_tabs, core_mps, core_ntabs, core_npitch = [], [], [], []

    for name, tracks in eval_splits.items():
        if not tracks:
            continue
        preds, onls, targs = [], [], []
        for tr in tracks:
            fl, onl, offl, pl = predict_v8_track(
                model, tr, mel_dir, device, causal_chunked=causal_chunked, window=window, stride=window // 2
            )
            fused = _fuse_pitch_into_frame_logits(fl, pl, weight=0.20)
            preds.append(decode_v3_offset_ergonomic(fused, onl, offl, dec_cfg))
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
        f"  >>> 4-Split Core Avg ({mode_tag}): Frame Tab={avg_tab:.4f} MP={avg_mp:.4f} | "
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
    causal_prob: float,
    use_bf16: bool,
    device: torch.device,
    grad_accum: int = 1,
    log_every: int = 100,
) -> float:
    """Run one training epoch with dual-mode causal/full steps, grad-accum, and live progress."""
    model.train()
    tot_loss, nb = 0.0, 0
    total_batches = len(loader)
    t_ep = time.perf_counter()
    amp_dev = "mps" if device.type == "mps" else "cpu"
    optimizer.zero_grad(set_to_none=True)
    for step_idx, batch in enumerate(loader, start=1):
        hcqt, mel, bp, targets, onsets, offsets, pr, po, t_on, has_t, s_mask = (x.to(device) for x in batch)
        use_causal = bool(torch.rand(1).item() < causal_prob)
        with torch.autocast(amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(hcqt, bp, mel, causal_chunked=use_causal)
            loss = compute_v7_total_loss(
                out, targets, onsets, offsets, pr, po, class_weights, onset_pos, offset_pos,
                loss_cfg, t_on, has_t, string_mask=s_mask,
            )
        (loss / float(grad_accum)).backward()
        tot_loss += float(loss.item())
        nb += 1
        if step_idx % grad_accum == 0 or step_idx == total_batches:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)
        if log_every > 0 and (step_idx % log_every == 0 or step_idx == total_batches):
            elapsed = time.perf_counter() - t_ep
            eta = elapsed * (total_batches - step_idx) / max(1, step_idx)
            print(
                f"    step {step_idx:4d}/{total_batches} | loss={tot_loss / nb:.4f} | "
                f"{elapsed / step_idx:.2f}s/step | ETA {eta / 60.0:.1f}m",
                flush=True,
            )
            if device.type == "mps":
                torch.mps.empty_cache()
    return tot_loss / max(1, nb)


def _save_checkpoint(
    path: Path,
    ema_model: nn.Module,
    ep: int,
    hcqt_cfg: HcqtConfig,
    mel_cfg: LogMelConfig,
    conf_cfg: V7ConformerConfig,
    axial_dim: int,
    best_tab: float,
    best_mp: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_version": "v9_axial_harmonic_rope",
            "state_dict": ema_model.state_dict(),
            "epoch": ep,
            "hcqt_config": asdict(hcqt_cfg),
            "logmel_config": asdict(mel_cfg),
            "conformer_config": asdict(conf_cfg),
            "axial_dim": axial_dim,
            "best_avg_tab_f1": best_tab,
            "best_avg_mp_f1": best_mp,
        },
        path,
    )


def _build_training_groups(
    cache_dir: Path,
    hcqt_cfg: HcqtConfig,
    bp_ext: BasicPitchExtractor,
) -> tuple[
    tuple[CachedHcqtTrack, ...],
    tuple[int, ...],
    tuple[tuple[float, ...], ...],
    dict[str, tuple[CachedHcqtTrack, ...]],
    dict[str, int],
]:
    splits = _load_all_splits(cache_dir, hcqt_cfg)
    gaps_train = load_or_cache_gaps_split(Path("data/gaps"), "train", cache_dir, hcqt_cfg, bp_ext)
    gaps_test = load_or_cache_gaps_split(Path("data/gaps"), "test", cache_dir, hcqt_cfg, bp_ext)
    gaps_test_full = load_or_cache_gaps_split(Path("data/gaps"), "test_full", cache_dir, hcqt_cfg, bp_ext)
    synth_train = load_or_cache_gaps_split(Path("data/synthtab"), "train", cache_dir, hcqt_cfg, bp_ext)

    dd_manifest = Path("data/gaps_dropd/manifest.json")
    dd_ids = json.loads(dd_manifest.read_text()).get("cache_ids", []) if dd_manifest.exists() else []
    gaps_dropd_train = _load_cached_ids(dd_ids, cache_dir)

    gtechs_ids = [r.track_id for r in discover_guitartechs_tracks(Path("data/guitartechs"), perspectives=("di", "amp", "exo"))]
    gtechs_train = _load_cached_ids(gtechs_ids, cache_dir)
    ir_manifest = cache_dir / "ir_amp_manifest.json"
    ir_amp_train = _load_cached_ids(json.loads(ir_manifest.read_text()).get("train", []), cache_dir) if ir_manifest.exists() else ()

    std_mask = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    dropd_mask = (0.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    # Balanced across all 4 domains (~10.5k jittered 5.0s windows/epoch -> ~18 min/epoch, 33% real GAPS nylon!)
    groups: list[tuple[tuple[CachedHcqtTrack, ...], int, tuple[float, ...]]] = [
        (splits["egdb_di_train"], 260, std_mask),
        (splits["egdb_amp_train"], 380, std_mask),
        (ir_amp_train, 340, std_mask),
        (splits["idmt_train"], 380, std_mask),
        (splits["gs_train"], 260, std_mask),
        (gaps_train, 480, std_mask),
        (gaps_dropd_train, 480, dropd_mask),
        (gtechs_train, 1350, std_mask),
        (synth_train, 680, std_mask),
    ]
    tracks = tuple(tr for grp, _, _ in groups for tr in grp)
    hops = tuple(hop for grp, hop, _ in groups for _ in grp)
    masks = tuple(m for grp, _, m in groups for _ in grp)
    eval_splits = {
        "GAPS Nylon (8)": gaps_test,
        "GAPS Nylon Full (18)": gaps_test_full,
        "EGSet12 Elec (12)": splits["egset12_val"],
        "EGDB DI (40)": splits["egdb_di_val"],
        "GuitarSet (60)": splits["gs_val"],
    }
    counts = {
        "GAPS_std": len(gaps_train),
        "GAPS_dropd": len(gaps_dropd_train),
        "GuitarTECHS": len(gtechs_train),
        "AmpIR": len(ir_amp_train),
        "GS": len(splits["gs_train"]),
        "EGDB": len(splits["egdb_di_train"]) + len(splits["egdb_amp_train"]),
    }
    return tracks, hops, masks, eval_splits, counts


def main() -> None:
    """Train v9 True 2D Harmonic-Axial RoPE Conformer across all real & augmented guitar domains."""
    args = parse_args()
    torch.manual_seed(1337)
    np.random.seed(1337)
    device = select_device()
    hcqt_cfg, mel_cfg = HcqtConfig(), LogMelConfig()
    cache_dir, mel_dir, teacher_dir = Path("data/cache_hcqt_50hz"), Path("data/cache_logmel_50hz"), Path("data/cache_teacher_yourmt3")
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=50.0)

    train_tracks, train_hops, train_masks, eval_splits, counts = _build_training_groups(cache_dir, hcqt_cfg, bp_ext)
    conf_cfg = V7ConformerConfig(
        d_model=320, num_heads=8, num_layers=6, dropout=args.dropout, chunk_size=4, lookahead_frames=10
    )
    axial_dim = 64
    model = V9AxialHarmonicTranscriber(hcqt_cfg, mel_cfg, conf_cfg, BASIC_PITCH_FEATURE_DIM, axial_dim=axial_dim).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    base_ds = V8HybridDataset(
        train_tracks, train_hops, mel_dir, teacher_dir,
        window_frames=args.window_frames, random_jitter_frames=180, augment=True, mel_cfg=mel_cfg,
    )
    train_ds = V9StringMaskedDataset(base_ds, train_masks)
    print(
        f"v9 2D Harmonic-Axial: params={params_m:.2f}M | bf16={args.bf16} | win={args.window_frames} (5.0s) | "
        f"tracks={len(train_tracks)} {counts} | teacher_onsets={base_ds.num_teacher_tracks} | windows={len(train_ds)}",
        flush=True,
    )
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    loss_cfg = V7LossConfig(silent_class_weight=0.80, exclusivity_weight=0.30, pitch_head_weight=0.95)
    class_weights = build_class_weights(loss_cfg.silent_class_weight, device)
    onset_pos = torch.tensor([loss_cfg.onset_pos_weight], device=device)
    offset_pos = torch.tensor([loss_cfg.offset_pos_weight], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    total_steps = max(1, len(loader) * args.epochs)
    warmup_steps = max(1, int(len(loader) * args.warmup_epochs))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=0.996)

    best_full_tab, best_causal_tab = -1.0, -1.0
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        avg_loss = _train_epoch(
            model, ema, loader, optimizer, scheduler, class_weights, onset_pos, offset_pos,
            loss_cfg, args.dual_mode_causal_prob, args.bf16, device,
        )
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {ep:02d}/{args.epochs} | train_loss={avg_loss:.4f} | lr={cur_lr:.2e} | elapsed={time.perf_counter()-t0:.0f}s", flush=True)
        full_tab, full_mp = evaluate_v9_splits(
            ema.ema, eval_splits, mel_dir, device, f"v9 Epoch {ep:02d} (EMA)", causal_chunked=False, window=args.window_frames
        )
        if full_tab > best_full_tab:
            best_full_tab = full_tab
            _save_checkpoint(args.checkpoint, ema.ema, ep, hcqt_cfg, mel_cfg, conf_cfg, axial_dim, full_tab, full_mp)
            print(f"  *** Saved new best v9 FULL checkpoint (Tab={full_tab:.4f}, MP={full_mp:.4f}) -> {args.checkpoint} ***", flush=True)

        if ep % 2 == 0 or ep == args.epochs:
            c_tab, c_mp = evaluate_v9_splits(
                ema.ema, eval_splits, mel_dir, device, f"v9 Epoch {ep:02d} (EMA)", causal_chunked=True, window=args.window_frames
            )
            if c_tab > best_causal_tab:
                best_causal_tab = c_tab
                _save_checkpoint(args.causal_checkpoint, ema.ema, ep, hcqt_cfg, mel_cfg, conf_cfg, axial_dim, c_tab, c_mp)
                print(f"  *** Saved new best v9 CAUSAL checkpoint (Tab={c_tab:.4f}, MP={c_mp:.4f}) -> {args.causal_checkpoint} ***", flush=True)


if __name__ == "__main__":
    main()
