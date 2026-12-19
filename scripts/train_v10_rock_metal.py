"""Fine-tune v9 -> v10 (Clean + High-Gain Rock/Metal + High-Fret 2D Harmonic-Axial Conformer).

Warm-starts from `checkpoints/v9_axial_harmonic.pt` and trains on all clean multi-guitar
datasets PLUS Celestion/Eminence high-gain distorted & high-fret (+5/+7/+12) tracks, while
tracking both all 4 clean domains AND the held-out unseen-Mesa high-gain validation split.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, BasicPitchExtractor, DEFAULT_BASIC_PITCH_ONNX
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.data.v8_dataset import V8HybridDataset
from guitar_ml.decoding.ergonomic import ErgonomicDecodeConfig
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v9_axial import V9AxialHarmonicTranscriber
from guitar_ml.training import select_device
from guitar_ml.training.v3_trainer import V3DecodeConfig, decode_v3_offset_ergonomic
from guitar_ml.training.v6_losses import build_class_weights
from guitar_ml.training.v7_losses import V7LossConfig
from scripts.train_v8_hybrid import ModelEMA, _aggregate_note_metrics, _load_cached_ids, predict_v8_track
from scripts.train_v9_axial import (
    V9StringMaskedDataset,
    _build_training_groups,
    _fuse_pitch_into_frame_logits,
    _save_checkpoint,
    _train_epoch,
    evaluate_v9_splits,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune v9 -> v10 Rock/Metal + Clean Axial Conformer.")
    p.add_argument("--warm-start", type=Path, default=Path("checkpoints/v9_axial_harmonic.pt"))
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/v10_axial_rock.pt"))
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--window-frames", type=int, default=250)
    p.add_argument("--lr", type=float, default=1.6e-4)
    p.add_argument("--wd", type=float, default=5e-4)
    return p.parse_args()


def _eval_mesa_split(
    model: torch.nn.Module,
    val_mesa: tuple,
    mel_dir: Path,
    device: torch.device,
    window: int,
) -> tuple[float, float, float, float]:
    dec_cfg = V3DecodeConfig(
        offset_threshold=0.65,
        ergonomic_config=ErgonomicDecodeConfig(silent_logit_bias=-0.10),
    )
    preds, onls, targs = [], [], []
    for tr in val_mesa:
        fl, onl, offl, pl = predict_v8_track(model, tr, mel_dir, device, causal_chunked=False, window=window, stride=window // 2)
        preds.append(decode_v3_offset_ergonomic(_fuse_pitch_into_frame_logits(fl, pl, 0.20), onl, offl, dec_cfg))
        onls.append(onl)
        targs.append(tr.targets.astype(np.int64))
    m = compute_frame_metrics(np.vstack(preds), np.vstack(targs))
    ntab, npitch = _aggregate_note_metrics(preds, onls, val_mesa)
    return float(m.tab_f1), float(m.multipitch_f1), float(ntab), float(npitch)


def _clear_mps(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def main() -> None:
    args = parse_args()
    torch.manual_seed(2026)
    np.random.seed(2026)
    device = select_device()
    cache_dir, mel_dir, teacher_dir = Path("data/cache_hcqt_50hz"), Path("data/cache_logmel_50hz"), Path("data/cache_teacher_yourmt3")
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=50.0)

    ck = torch.load(args.warm_start, map_location="cpu", weights_only=False)
    hcqt_cfg = HcqtConfig(**ck["hcqt_config"])
    mel_cfg = LogMelConfig(**ck["logmel_config"])
    conf_cfg = V7ConformerConfig(**ck["conformer_config"])
    axial_dim = int(ck.get("axial_dim", 64))

    model = V9AxialHarmonicTranscriber(hcqt_cfg, mel_cfg, conf_cfg, BASIC_PITCH_FEATURE_DIM, axial_dim=axial_dim).to(device)
    model.load_state_dict(ck["state_dict"])

    base_tracks, base_hops, base_masks, eval_splits, _ = _build_training_groups(cache_dir, hcqt_cfg, bp_ext)
    rock_manifest = json.loads((cache_dir / "v10_rock_manifest.json").read_text())
    dist_tracks = _load_cached_ids(rock_manifest["train_distorted"], cache_dir)
    hf_tracks = _load_cached_ids(rock_manifest["train_highfret"], cache_dir)
    val_mesa = _load_cached_ids(rock_manifest["val_mesa_highgain"], cache_dir)

    std_mask = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    scaled_base_hops = tuple(int(round(h * 2.1)) for h in base_hops)
    train_tracks = base_tracks + dist_tracks + hf_tracks
    train_hops = scaled_base_hops + tuple(320 for _ in dist_tracks) + tuple(280 for _ in hf_tracks)
    train_masks = base_masks + tuple(std_mask for _ in dist_tracks) + tuple(std_mask for _ in hf_tracks)

    base_ds = V8HybridDataset(
        train_tracks, train_hops, mel_dir, teacher_dir,
        window_frames=args.window_frames, random_jitter_frames=180, augment=True, mel_cfg=mel_cfg,
    )
    train_ds = V9StringMaskedDataset(base_ds, train_masks)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    print(
        f"v10 Rock+Clean Fine-Tune (warm-start={args.warm_start}, ep={ck['epoch']}): "
        f"clean_tracks={len(base_tracks)}, dist={len(dist_tracks)}, highfret={len(hf_tracks)}, "
        f"val_mesa={len(val_mesa)}, total_windows={len(train_ds)}",
        flush=True,
    )

    # Measure exact v9 baseline on unseen Mesa high-gain split
    b_tab, b_mp, b_nt, b_np = _eval_mesa_split(model, val_mesa, mel_dir, device, args.window_frames)
    print(
        f"  v9 Baseline on EGDB Mesa HighGain (40) | Frame: Tab={b_tab:.3f} MP={b_mp:.3f} | "
        f"Note50: Tab={b_nt:.3f} Pitch={b_np:.3f}",
        flush=True,
    )
    _clear_mps(device)

    loss_cfg = V7LossConfig(silent_class_weight=0.80, exclusivity_weight=0.30, pitch_head_weight=0.95)
    class_weights = build_class_weights(loss_cfg.silent_class_weight, device)
    onset_pos = torch.tensor([loss_cfg.onset_pos_weight], device=device)
    offset_pos = torch.tensor([loss_cfg.offset_pos_weight], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    opt_steps_per_epoch = max(1, math.ceil(len(loader) / args.grad_accum))
    total_steps = max(1, opt_steps_per_epoch * args.epochs)
    warmup_steps = max(1, opt_steps_per_epoch // 2)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=0.992)

    best_joint = -1.0
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        loss = _train_epoch(
            model, ema, loader, optimizer, scheduler, class_weights, onset_pos, offset_pos,
            loss_cfg, 0.50, False, device, grad_accum=args.grad_accum, log_every=100,
        )
        print(f"\nv10 Epoch {ep:02d}/{args.epochs} | train_loss={loss:.4f} | lr={optimizer.param_groups[0]['lr']:.2e} | elapsed={time.perf_counter()-t0:.0f}s", flush=True)
        clean_tab, clean_mp = evaluate_v9_splits(
            ema.ema, eval_splits, mel_dir, device, f"v10 Epoch {ep:02d} (EMA)", causal_chunked=False, window=args.window_frames
        )
        m_tab, m_mp, m_nt, m_np = _eval_mesa_split(ema.ema, val_mesa, mel_dir, device, args.window_frames)
        print(
            f"  EGDB Mesa HighGain (40) | Frame: Tab={m_tab:.3f} MP={m_mp:.3f} | "
            f"Note50: Tab={m_nt:.3f} Pitch={m_np:.3f} (vs v9 {b_tab:.3f}/{b_mp:.3f})",
            flush=True,
        )
        if ep == args.epochs:
            evaluate_v9_splits(ema.ema, eval_splits, mel_dir, device, f"v10 Epoch {ep:02d} (EMA)", causal_chunked=True, window=args.window_frames)

        joint = 0.70 * clean_tab + 0.30 * m_tab
        if joint > best_joint:
            best_joint = joint
            _save_checkpoint(args.checkpoint, ema.ema, ep, hcqt_cfg, mel_cfg, conf_cfg, axial_dim, clean_tab, clean_mp)
            print(
                f"  *** Saved new best v10 checkpoint (joint={joint:.4f}, Clean={clean_tab:.4f}, Mesa={m_tab:.4f}) -> {args.checkpoint} ***",
                flush=True,
            )
        _clear_mps(device)


if __name__ == "__main__":
    main()
