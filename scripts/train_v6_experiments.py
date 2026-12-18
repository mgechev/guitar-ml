"""v6 Multi-Guitar Trainer: GAPS + 100 Pitch-Only Nylon + SynthTab + YourMT3+ + Dual-Res + EMA."""

from __future__ import annotations

import argparse
import copy
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from guitar_ml.config import NUM_STRINGS
from guitar_ml.data.basic_pitch import (
    BASIC_PITCH_FEATURE_DIM,
    BasicPitchExtractor,
    DEFAULT_BASIC_PITCH_ONNX,
    GUITAR_NUM_PITCHES,
)
from guitar_ml.data.gaps import load_or_cache_gaps_split
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.data.v3_dataset import V3AugmentConfig
from guitar_ml.data.v6_dataset import V6SemiSupervisedDataset, load_cached_gaps_pitch_tracks
from guitar_ml.decoding.ergonomic import ErgonomicDecodeConfig
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.hcqt_transcriber import RESNET_CHANNELS
from guitar_ml.models.v3_transcriber import FactorizedOnsetsOffsetsTranscriber
from guitar_ml.models.v6_multires import DualResGuitarTranscriber
from guitar_ml.training import select_device
from guitar_ml.training.v3_trainer import V3DecodeConfig, V3LossConfig, decode_v3_offset_ergonomic
from guitar_ml.training.v6_losses import (
    build_class_weights,
    compute_masked_bce_logits,
    compute_masked_frame_ce,
    compute_multipitch_bce_from_roll,
)
from scripts.train_v3_transcriber import _load_all_splits
from scripts.train_v5_multiguitar import _measure_open_string_shift

ARCH_PRESETS = {
    "small": {"resnet": RESNET_CHANNELS, "conformer": ConformerConfig(d_model=192, num_heads=6, num_layers=4, dropout=0.15)},
    "medium": {"resnet": (64, 96, 128), "conformer": ConformerConfig(d_model=256, num_heads=8, num_layers=5, dropout=0.20)},
    "large": {"resnet": (64, 128, 160), "conformer": ConformerConfig(d_model=320, num_heads=8, num_layers=6, dropout=0.22)},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train v6 multi-guitar semi-supervised dual-res model.")
    p.add_argument("--arch", choices=("small", "medium", "large"), default="medium")
    p.add_argument("--dual-res", action="store_true", help="Enable 20 ms Log-Mel parallel front-end.")
    p.add_argument("--gaps-pitch", action="store_true", help="Include 100 extra pitch-only GAPS nylon tracks.")
    p.add_argument("--distill-weight", type=float, default=0.65)
    p.add_argument("--silent-weight", type=float, default=0.80)
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--wd", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--hop-frames", type=int, default=180)
    p.add_argument("--pitch-hop-frames", type=int, default=220)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warm-start", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/v6c_dualres_semisup.pt"))
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--no-synthtab", action="store_true")
    return p.parse_args()


class ModelEMA:
    """Exponential Moving Average shadow weights for smoother, higher-F1 convergence."""

    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ema_p, p in zip(self.ema.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(p, alpha=1.0 - self.decay)
        for ema_b, b in zip(self.ema.buffers(), model.buffers()):
            ema_b.copy_(b)


@torch.no_grad()
def predict_overlap_track(
    model: nn.Module,
    track: CachedHcqtTrack,
    mel_dir: Path,
    device: torch.device,
    dual_res: bool = False,
    window: int = 200,
    stride: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """50% overlap-averaged full-track inference eliminating chunk-boundary context loss."""
    model.eval()
    total_frames = track.hcqt.shape[0]
    mel_path = mel_dir / f"{track.track_id}.npy"
    mel_arr = np.load(mel_path) if (dual_res and mel_path.exists()) else None

    f_sum = np.zeros((total_frames, NUM_STRINGS, 21), dtype=np.float32)
    on_sum = np.zeros((total_frames, NUM_STRINGS), dtype=np.float32)
    off_sum = np.zeros((total_frames, NUM_STRINGS), dtype=np.float32)
    p_sum = np.zeros((total_frames, GUITAR_NUM_PITCHES), dtype=np.float32)
    counts = np.zeros((total_frames, 1), dtype=np.float32)

    starts = list(range(0, max(1, total_frames - window + 1), stride))
    if starts[-1] + window < total_frames:
        starts.append(max(0, total_frames - window))

    for start in starts:
        end = min(total_frames, start + window)
        hcqt = torch.from_numpy(track.hcqt[start:end].astype(np.float32)).unsqueeze(0).to(device)
        bp = torch.from_numpy(track.basic_pitch[start:end].astype(np.float32)).unsqueeze(0).to(device)
        if dual_res and mel_arr is not None:
            mel = torch.from_numpy(mel_arr[start:end].astype(np.float32)).unsqueeze(0).to(device)
            out = model(hcqt, bp, mel)
        else:
            out = model(hcqt, bp)
        length = end - start
        ramp = np.linspace(0.5, 1.0, length // 2, dtype=np.float32)
        weights = np.concatenate([ramp, np.ones(length - 2 * len(ramp), dtype=np.float32), ramp[::-1]])
        f_sum[start:end] += out.frame_logits[0].cpu().numpy() * weights[:, None, None]
        on_sum[start:end] += out.onset_logits[0].cpu().numpy() * weights[:, None]
        off_sum[start:end] += out.offset_logits[0].cpu().numpy() * weights[:, None]
        p_sum[start:end] += out.pitch_logits[0].cpu().numpy() * weights[:, None]
        counts[start:end] += weights[:, None]

    counts = np.maximum(counts, 1e-6)
    return f_sum / counts[:, :, None], on_sum / counts, off_sum / counts, p_sum / counts


def evaluate_4_splits(
    model: nn.Module,
    eval_splits: dict[str, tuple[CachedHcqtTrack, ...]],
    mel_dir: Path,
    device: torch.device,
    dual_res: bool,
    label: str,
) -> float:
    """Evaluate 50%-overlap Direct Ergo decoding across all 4 guitar domains."""
    print(f"\n--- {label} ---", flush=True)
    erg_cfg = V3DecodeConfig(ergonomic_config=ErgonomicDecodeConfig(silent_logit_bias=0.0))
    tab_scores: list[float] = []
    mp_scores: list[float] = []

    for name, tracks in eval_splits.items():
        if not tracks:
            continue
        preds, targs = [], []
        for tr in tracks:
            fl, onl, offl, _ = predict_overlap_track(model, tr, mel_dir, device, dual_res=dual_res)
            preds.append(decode_v3_offset_ergonomic(fl, onl, offl, erg_cfg))
            targs.append(tr.targets)
        metrics = compute_frame_metrics(np.vstack(preds), np.vstack(targs))
        open_acc, _, _ = _measure_open_string_shift(preds, targs)
        tab_scores.append(metrics.tab_f1)
        mp_scores.append(metrics.multipitch_f1)
        print(
            f"  {name:18s} | Tab={metrics.tab_f1:.3f} MP={metrics.multipitch_f1:.3f} "
            f"TDR={metrics.tdr:.3f} | Open={100 * open_acc:4.1f}%",
            flush=True,
        )

    avg_tab = float(np.mean(tab_scores))
    avg_mp = float(np.mean(mp_scores))
    print(f"  >>> 4-Split Avg: Tab F1={avg_tab:.4f} | MP F1={avg_mp:.4f}", flush=True)
    return avg_tab


def _train_epoch(
    model: nn.Module,
    ema: ModelEMA,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    class_weights: Tensor,
    onset_pos: Tensor,
    offset_pos: Tensor,
    loss_cfg: V3LossConfig,
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    """Run one semi-supervised training epoch over tabbed + pitch-only batches."""
    model.train()
    tot_loss, num_batches = 0.0, 0
    for batch in loader:
        hcqt, mel, bp, targets, onsets, offsets, pitch_roll, has_tabs, t_pitch, has_t = (
            x.to(device) for x in batch
        )
        optimizer.zero_grad(set_to_none=True)
        out = model(hcqt, bp, mel) if args.dual_res else model(hcqt, bp)

        loss = (
            compute_masked_frame_ce(out.frame_logits, targets, has_tabs, class_weights, args.label_smoothing)
            + loss_cfg.multipitch_weight * compute_multipitch_bce_from_roll(out.frame_logits, pitch_roll)
            + loss_cfg.pitch_head_weight * F.binary_cross_entropy_with_logits(out.pitch_logits, pitch_roll)
            + loss_cfg.onset_weight * compute_masked_bce_logits(out.onset_logits, onsets, has_tabs, onset_pos)
            + loss_cfg.offset_weight * compute_masked_bce_logits(out.offset_logits, offsets, has_tabs, offset_pos)
        )
        if args.distill_weight > 0.0:
            loss = loss + args.distill_weight * compute_masked_bce_logits(out.pitch_logits, t_pitch, has_t)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        ema.update(model)
        tot_loss += float(loss.item())
        num_batches += 1
    return tot_loss / max(1, num_batches)


def _build_model(
    args: argparse.Namespace,
    hcqt_cfg: HcqtConfig,
    mel_cfg: LogMelConfig,
    device: torch.device,
) -> tuple[nn.Module, ConformerConfig, tuple[int, int, int]]:
    preset = ARCH_PRESETS[args.arch]
    conf_cfg: ConformerConfig = preset["conformer"]
    resnet_ch: tuple[int, int, int] = preset["resnet"]
    if args.dual_res:
        model: nn.Module = DualResGuitarTranscriber(
            hcqt_cfg, conf_cfg, BASIC_PITCH_FEATURE_DIM, resnet_ch, mel_cfg
        ).to(device)
    else:
        model = FactorizedOnsetsOffsetsTranscriber(
            hcqt_cfg, conf_cfg, BASIC_PITCH_FEATURE_DIM, resnet_ch
        ).to(device)

    if args.warm_start is not None and args.warm_start.exists():
        ck = torch.load(args.warm_start, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
        print(f"Warm-started from {args.warm_start} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    return model, conf_cfg, resnet_ch


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    device = select_device()
    hcqt_cfg, mel_cfg = HcqtConfig(), LogMelConfig()
    cache_dir, mel_dir, teacher_dir = Path("data/cache_hcqt_50hz"), Path("data/cache_logmel_50hz"), Path("data/cache_teacher_yourmt3")

    splits = _load_all_splits(cache_dir, hcqt_cfg)
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=50.0)
    gaps_train = load_or_cache_gaps_split(Path("data/gaps"), "train", cache_dir, hcqt_cfg, bp_ext)
    gaps_test = load_or_cache_gaps_split(Path("data/gaps"), "test", cache_dir, hcqt_cfg, bp_ext)
    synth_train = () if args.no_synthtab else load_or_cache_gaps_split(Path("data/synthtab"), "train", cache_dir, hcqt_cfg, bp_ext)
    pitch_tracks = load_cached_gaps_pitch_tracks(Path("data/gaps_pitch"), cache_dir) if args.gaps_pitch else ()

    eval_splits = {
        "GAPS Nylon (8)": gaps_test,
        "EGSet12 Elec (12)": splits["egset12_val"],
        "EGDB DI (40)": splits["egdb_di_val"],
        "GuitarSet (60)": splits["gs_val"],
    }
    model, conf_cfg, resnet_ch = _build_model(args, hcqt_cfg, mel_cfg, device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: {args.arch} dual_res={args.dual_res} params={params_m:.2f}M gaps_pitch={len(pitch_tracks)}", flush=True)

    tab_tracks = (
        splits["egdb_di_train"] + splits["egdb_di_train"] + splits["egdb_amp_train"]
        + splits["idmt_train"] + splits["gs_train"] + gaps_train + synth_train
    )
    train_ds = V6SemiSupervisedDataset(
        tab_tracks, pitch_tracks, mel_dir, teacher_dir,
        window_frames=200, hop_frames=args.hop_frames, pitch_hop_frames=args.pitch_hop_frames,
        augment=True, dual_res=args.dual_res, mel_config=mel_cfg,
        augment_config=V3AugmentConfig(pitch_shift_prob=0.50),
    )
    print(f"Train tab_tracks={len(tab_tracks)} pitch_tracks={len(pitch_tracks)} teacher={train_ds.num_teacher_tracks} windows={len(train_ds)}", flush=True)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    loss_cfg = V3LossConfig(silent_class_weight=args.silent_weight)
    class_weights = build_class_weights(loss_cfg.silent_class_weight, device)
    onset_pos = torch.tensor([loss_cfg.onset_pos_weight], device=device)
    offset_pos = torch.tensor([loss_cfg.offset_pos_weight], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.06)
    ema = ModelEMA(model, decay=0.996)

    best_score, t0 = -1.0, time.perf_counter()
    for ep in range(1, args.epochs + 1):
        avg_loss = _train_epoch(model, ema, loader, optimizer, class_weights, onset_pos, offset_pos, loss_cfg, args, device)
        scheduler.step()
        print(f"Epoch {ep:02d}/{args.epochs} | train_loss={avg_loss:.4f} | elapsed={time.perf_counter() - t0:.0f}s", flush=True)
        if ep % args.eval_every == 0 or ep == args.epochs:
            score = evaluate_4_splits(ema.ema, eval_splits, mel_dir, device, args.dual_res, f"Epoch {ep:02d} (EMA)")
            if score > best_score:
                best_score = score
                args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_version": f"v6_{args.arch}_{'dualres' if args.dual_res else 'hcqt'}",
                        "dual_res": args.dual_res,
                        "state_dict": ema.ema.state_dict(),
                        "epoch": ep,
                        "hcqt_config": asdict(hcqt_cfg),
                        "logmel_config": asdict(mel_cfg),
                        "conformer_config": asdict(conf_cfg),
                        "resnet_channels": list(resnet_ch),
                        "best_avg_tab_f1": best_score,
                    },
                    args.checkpoint,
                )
                print(f"  *** Saved new best checkpoint ({best_score:.4f}) -> {args.checkpoint} ***", flush=True)


if __name__ == "__main__":
    main()
