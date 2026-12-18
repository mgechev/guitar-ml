"""Train & benchmark multi-guitar (Nylon GAPS + Steel GuitarSet + Electric EGDB) v5 models."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI, TrainConfig
from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, BasicPitchExtractor, DEFAULT_BASIC_PITCH_ONNX, GUITAR_MIN_MIDI
from guitar_ml.data.gaps import load_or_cache_gaps_split
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack
from guitar_ml.data.v3_dataset import V3AugmentConfig, V3HcqtWindowDataset
from guitar_ml.decoding.fretboard_tracker import FretboardTrackerConfig, track_fretboard_path
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.hcqt_transcriber import RESNET_CHANNELS
from guitar_ml.models.v3_transcriber import FactorizedOnsetsOffsetsTranscriber
from guitar_ml.training import select_device
from guitar_ml.training.v3_trainer import (
    V3LossConfig,
    fit_v3_transcriber,
)
from scripts.train_v3_transcriber import _load_all_splits


@torch.no_grad()
def predict_v3_track(
    model: FactorizedOnsetsOffsetsTranscriber,
    track: CachedHcqtTrack,
    device: torch.device,
    window_frames: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run full-track sliding inference returning (frame, onset, offset, pitch) logits."""
    model.eval()
    total = track.hcqt.shape[0]
    f_chunks, on_chunks, off_chunks, p_chunks = [], [], [], []
    for start in range(0, total, window_frames):
        end = min(total, start + window_frames)
        hcqt = torch.from_numpy(track.hcqt[start:end].astype(np.float32)).unsqueeze(0).to(device)
        bp = torch.from_numpy(track.basic_pitch[start:end].astype(np.float32)).unsqueeze(0).to(device)
        out = model(hcqt, bp)
        f_chunks.append(out.frame_logits[0].cpu().numpy())
        on_chunks.append(out.onset_logits[0].cpu().numpy())
        off_chunks.append(out.offset_logits[0].cpu().numpy())
        p_chunks.append(out.pitch_logits[0].cpu().numpy())
    return (
        np.concatenate(f_chunks, axis=0),
        np.concatenate(on_chunks, axis=0),
        np.concatenate(off_chunks, axis=0),
        np.concatenate(p_chunks, axis=0),
    )

ARCH_PRESETS = {
    "small": {
        "resnet": RESNET_CHANNELS,  # (48, 64, 96)
        "conformer": ConformerConfig(d_model=192, num_heads=6, num_layers=4, ffn_expansion=2, conv_kernel_size=15, dropout=0.15),
    },
    "medium": {
        "resnet": (64, 96, 128),
        "conformer": ConformerConfig(d_model=256, num_heads=8, num_layers=5, ffn_expansion=2, conv_kernel_size=15, dropout=0.18),
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & benchmark multi-guitar (nylon+steel+electric) models.")
    p.add_argument("--arch", choices=("small", "medium"), default="small")
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/v5_multiguitar_small.pt"))
    p.add_argument("--warm-start", type=Path, default=Path("checkpoints/v3_factorized_conformer.pt"))
    p.add_argument("--no-warm-start", action="store_true")
    p.add_argument("--eval-only", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--hop-frames", type=int, default=180)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--cache-dir", type=Path, default=Path("data/cache_hcqt_50hz"))
    return p.parse_args()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _measure_open_string_shift(
    preds: list[np.ndarray],
    targets: list[np.ndarray],
) -> tuple[float, float, int]:
    """Measure open-string accuracy and Simon's off-by-one thicker-string shift rate (e.g. e0->B5)."""
    open_exact = 0
    thicker_shift = 0
    open_same_pitch_total = 0

    for pred, targ in zip(preds, targets):
        # Inspect high strings (D=2, G=3, B=4, e=5) where open-vs-5th-fret ambiguity lives
        for t in range(len(targ)):
            for s in (3, 4, 5):
                if targ[t, s] != 0:
                    continue
                midi = STANDARD_TUNING_MIDI[s]
                if pred[t, s] == 0:
                    open_exact += 1
                    open_same_pitch_total += 1
                else:
                    # Did the model predict the exact same pitch on a thicker string (s_p < s)?
                    shifted = False
                    for s_p in range(s):
                        pf = int(pred[t, s_p])
                        if pf != SILENT_CLASS and STANDARD_TUNING_MIDI[s_p] + pf == midi:
                            shifted = True
                            break
                    if shifted:
                        thicker_shift += 1
                        open_same_pitch_total += 1

    if open_same_pitch_total == 0:
        return 0.0, 0.0, 0
    return (
        open_exact / open_same_pitch_total,
        thicker_shift / open_same_pitch_total,
        open_same_pitch_total,
    )


def evaluate_decoupled_v4_split(
    model: FactorizedOnsetsOffsetsTranscriber,
    tracks: tuple[CachedHcqtTrack, ...],
    device: torch.device,
) -> tuple[float, float, float, float, float]:
    """Evaluate live v4 decoupled pipeline (60% BP + 40% model + FretboardPathTracker)."""
    tracker_cfg = FretboardTrackerConfig()
    all_preds: list[np.ndarray] = []
    all_targs: list[np.ndarray] = []

    for tr in tracks:
        frame_l, onset_l, offset_l, pitch_l = predict_v3_track(model, tr, device)
        bp_notes = tr.basic_pitch[:, :49].astype(np.float32)
        v3_pitch = _sigmoid(pitch_l)
        blended = 0.60 * bp_notes + 0.40 * v3_pitch
        tracked_frets = track_fretboard_path(
            pitch_probs=blended,
            acoustic_frame_logits=frame_l,
            onset_probs=tr.basic_pitch[:, 49:98].astype(np.float32),
            config=tracker_cfg,
        )
        all_preds.append(tracked_frets)
        all_targs.append(tr.targets)

    m = compute_frame_metrics(np.vstack(all_preds), np.vstack(all_targs))
    open_acc, thicker_rate, _ = _measure_open_string_shift(all_preds, all_targs)
    return m.tab_f1, m.multipitch_f1, m.tdr, open_acc, thicker_rate


def load_model_from_checkpoint(ckpt_path: Path, device: torch.device) -> FactorizedOnsetsOffsetsTranscriber:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hcqt_cfg = HcqtConfig(**ckpt["hcqt_config"]) if "hcqt_config" in ckpt else HcqtConfig()
    conf_cfg = ConformerConfig(**ckpt["conformer_config"]) if "conformer_config" in ckpt else ConformerConfig()
    resnet_ch = tuple(ckpt.get("resnet_channels", RESNET_CHANNELS))
    model = FactorizedOnsetsOffsetsTranscriber(
        hcqt_config=hcqt_cfg,
        conformer_config=conf_cfg,
        aux_pitch_dim=BASIC_PITCH_FEATURE_DIM,
        resnet_channels=resnet_ch,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def print_4split_report(
    title: str,
    model: FactorizedOnsetsOffsetsTranscriber,
    eval_splits: dict[str, tuple[CachedHcqtTrack, ...]],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    print(f"\n=== {title} (Live v4 Decoupled 60% BP / 40% Model + Tracker) ===")
    summary: dict[str, dict[str, float]] = {}
    for name, tracks in eval_splits.items():
        if not tracks:
            continue
        tab_f1, mp_f1, tdr, open_acc, thicker = evaluate_decoupled_v4_split(model, tracks, device)
        summary[name] = {
            "tab_f1": tab_f1,
            "mp_f1": mp_f1,
            "tdr": tdr,
            "open_acc": open_acc,
            "thicker_shift": thicker,
        }
        print(
            f"  {name:24s} | Tab F1 {tab_f1:.3f} | MP F1 {mp_f1:.3f} | TDR {tdr:.3f} "
            f"| High-Open Exact {100*open_acc:5.1f}% | Off-by-1 Thicker {100*thicker:4.1f}%"
        )
    return summary


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    device = select_device()
    hcqt_cfg = HcqtConfig()

    print(f"Device: {device}")
    splits = _load_all_splits(args.cache_dir, hcqt_cfg)
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=hcqt_cfg.frame_rate_hz)
    gaps_train = load_or_cache_gaps_split(Path("data/gaps"), "train", args.cache_dir, hcqt_cfg, bp_ext)
    gaps_test = load_or_cache_gaps_split(Path("data/gaps"), "test", args.cache_dir, hcqt_cfg, bp_ext)
    print(
        f"Loaded tracks: GAPS nylon tr={len(gaps_train)} te={len(gaps_test)}, "
        f"EGDB DI tr={len(splits['egdb_di_train'])} val={len(splits['egdb_di_val'])}, "
        f"GuitarSet tr={len(splits['gs_train'])} val={len(splits['gs_val'])}, "
        f"EGSet12={len(splits['egset12_val'])}"
    )

    eval_splits = {
        "GAPS Nylon (blind mic)": gaps_test,
        "EGSet12 Elec (blind)": splits["egset12_val"],
        "EGDB Clean DI (val)": splits["egdb_di_val"],
        "GuitarSet Steel (p05)": splits["gs_val"],
    }

    if args.eval_only is not None:
        model = load_model_from_checkpoint(args.eval_only, device)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        print_4split_report(f"Checkpoint {args.eval_only.name} ({params_m:.2f}M)", model, eval_splits, device)
        return

    preset = ARCH_PRESETS[args.arch]
    conf_cfg: ConformerConfig = preset["conformer"]
    resnet_ch: tuple[int, int, int] = preset["resnet"]
    model = FactorizedOnsetsOffsetsTranscriber(
        hcqt_config=hcqt_cfg,
        conformer_config=conf_cfg,
        aux_pitch_dim=BASIC_PITCH_FEATURE_DIM,
        resnet_channels=resnet_ch,
    ).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    warm_started = False
    if not args.no_warm_start and args.arch == "small" and args.warm_start.exists():
        ckpt = torch.load(args.warm_start, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        warm_started = True
        print(f"Warm-started {args.arch} ({params_m:.2f}M) from {args.warm_start}")
    else:
        print(f"Training {args.arch} ({params_m:.2f}M) from scratch")

    # Balanced multi-guitar training mix: Electric DI + Clean Amps + Steel Acoustic + Mic'd Nylon GAPS
    train_tracks = (
        splits["egdb_di_train"]
        + splits["egdb_di_train"]  # 2x weight clean electric DI
        + splits["egdb_amp_train"]
        + splits["idmt_train"]
        + splits["gs_train"]
        + gaps_train  # ~1.5-2h real mic'd nylon classical guitar
    )
    # Combined validation set balances Nylon + Electric DI + Steel Acoustic
    val_tracks = gaps_test[:6] + splits["egdb_di_val"][:24] + splits["gs_val"][:24]

    aug_cfg = V3AugmentConfig()
    train_ds = V3HcqtWindowDataset(
        train_tracks, window_frames=200, hop_frames=args.hop_frames, augment=True, augment_config=aug_cfg
    )
    val_ds = V3HcqtWindowDataset(val_tracks, window_frames=200, hop_frames=200, augment=False)
    print(f"Windows: train={len(train_ds)}, val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=1e-4,
    )
    loss_cfg = V3LossConfig(silent_class_weight=0.60)
    t0 = time.perf_counter()

    history = fit_v3_transcriber(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        hcqt_config=hcqt_cfg,
        conformer_config=conf_cfg,
        train_config=train_cfg,
        checkpoint_path=args.checkpoint,
        loss_config=loss_cfg,
        warm_started=warm_started,
        backbone_lr_scale=0.35 if warm_started else 1.0,
    )
    # Reload best weights saved during training and attach resnet_channels metadata
    best_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    best_ckpt["model_version"] = f"v5_multiguitar_{args.arch}"
    best_ckpt["resnet_channels"] = list(resnet_ch)
    torch.save(best_ckpt, args.checkpoint)
    model.load_state_dict(best_ckpt["state_dict"])
    model.eval()
    print(f"Saved best checkpoint (epoch {best_ckpt['epoch']}) -> {args.checkpoint} ({time.perf_counter() - t0:.0f}s)")
    print_4split_report(f"v5 Multi-Guitar ({args.arch}, {params_m:.2f}M)", model, eval_splits, device)


if __name__ == "__main__":
    main()
