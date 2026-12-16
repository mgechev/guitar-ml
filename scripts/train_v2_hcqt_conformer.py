"""Train v2: 50 Hz HCQT ResNet-Conformer + BasicPitch + Onsets-and-Frames Dual Head."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from guitar_ml.config import TrainConfig
from guitar_ml.data import TrackRecord, discover_guitarset_tracks, split_tracks_by_player
from guitar_ml.data.basic_pitch import (
    BASIC_PITCH_FEATURE_DIM,
    BasicPitchExtractor,
    DEFAULT_BASIC_PITCH_ONNX,
)
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.hcqt import HcqtConfig, compute_hcqt
from guitar_ml.data.hcqt_dataset import HcqtWindowDataset, load_or_cache_hcqt_tracks
from guitar_ml.data.idmt import discover_idmt_tracks
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.hcqt_transcriber import HcqtConformerTranscriber
from guitar_ml.training import select_device
from guitar_ml.training.v2_trainer import evaluate_hcqt_tracks, fit_v2_conformer


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for v2 HCQT ResNet-Conformer training."""
    parser = argparse.ArgumentParser(description="Train v2 50 Hz HCQT ResNet-Conformer.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/v2_hcqt_conformer.pt"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache_hcqt_50hz"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--window-frames", type=int, default=200)
    parser.add_argument("--hop-frames", type=int, default=80)
    parser.add_argument("--lr", type=float, default=8e-4)
    return parser.parse_args()


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _discover_egset12_tracks(dataset_root: Path) -> tuple[TrackRecord, ...]:
    return tuple(
        TrackRecord(f"egset12_{w.stem}", "egset12", w, w.with_suffix(".jams"))
        for w in sorted(dataset_root.glob("*.wav"))
        if w.with_suffix(".jams").exists()
    )


def _discover_optional_egdb_clean_amps(egdb_root: Path) -> tuple[TrackRecord, ...]:
    extra: list[TrackRecord] = []
    for subdir in ("audio_Ftwin", "audio_JCjazz"):
        if (egdb_root / subdir).exists():
            recs = discover_egdb_tracks(egdb_root, audio_subdir=subdir)
            # Strict split hygiene: ONLY clips 1..200 (egdb_train) enter training!
            extra.extend(r for r in recs if r.player_id == "egdb_train")
    return tuple(extra)


def _benchmark_v2_latency(
    model: HcqtConformerTranscriber,
    hcqt_cfg: HcqtConfig,
    device: torch.device,
) -> None:
    wav_2s = np.random.randn(hcqt_cfg.sample_rate * 2).astype(np.float32) * 0.1
    hcqt = compute_hcqt(wav_2s, hcqt_cfg)
    h_t = torch.from_numpy(hcqt).unsqueeze(0).to(device)
    bp_t = torch.zeros((1, len(hcqt), BASIC_PITCH_FEATURE_DIM), device=device)

    with torch.no_grad():
        _ = model(h_t, bp_t)
        if device.type == "mps":
            torch.mps.synchronize()

        t0 = time.perf_counter()
        for _ in range(10):
            _ = compute_hcqt(wav_2s, hcqt_cfg)
        t1 = time.perf_counter()
        for _ in range(20):
            _ = model(h_t, bp_t)
        if device.type == "mps":
            torch.mps.synchronize()
        t2 = time.perf_counter()

    hcqt_ms = (t1 - t0) / 10 * 1000
    net_ms = (t2 - t1) / 20 * 1000
    print(
        f"\nLatency (2.0s rolling window @ 50 Hz): HCQT={hcqt_ms:.1f} ms | "
        f"Conformer(MPS)={net_ms:.1f} ms | Total(+BP~47ms)={hcqt_ms + net_ms + 47.0:.1f} ms",
        flush=True,
    )


def main() -> None:
    """Cache 50 Hz HCQT+BP streams, train v2 ResNet-Conformer, and benchmark on 3 splits."""
    args = parse_args()
    hcqt_cfg = HcqtConfig()
    conf_cfg = ConformerConfig()
    train_cfg = TrainConfig(
        window_frames=args.window_frames,
        hop_frames=args.hop_frames,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        epochs=args.epochs,
    )
    _seed_everything(train_cfg.seed)

    gs_train_rec, gs_val_rec = split_tracks_by_player(
        discover_guitarset_tracks(Path("data/guitarset")), val_player_id="05"
    )
    egdb_di = discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI")
    egdb_train_di = tuple(r for r in egdb_di if r.player_id == "egdb_train")
    egdb_val_di = tuple(r for r in egdb_di if r.player_id == "egdb_val")
    egdb_clean_amps = _discover_optional_egdb_clean_amps(Path("data/egdb"))
    idmt_rec = discover_idmt_tracks(Path("data/idmt_smt_guitar"))
    egset12_rec = _discover_egset12_tracks(Path("data/egset12"))

    print(
        f"v2 50 Hz HCQT ResNet-Conformer | Train tracks: {len(gs_train_rec)} GuitarSet + "
        f"{len(egdb_train_di)} EGDB DI + {len(egdb_clean_amps)} EGDB Clean Amps + "
        f"{len(idmt_rec)} IDMT Electric | Val: {len(egdb_val_di)} EGDB DI, "
        f"{len(egset12_rec)} EGSet12, {len(gs_val_rec)} GuitarSet",
        flush=True,
    )

    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=hcqt_cfg.frame_rate_hz)
    gs_train = load_or_cache_hcqt_tracks(gs_train_rec, args.cache_dir, hcqt_cfg, bp_ext, "50Hz GuitarSet train")
    gs_val = load_or_cache_hcqt_tracks(gs_val_rec, args.cache_dir, hcqt_cfg, bp_ext, "50Hz GuitarSet val")
    egdb_di_train = load_or_cache_hcqt_tracks(egdb_train_di, args.cache_dir, hcqt_cfg, bp_ext, "50Hz EGDB DI train")
    egdb_di_val = load_or_cache_hcqt_tracks(egdb_val_di, args.cache_dir, hcqt_cfg, bp_ext, "50Hz EGDB DI val")
    egdb_amp_train = load_or_cache_hcqt_tracks(egdb_clean_amps, args.cache_dir, hcqt_cfg, bp_ext, "50Hz EGDB Clean Amps")
    idmt_train = load_or_cache_hcqt_tracks(idmt_rec, args.cache_dir, hcqt_cfg, bp_ext, "50Hz IDMT Electric")
    egset12_val = load_or_cache_hcqt_tracks(egset12_rec, args.cache_dir, hcqt_cfg, bp_ext, "50Hz EGSet12")

    combined_train = gs_train + (egdb_di_train * 2) + egdb_amp_train + idmt_train
    train_ds = HcqtWindowDataset(
        combined_train,
        window_frames=train_cfg.window_frames,
        hop_frames=train_cfg.hop_frames,
        augment=True,
        bins_per_semitone=hcqt_cfg.bins_per_semitone,
    )
    val_ds = HcqtWindowDataset(
        egdb_di_val,
        window_frames=train_cfg.window_frames,
        hop_frames=train_cfg.window_frames,
        augment=False,
    )

    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False)

    model = HcqtConformerTranscriber(hcqt_cfg, conf_cfg, aux_pitch_dim=BASIC_PITCH_FEATURE_DIM)
    print(
        f"Device: {select_device()} | Params: {sum(p.numel() for p in model.parameters()):,} | "
        f"Windows: {len(train_ds)} train, {len(val_ds)} EGDB Clean DI val",
        flush=True,
    )

    fit_v2_conformer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        hcqt_config=hcqt_cfg,
        conformer_config=conf_cfg,
        train_config=train_cfg,
        checkpoint_path=args.checkpoint,
    )

    device = select_device()
    best_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])
    model.to(device)

    print("\n=== FINAL v2 3-BENCHMARK EVALUATION (50 Hz HCQT ResNet-Conformer) ===", flush=True)
    for name, split in (
        ("EGDB Clean DI (held-out)", egdb_di_val),
        ("EGSet12 Electric (unseen)", egset12_val),
        ("GuitarSet Acoustic (p05)", gs_val),
    ):
        m = evaluate_hcqt_tracks(model, split, train_cfg.window_frames, device)
        print(
            f"  {name:<26} | Multipitch F1={m.multipitch_f1:.3f} "
            f"| Tab F1={m.tab_f1:.3f} | TDR={m.tdr:.3f}",
            flush=True,
        )

    _benchmark_v2_latency(model, hcqt_cfg, device)


if __name__ == "__main__":
    main()
