"""Train v3: Factorized Pitch->Fretboard Onsets & Offsets HCQT ResNet-Conformer."""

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
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack, load_or_cache_hcqt_tracks
from guitar_ml.data.idmt import discover_idmt_tracks
from guitar_ml.data.v3_dataset import V3HcqtWindowDataset
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.v3_transcriber import FactorizedOnsetsOffsetsTranscriber
from guitar_ml.training import select_device
from guitar_ml.training.v3_trainer import (
    V3LossConfig,
    evaluate_v3_tracks,
    fit_v3_transcriber,
)

V2_BENCHMARK_REF: dict[str, tuple[float, float]] = {
    "EGDB Clean DI (held-out)": (0.768, 0.785),
    "EGSet12 Electric (unseen)": (0.649, 0.669),
    "GuitarSet Acoustic (p05)": (0.870, 0.873),
}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for v3 Factorized Onsets & Offsets training."""
    parser = argparse.ArgumentParser(description="Train v3 Factorized HCQT ResNet-Conformer.")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/v3_factorized_conformer.pt")
    )
    parser.add_argument(
        "--warm-start", type=Path, default=Path("checkpoints/v2_hcqt_conformer.pt")
    )
    parser.add_argument("--no-warm-start", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache_hcqt_50hz"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--window-frames", type=int, default=200)
    parser.add_argument("--hop-frames", type=int, default=120)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--silent-weight", type=float, default=0.60)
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


def _discover_egdb_clean_amps(egdb_root: Path) -> tuple[TrackRecord, ...]:
    extra: list[TrackRecord] = []
    for subdir in ("audio_Ftwin", "audio_JCjazz"):
        if (egdb_root / subdir).exists():
            recs = discover_egdb_tracks(egdb_root, audio_subdir=subdir)
            extra.extend(r for r in recs if r.player_id == "egdb_train")
    return tuple(extra)


def _load_all_splits(
    cache_dir: Path,
    hcqt_cfg: HcqtConfig,
) -> dict[str, tuple[CachedHcqtTrack, ...]]:
    gs_train_rec, gs_val_rec = split_tracks_by_player(
        discover_guitarset_tracks(Path("data/guitarset")), val_player_id="05"
    )
    egdb_di = discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI")
    egdb_train_di = tuple(r for r in egdb_di if r.player_id == "egdb_train")
    egdb_val_di = tuple(r for r in egdb_di if r.player_id == "egdb_val")
    egdb_amps = _discover_egdb_clean_amps(Path("data/egdb"))
    idmt_rec = discover_idmt_tracks(Path("data/idmt_smt_guitar"))
    egset12_rec = _discover_egset12_tracks(Path("data/egset12"))

    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=hcqt_cfg.frame_rate_hz)
    return {
        "gs_train": load_or_cache_hcqt_tracks(gs_train_rec, cache_dir, hcqt_cfg, bp_ext, "GuitarSet tr"),
        "gs_val": load_or_cache_hcqt_tracks(gs_val_rec, cache_dir, hcqt_cfg, bp_ext, "GuitarSet p05"),
        "egdb_di_train": load_or_cache_hcqt_tracks(egdb_train_di, cache_dir, hcqt_cfg, bp_ext, "EGDB DI tr"),
        "egdb_di_val": load_or_cache_hcqt_tracks(egdb_val_di, cache_dir, hcqt_cfg, bp_ext, "EGDB DI val"),
        "egdb_amp_train": load_or_cache_hcqt_tracks(egdb_amps, cache_dir, hcqt_cfg, bp_ext, "EGDB Amps"),
        "idmt_train": load_or_cache_hcqt_tracks(idmt_rec, cache_dir, hcqt_cfg, bp_ext, "IDMT Elec"),
        "egset12_val": load_or_cache_hcqt_tracks(egset12_rec, cache_dir, hcqt_cfg, bp_ext, "EGSet12"),
    }


def _benchmark_v3_latency(
    model: FactorizedOnsetsOffsetsTranscriber,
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
        f"v3 Conformer({device.type.upper()})={net_ms:.1f} ms | "
        f"Total(+BP~47ms)={hcqt_ms + net_ms + 47.0:.1f} ms",
        flush=True,
    )


def _evaluate_benchmarks(
    model: FactorizedOnsetsOffsetsTranscriber,
    splits: dict[str, tuple[CachedHcqtTrack, ...]],
    window_frames: int,
    device: torch.device,
) -> None:
    print("\n=== FINAL v3 3-BENCHMARK EVALUATION (Factorized Pitch + Offsets) ===", flush=True)
    for name, key in (
        ("EGDB Clean DI (held-out)", "egdb_di_val"),
        ("EGSet12 Electric (unseen)", "egset12_val"),
        ("GuitarSet Acoustic (p05)", "gs_val"),
    ):
        raw_m, dec_m = evaluate_v3_tracks(model, splits[key], window_frames, device)
        v2_raw, _ = V2_BENCHMARK_REF[name]
        print(
            f"  {name:<26} | "
            f"v3 Raw: MP={raw_m.multipitch_f1:.3f} Tab={raw_m.tab_f1:.3f} "
            f"(P={raw_m.tab_precision:.3f} R={raw_m.tab_recall:.3f}) TDR={raw_m.tdr:.3f} "
            f"[dTab vs v2={raw_m.tab_f1 - v2_raw:+.3f}]",
            flush=True,
        )
        print(
            f"  {'  + Offset-Ergonomic':<26} | "
            f"v3 Dec: MP={dec_m.multipitch_f1:.3f} Tab={dec_m.tab_f1:.3f} "
            f"(P={dec_m.tab_precision:.3f} R={dec_m.tab_recall:.3f}) TDR={dec_m.tdr:.3f} "
            f"[dTab vs v2={dec_m.tab_f1 - v2_raw:+.3f}]",
            flush=True,
        )


def _build_v3_loaders(
    splits: dict[str, tuple[CachedHcqtTrack, ...]],
    hcqt_cfg: HcqtConfig,
    train_cfg: TrainConfig,
) -> tuple[DataLoader, DataLoader]:
    combined_train = (
        splits["gs_train"]
        + (splits["egdb_di_train"] * 2)
        + splits["egdb_amp_train"]
        + splits["idmt_train"]
    )
    train_ds = V3HcqtWindowDataset(
        combined_train,
        window_frames=train_cfg.window_frames,
        hop_frames=train_cfg.hop_frames,
        augment=True,
        bins_per_semitone=hcqt_cfg.bins_per_semitone,
    )
    val_ds = V3HcqtWindowDataset(
        splits["egdb_di_val"],
        window_frames=train_cfg.window_frames,
        hop_frames=train_cfg.window_frames,
        augment=False,
    )
    return (
        DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False),
    )


def _build_v3_model(
    hcqt_cfg: HcqtConfig,
    conf_cfg: ConformerConfig,
    warm_start_path: Path,
    no_warm_start: bool,
    lr: float,
) -> tuple[FactorizedOnsetsOffsetsTranscriber, bool]:
    model = FactorizedOnsetsOffsetsTranscriber(
        hcqt_cfg, conf_cfg, aux_pitch_dim=BASIC_PITCH_FEATURE_DIM
    )
    if no_warm_start or not warm_start_path.exists():
        return model, False

    v2_ckpt = torch.load(warm_start_path, map_location="cpu", weights_only=True)
    loaded_keys = model.load_v2_backbone_weights(v2_ckpt["state_dict"])
    print(
        f"Warm-started {len(loaded_keys)} tensors from {warm_start_path} "
        f"(backbone_lr={lr * 0.25:.1e}, heads_lr={lr:.1e})",
        flush=True,
    )
    return model, True


def main() -> None:
    """Train v3 Factorized Onsets & Offsets Conformer and run 3-benchmark evaluation."""
    args = parse_args()
    hcqt_cfg = HcqtConfig()
    conf_cfg = ConformerConfig()
    train_cfg = TrainConfig(
        window_frames=args.window_frames,
        hop_frames=args.hop_frames,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        epochs=args.epochs,
        silent_class_weight=args.silent_weight,
    )
    loss_cfg = V3LossConfig(silent_class_weight=args.silent_weight)
    _seed_everything(train_cfg.seed)

    splits = _load_all_splits(args.cache_dir, hcqt_cfg)
    train_loader, val_loader = _build_v3_loaders(splits, hcqt_cfg, train_cfg)
    model, warm_started = _build_v3_model(
        hcqt_cfg, conf_cfg, args.warm_start, args.no_warm_start, train_cfg.learning_rate
    )
    print(
        f"v3 Factorized Conformer | Device: {select_device()} | "
        f"Params: {sum(p.numel() for p in model.parameters()):,} | "
        f"Windows: {len(train_loader.dataset)} train, {len(val_loader.dataset)} EGDB DI val | "
        f"silent_w={loss_cfg.silent_class_weight}",
        flush=True,
    )

    fit_v3_transcriber(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        hcqt_config=hcqt_cfg,
        conformer_config=conf_cfg,
        train_config=train_cfg,
        checkpoint_path=args.checkpoint,
        loss_config=loss_cfg,
        warm_started=warm_started,
    )

    device = select_device()
    best_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])
    model.to(device)
    print(f"\nLoaded best v3 checkpoint from epoch {best_ckpt['epoch']}.", flush=True)

    _evaluate_benchmarks(model, splits, train_cfg.window_frames, device)
    _benchmark_v3_latency(model, hcqt_cfg, device)


if __name__ == "__main__":
    main()
