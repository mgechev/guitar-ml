"""Train pitch-guided models fusing Basic Pitch ONNX posteriorgrams with CQT/SpectroStream."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from guitar_ml.config import AudioConfig, ModelConfig, TrainConfig
from guitar_ml.data import (
    WindowedTabDataset,
    discover_guitarset_tracks,
    load_or_cache_tracks,
    merge_cached_tracks,
    split_tracks_by_player,
)
from guitar_ml.data.basic_pitch import (
    BASIC_PITCH_FEATURE_DIM,
    BasicPitchExtractor,
    DEFAULT_BASIC_PITCH_ONNX,
)
from guitar_ml.data.spectrostream import SPECTROSTREAM_EMBEDDING_DIM
from guitar_ml.models import build_hybrid_transcriber
from guitar_ml.training import fit_transcriber, select_device


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Basic Pitch guided training."""
    parser = argparse.ArgumentParser(description="Train pitch-guided guitar tab model.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/guitarset"))
    parser.add_argument("--cqt-cache-dir", type=Path, default=Path("data/cache_cqt_25hz"))
    parser.add_argument("--bp-cache-dir", type=Path, default=Path("data/cache_basic_pitch_25hz"))
    parser.add_argument(
        "--ss-cache-dir", type=Path, default=Path("data/cache_spectrostream_25hz")
    )
    parser.add_argument("--bp-onnx", type=Path, default=DEFAULT_BASIC_PITCH_ONNX)
    parser.add_argument(
        "--include-spectrostream",
        action="store_true",
        help="Fuse CQT + BasicPitch + SpectroStream (tri-stream).",
    )
    parser.add_argument("--multipitch-loss-weight", type=float, default=1.0)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/cqt_basic_pitch.pt"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-player", type=str, default="05")
    return parser.parse_args()


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    """Cache Basic Pitch posteriorgrams and train the pitch-guided Transformer."""
    args = parse_args()
    audio_cfg = AudioConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_player_id=args.val_player,
    )
    _seed_everything(train_cfg.seed)

    all_tracks = discover_guitarset_tracks(args.data_dir)
    train_records, val_records = split_tracks_by_player(all_tracks, train_cfg.val_player_id)

    bp_extractor = BasicPitchExtractor(args.bp_onnx, target_fps=audio_cfg.frame_rate_hz)
    train_bp = load_or_cache_tracks(
        train_records,
        args.bp_cache_dir,
        audio_cfg,
        feature_extractor=bp_extractor.extract_from_file,
        frame_rate_hz=audio_cfg.frame_rate_hz,
        description="Extracting Basic Pitch (train)",
    )
    val_bp = load_or_cache_tracks(
        val_records,
        args.bp_cache_dir,
        audio_cfg,
        feature_extractor=bp_extractor.extract_from_file,
        frame_rate_hz=audio_cfg.frame_rate_hz,
        description="Extracting Basic Pitch (val)",
    )

    train_cqt = load_or_cache_tracks(train_records, args.cqt_cache_dir, audio_cfg)
    val_cqt = load_or_cache_tracks(val_records, args.cqt_cache_dir, audio_cfg)

    train_merged = merge_cached_tracks(train_cqt, train_bp)
    val_merged = merge_cached_tracks(val_cqt, val_bp)
    aux_dim = BASIC_PITCH_FEATURE_DIM
    mode_label = "CQT-CNN + BasicPitch"

    if args.include_spectrostream:
        train_ss = load_or_cache_tracks(train_records, args.ss_cache_dir, audio_cfg)
        val_ss = load_or_cache_tracks(val_records, args.ss_cache_dir, audio_cfg)
        train_merged = merge_cached_tracks(train_merged, train_ss)
        val_merged = merge_cached_tracks(val_merged, val_ss)
        aux_dim += SPECTROSTREAM_EMBEDDING_DIM
        mode_label = "Tri-Stream (CQT-CNN + BasicPitch + SpectroStream)"

    train_ds = WindowedTabDataset(train_merged, train_cfg.window_frames, train_cfg.hop_frames)
    val_ds = WindowedTabDataset(val_merged, train_cfg.window_frames, train_cfg.window_frames)

    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False)

    model = build_hybrid_transcriber(audio_cfg, aux_dim, model_cfg)
    param_count = sum(p.numel() for p in model.parameters())
    print(
        f"Device: {select_device()} | {mode_label} | Params: {param_count:,} | "
        f"MultipitchLossW={args.multipitch_loss_weight} | "
        f"Windows: {len(train_ds)} train, {len(val_ds)} val",
        flush=True,
    )

    fit_transcriber(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        audio_config=audio_cfg,
        model_config=model_cfg,
        train_config=train_cfg,
        checkpoint_path=args.checkpoint,
        multipitch_loss_weight=args.multipitch_loss_weight,
    )


if __name__ == "__main__":
    main()
