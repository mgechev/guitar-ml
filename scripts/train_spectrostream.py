"""Train and validate the Transformer Encoder using SpectroStream 25 Hz latents."""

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
    split_tracks_by_player,
)
from guitar_ml.data.spectrostream import (
    SPECTROSTREAM_FRAME_RATE_HZ,
    SpectroStreamExtractor,
)
from guitar_ml.evaluation import render_ascii_tab
from guitar_ml.models import build_embedding_transcriber
from guitar_ml.training import fit_transcriber, select_device

DEFAULT_WEIGHTS_DIR = Path("data/spectrostream/resources/spectrostream")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the SpectroStream A/B experiment."""
    parser = argparse.ArgumentParser(
        description="Train guitar-ml Transformer on SpectroStream 25 Hz latents."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/guitarset"))
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache_spectrostream_25hz"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/baseline_spectrostream.pt")
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-player", type=str, default="05")
    parser.add_argument("--num-rvq", type=int, default=64)
    return parser.parse_args()


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def _preview_validation_sample(
    checkpoint_path: Path,
    embedding_dim: int,
    sample_features: torch.Tensor,
    sample_targets: torch.Tensor,
) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_cfg = ModelConfig(**ckpt["model_config"])
    device = select_device()

    model = build_embedding_transcriber(embedding_dim, model_cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    logits = model(sample_features.unsqueeze(0).to(device)).frame_logits[0]
    preds = torch.argmax(logits, dim=-1).cpu().numpy()
    targets = sample_targets.numpy()

    print("\n--- Ground Truth Tab (Validation Preview) ---")
    print(render_ascii_tab(targets, columns_per_line=18, min_hold_frames=1))
    print("\n--- Predicted Tab (SpectroStream) ---")
    print(render_ascii_tab(preds, columns_per_line=18, min_hold_frames=2))


def main() -> None:
    """Extract/cache SpectroStream latents, train Transformer, and compare on held-out player."""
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
    print(
        f"Device: {select_device()} | Front-end: SpectroStream ({args.num_rvq} RVQ levels) | "
        f"Tracks: {len(train_records)} train, {len(val_records)} val",
        flush=True,
    )

    extractor = SpectroStreamExtractor(args.weights_dir, num_rvq_levels=args.num_rvq)
    train_cached = load_or_cache_tracks(
        train_records,
        args.cache_dir,
        audio_cfg,
        feature_extractor=extractor.extract_from_file,
        frame_rate_hz=SPECTROSTREAM_FRAME_RATE_HZ,
        description="Encoding SpectroStream (train)",
    )
    val_cached = load_or_cache_tracks(
        val_records,
        args.cache_dir,
        audio_cfg,
        feature_extractor=extractor.extract_from_file,
        frame_rate_hz=SPECTROSTREAM_FRAME_RATE_HZ,
        description="Encoding SpectroStream (val)",
    )

    train_ds = WindowedTabDataset(train_cached, train_cfg.window_frames, train_cfg.hop_frames)
    val_ds = WindowedTabDataset(val_cached, train_cfg.window_frames, train_cfg.window_frames)
    print(f"Windows: {len(train_ds)} train, {len(val_ds)} val", flush=True)

    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False)

    model = build_embedding_transcriber(extractor.embedding_dim, model_cfg)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}", flush=True)

    fit_transcriber(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        audio_config=audio_cfg,
        model_config=model_cfg,
        train_config=train_cfg,
        checkpoint_path=args.checkpoint,
    )

    sample_feats, sample_targets = val_ds[0]
    _preview_validation_sample(
        args.checkpoint, extractor.embedding_dim, sample_feats, sample_targets
    )


if __name__ == "__main__":
    main()
