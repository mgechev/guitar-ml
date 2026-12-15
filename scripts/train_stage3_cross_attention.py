"""Train and validate Stage 3: Encoder + Cross-Attention Tab Decoder."""

from __future__ import annotations

import argparse
from functools import partial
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
    tokens_to_tab_frames,
)
from guitar_ml.data.spectrostream import SPECTROSTREAM_EMBEDDING_DIM
from guitar_ml.evaluation import render_ascii_tab
from guitar_ml.models import build_cqt_transcriber, build_hybrid_transcriber
from guitar_ml.training import (
    collate_seq2seq_batch,
    decode_greedy_batch,
    fit_seq2seq_transcriber,
    select_device,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Stage 3 cross-attention training."""
    parser = argparse.ArgumentParser(description="Train Stage 3 Cross-Attention tab decoder.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/guitarset"))
    parser.add_argument("--cqt-cache-dir", type=Path, default=Path("data/cache_cqt_25hz"))
    parser.add_argument(
        "--ss-cache-dir", type=Path, default=Path("data/cache_spectrostream_25hz")
    )
    parser.add_argument(
        "--frontend", choices=("cqt", "hybrid"), default="cqt",
        help="Which audio front-end to feed into the Transformer encoder.",
    )
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/stage3_cross_attention.pt")
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--window-frames", type=int, default=50)
    parser.add_argument("--hop-frames", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--val-player", type=str, default="05")
    parser.add_argument("--decode-every", type=int, default=5)
    return parser.parse_args()


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_matching_encoder_weights(model: torch.nn.Module, init_path: Path) -> int:
    ckpt = torch.load(init_path, map_location="cpu", weights_only=True)
    source = ckpt["state_dict"]
    target = model.state_dict()
    matched = {
        k: v for k, v in source.items()
        if k in target and target[k].shape == v.shape
    }
    model.load_state_dict(matched, strict=False)
    return len(matched)


@torch.no_grad()
def _preview_cross_attention_sample(
    checkpoint_path: Path,
    frontend: str,
    sample_features: torch.Tensor,
    sample_targets: torch.Tensor,
) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    audio_cfg = AudioConfig(**ckpt["audio_config"])
    model_cfg = ModelConfig(**ckpt["model_config"])
    device = select_device()

    model = (
        build_hybrid_transcriber(audio_cfg, SPECTROSTREAM_EMBEDDING_DIM, model_cfg)
        if frontend == "hybrid"
        else build_cqt_transcriber(audio_cfg, model_cfg)
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tokens = decode_greedy_batch(
        model, sample_features.unsqueeze(0).to(device), max_decode_steps=240
    )[0]
    preds = tokens_to_tab_frames(tokens, num_frames=sample_targets.size(0))

    print("\n--- Ground Truth Tab (2.0s Validation Window) ---")
    print(render_ascii_tab(sample_targets.numpy(), columns_per_line=18, min_hold_frames=1))
    print("\n--- Predicted Tab (Stage 3 Cross-Attention Greedy Decode) ---")
    print(render_ascii_tab(preds, columns_per_line=18, min_hold_frames=2))


def main() -> None:
    """Run Stage 3 cross-attention training, greedy evaluation, and ASCII preview."""
    args = parse_args()
    audio_cfg = AudioConfig()
    model_cfg = ModelConfig(use_decoder=True, num_decoder_layers=3, max_seq_len=512)
    train_cfg = TrainConfig(
        window_frames=args.window_frames,
        hop_frames=args.hop_frames,
        batch_size=args.batch_size,
        epochs=args.epochs,
        val_player_id=args.val_player,
    )
    _seed_everything(train_cfg.seed)

    all_tracks = discover_guitarset_tracks(args.data_dir)
    train_records, val_records = split_tracks_by_player(all_tracks, train_cfg.val_player_id)

    train_cached = load_or_cache_tracks(train_records, args.cqt_cache_dir, audio_cfg)
    val_cached = load_or_cache_tracks(val_records, args.cqt_cache_dir, audio_cfg)
    if args.frontend == "hybrid":
        train_ss = load_or_cache_tracks(train_records, args.ss_cache_dir, audio_cfg)
        val_ss = load_or_cache_tracks(val_records, args.ss_cache_dir, audio_cfg)
        train_cached = merge_cached_tracks(train_cached, train_ss)
        val_cached = merge_cached_tracks(val_cached, val_ss)

    train_ds = WindowedTabDataset(train_cached, train_cfg.window_frames, train_cfg.hop_frames)
    val_ds = WindowedTabDataset(val_cached, train_cfg.window_frames, train_cfg.window_frames)
    collate_fn = partial(collate_seq2seq_batch, max_tokens=model_cfg.max_seq_len)

    train_loader = DataLoader(
        train_ds, batch_size=train_cfg.batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn
    )

    model = (
        build_hybrid_transcriber(audio_cfg, SPECTROSTREAM_EMBEDDING_DIM, model_cfg)
        if args.frontend == "hybrid"
        else build_cqt_transcriber(audio_cfg, model_cfg)
    )
    if args.init_from is not None and args.init_from.exists():
        loaded = _load_matching_encoder_weights(model, args.init_from)
        print(f"Warm-started {loaded} encoder tensors from {args.init_from}", flush=True)

    param_count = sum(p.numel() for p in model.parameters())
    print(
        f"Device: {select_device()} | Stage 3 Cross-Attention ({args.frontend}) | "
        f"Params: {param_count:,} | Windows: {len(train_ds)} train, {len(val_ds)} val",
        flush=True,
    )

    fit_seq2seq_transcriber(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        audio_config=audio_cfg,
        model_config=model_cfg,
        train_config=train_cfg,
        checkpoint_path=args.checkpoint,
        decode_every=args.decode_every,
    )

    sample_feats, sample_targets = val_ds[0]
    _preview_cross_attention_sample(
        args.checkpoint, args.frontend, sample_feats, sample_targets
    )


if __name__ == "__main__":
    main()
