"""Multi-domain training (GuitarSet + EGDB Clean DI + IDMT Electric) with 3-way benchmarking."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from guitar_ml.config import AudioConfig, ModelConfig, TrainConfig
from guitar_ml.data import (
    CachedTrack,
    TrackRecord,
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
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.idmt import discover_idmt_tracks
from guitar_ml.data.spectrostream import (
    SPECTROSTREAM_EMBEDDING_DIM,
    SPECTROSTREAM_FRAME_RATE_HZ,
    SpectroStreamExtractor,
)
from guitar_ml.evaluation import EvaluationMetrics, compute_frame_metrics
from guitar_ml.models import GuitarTabTranscriber, build_hybrid_transcriber
from guitar_ml.training import fit_transcriber, select_device

SS_WEIGHTS_DIR = Path("data/spectrostream/resources/spectrostream")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for multi-domain Electric DI + Acoustic training."""
    parser = argparse.ArgumentParser(description="Train multi-domain guitar tab models.")
    parser.add_argument("--mode", choices=("cqt_bp", "hybrid", "tristream"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--multipitch-loss-weight", type=float, default=1.0)
    parser.add_argument("--egdb-repeat", type=int, default=2)
    return parser.parse_args()


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _discover_egset12_tracks(dataset_root: Path) -> tuple[TrackRecord, ...]:
    records = [
        TrackRecord(
            track_id=f"egset12_{wav.stem}",
            player_id="egset12",
            audio_path=wav,
            annotation_path=wav.with_suffix(".jams"),
        )
        for wav in sorted(dataset_root.glob("*.wav"))
        if wav.with_suffix(".jams").exists()
    ]
    return tuple(records)


def _load_streams_for_records(
    records: tuple[TrackRecord, ...],
    mode: str,
    audio_cfg: AudioConfig,
    bp_ext: BasicPitchExtractor | None,
    ss_ext: SpectroStreamExtractor | None,
) -> tuple[CachedTrack, ...]:
    cqt = load_or_cache_tracks(
        records, Path("data/cache_cqt_25hz"), audio_cfg, description="CQT"
    )
    merged = cqt
    if mode in ("cqt_bp", "tristream"):
        assert bp_ext is not None
        bp = load_or_cache_tracks(
            records,
            Path("data/cache_basic_pitch_25hz"),
            audio_cfg,
            feature_extractor=bp_ext.extract_from_file,
            frame_rate_hz=audio_cfg.frame_rate_hz,
            description="BasicPitch",
        )
        merged = merge_cached_tracks(merged, bp)
    if mode in ("hybrid", "tristream"):
        assert ss_ext is not None
        ss = load_or_cache_tracks(
            records,
            Path("data/cache_spectrostream_25hz"),
            audio_cfg,
            feature_extractor=ss_ext.extract_from_file,
            frame_rate_hz=SPECTROSTREAM_FRAME_RATE_HZ,
            description="SpectroStream",
        )
        merged = merge_cached_tracks(merged, ss)
    return merged


def _aux_dim_for_mode(mode: str) -> int:
    if mode == "cqt_bp":
        return BASIC_PITCH_FEATURE_DIM
    if mode == "hybrid":
        return SPECTROSTREAM_EMBEDDING_DIM
    return BASIC_PITCH_FEATURE_DIM + SPECTROSTREAM_EMBEDDING_DIM


@torch.no_grad()
def _evaluate_track_set(
    model: GuitarTabTranscriber,
    tracks: tuple[CachedTrack, ...],
    window_frames: int,
    device: torch.device,
) -> EvaluationMetrics:
    model.eval()
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    for track in tracks:
        chunks: list[np.ndarray] = []
        for start in range(0, len(track.features), window_frames):
            chunk = track.features[start : start + window_frames]
            inp = torch.from_numpy(chunk).unsqueeze(0).to(device)
            logits = model(inp).frame_logits[0]
            chunks.append(torch.argmax(logits, dim=-1).cpu().numpy())
        all_preds.append(np.concatenate(chunks, axis=0))
        all_targets.append(track.targets)
    return compute_frame_metrics(
        np.concatenate(all_preds, axis=0), np.concatenate(all_targets, axis=0)
    )


def main() -> None:
    """Build combined Electric DI + Acoustic dataset, train, and evaluate on 3 benchmarks."""
    args = parse_args()
    audio_cfg = AudioConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size)
    _seed_everything(train_cfg.seed)

    gs_train_rec, gs_val_rec = split_tracks_by_player(
        discover_guitarset_tracks(Path("data/guitarset")), val_player_id="05"
    )
    egdb_all = discover_egdb_tracks(Path("data/egdb"))
    egdb_train_rec = tuple(r for r in egdb_all if r.player_id == "egdb_train")
    egdb_val_rec = tuple(r for r in egdb_all if r.player_id == "egdb_val")
    idmt_rec = discover_idmt_tracks(Path("data/idmt_smt_guitar"))
    egset12_rec = _discover_egset12_tracks(Path("data/egset12"))

    print(
        f"Mode: {args.mode} | Train: {len(gs_train_rec)} GuitarSet + "
        f"{len(egdb_train_rec)}x{args.egdb_repeat} EGDB DI + {len(idmt_rec)} IDMT Electric | "
        f"Val: {len(egdb_val_rec)} EGDB DI, {len(egset12_rec)} EGSet12, {len(gs_val_rec)} GuitarSet",
        flush=True,
    )

    bp_ext = (
        BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=audio_cfg.frame_rate_hz)
        if args.mode in ("cqt_bp", "tristream")
        else None
    )
    ss_ext = (
        SpectroStreamExtractor(SS_WEIGHTS_DIR)
        if args.mode in ("hybrid", "tristream")
        else None
    )

    gs_train = _load_streams_for_records(gs_train_rec, args.mode, audio_cfg, bp_ext, ss_ext)
    gs_val = _load_streams_for_records(gs_val_rec, args.mode, audio_cfg, bp_ext, ss_ext)
    egdb_train = _load_streams_for_records(egdb_train_rec, args.mode, audio_cfg, bp_ext, ss_ext)
    egdb_val = _load_streams_for_records(egdb_val_rec, args.mode, audio_cfg, bp_ext, ss_ext)
    idmt_train = _load_streams_for_records(idmt_rec, args.mode, audio_cfg, bp_ext, ss_ext)
    egset12_val = _load_streams_for_records(egset12_rec, args.mode, audio_cfg, bp_ext, ss_ext)

    combined_train = gs_train + (egdb_train * args.egdb_repeat) + idmt_train
    train_ds = WindowedTabDataset(
        combined_train,
        train_cfg.window_frames,
        train_cfg.hop_frames,
        cqt_bins_to_augment=audio_cfg.num_freq_bins,
    )
    val_ds = WindowedTabDataset(egdb_val, train_cfg.window_frames, train_cfg.window_frames)
    print(f"Windows: {len(train_ds)} train, {len(val_ds)} EGDB Clean DI val", flush=True)

    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False)

    aux_dim = _aux_dim_for_mode(args.mode)
    model = build_hybrid_transcriber(audio_cfg, aux_dim, model_cfg)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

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

    device = select_device()
    best_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])
    model.to(device)

    print(f"\n=== FINAL 3-BENCHMARK EVALUATION ({args.mode}) ===", flush=True)
    for name, split in (
        ("EGDB Clean DI (held-out)", egdb_val),
        ("EGSet12 Electric (unseen)", egset12_val),
        ("GuitarSet Acoustic (p05)", gs_val),
    ):
        m = _evaluate_track_set(model, split, train_cfg.window_frames, device)
        print(
            f"  {name:<26} | Multipitch F1={m.multipitch_f1:.3f} "
            f"| Tab F1={m.tab_f1:.3f} | TDR={m.tdr:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
