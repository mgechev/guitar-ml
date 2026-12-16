"""Transcribe any clean guitar WAV/FLAC recording using CQT, SpectroStream, Hybrid, or Stage 3."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from guitar_ml.config import AudioConfig, ModelConfig
from guitar_ml.data import extract_cqt_from_file, tokens_to_tab_frames
from guitar_ml.data.spectrostream import (
    SPECTROSTREAM_EMBEDDING_DIM,
    SpectroStreamExtractor,
)
from guitar_ml.evaluation import render_ascii_tab
from guitar_ml.models import (
    GuitarTabTranscriber,
    build_cqt_transcriber,
    build_embedding_transcriber,
    build_hybrid_transcriber,
)
from guitar_ml.training import decode_greedy_batch, select_device

DEFAULT_SS_WEIGHTS = Path("data/spectrostream/resources/spectrostream")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for single-file guitar transcription."""
    parser = argparse.ArgumentParser(description="Transcribe a guitar WAV/FLAC file to ASCII tabs.")
    parser.add_argument("audio_path", type=Path, help="Path to a WAV/FLAC guitar recording.")
    parser.add_argument(
        "--mode",
        choices=("v2", "cqt", "spectrostream", "hybrid", "stage3_cqt", "stage3_hybrid"),
        default="v2",
        help="Model architecture matching the checkpoint.",
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/v2_hcqt_conformer.pt"))
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_SS_WEIGHTS)
    parser.add_argument("--window-frames", type=int, default=200)
    parser.add_argument("--min-hold-frames", type=int, default=2)
    return parser.parse_args()


def _extract_features(
    mode: str,
    audio_path: Path,
    audio_cfg: AudioConfig,
    weights_dir: Path,
) -> np.ndarray:
    needs_cqt = mode in ("cqt", "hybrid", "stage3_cqt", "stage3_hybrid")
    needs_ss = mode in ("spectrostream", "hybrid", "stage3_hybrid")

    cqt = extract_cqt_from_file(audio_path, audio_cfg) if needs_cqt else None
    ss = (
        SpectroStreamExtractor(weights_dir).extract_from_file(audio_path)
        if needs_ss
        else None
    )

    if cqt is not None and ss is not None:
        min_len = min(len(cqt), len(ss))
        return np.concatenate([cqt[:min_len], ss[:min_len]], axis=-1)
    assert cqt is not None or ss is not None
    return cqt if cqt is not None else ss


def _build_model_for_mode(
    mode: str,
    audio_cfg: AudioConfig,
    model_cfg: ModelConfig,
) -> GuitarTabTranscriber:
    if mode in ("cqt", "stage3_cqt"):
        return build_cqt_transcriber(audio_cfg, model_cfg)
    if mode == "spectrostream":
        return build_embedding_transcriber(SPECTROSTREAM_EMBEDDING_DIM, model_cfg)
    return build_hybrid_transcriber(audio_cfg, SPECTROSTREAM_EMBEDDING_DIM, model_cfg)


@torch.no_grad()
def predict_full_track(
    features: np.ndarray,
    model: GuitarTabTranscriber,
    window_frames: int,
    use_cross_attention: bool,
    device: torch.device,
) -> np.ndarray:
    """Run chunked inference over an arbitrary-length feature matrix."""
    predictions: list[np.ndarray] = []
    for start in range(0, len(features), window_frames):
        chunk = features[start : start + window_frames]
        tensor = torch.from_numpy(chunk).unsqueeze(0).to(device)
        if use_cross_attention:
            tokens = decode_greedy_batch(model, tensor, max_decode_steps=240)[0]
            predictions.append(tokens_to_tab_frames(tokens, num_frames=len(chunk)))
        else:
            logits = model(tensor).frame_logits[0]
            predictions.append(torch.argmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(predictions, axis=0)


def _transcribe_v2(audio_path: Path, checkpoint: Path, min_hold_frames: int) -> str:
    from guitar_ml.decoding import ErgonomicDecodeConfig
    from guitar_ml.live.engine import LiveChordEngine

    engine = LiveChordEngine(
        project_root=Path(__file__).resolve().parent.parent,
        v2_checkpoint=checkpoint,
        ergonomic_config=ErgonomicDecodeConfig(min_hold_frames=min_hold_frames),
    )
    payload = engine.analyze_file(audio_path, track_id=audio_path.stem, decoder="ergonomic")
    chords = " -> ".join(ev["symbol"] for ev in payload.progression[:24])
    frames = np.asarray(
        [[20 if f is None else int(f) for f in fr["frets"]] for fr in payload.frames],
        dtype=np.int64,
    )
    header = f"Detected Chords: {chords}\n" if chords else ""
    return header + render_ascii_tab(frames, min_hold_frames=min_hold_frames)


def main() -> None:
    """Load checkpoint, transcribe the audio file, and print ASCII tabs."""
    args = parse_args()
    if args.mode == "v2":
        print(_transcribe_v2(args.audio_path, args.checkpoint, args.min_hold_frames))
        return

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    audio_cfg = AudioConfig(**ckpt["audio_config"])
    model_cfg = ModelConfig(**ckpt["model_config"])
    device = select_device()

    model = _build_model_for_mode(args.mode, audio_cfg, model_cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    use_cross_attn = args.mode.startswith("stage3_")
    window = 50 if use_cross_attn else args.window_frames
    features = _extract_features(args.mode, args.audio_path, audio_cfg, args.weights_dir)
    pred_frames = predict_full_track(features, model, window, use_cross_attn, device)
    print(render_ascii_tab(pred_frames, min_hold_frames=args.min_hold_frames))


if __name__ == "__main__":
    main()
