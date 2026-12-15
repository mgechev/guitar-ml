"""Zero-shot benchmark of all trained models on the EGSet12 real electric guitar dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from guitar_ml.config import AudioConfig, ModelConfig
from guitar_ml.data import extract_cqt_from_file, load_jams_file, notes_to_tab_frames
from guitar_ml.data.basic_pitch import (
    BASIC_PITCH_FEATURE_DIM,
    BasicPitchExtractor,
    DEFAULT_BASIC_PITCH_ONNX,
)
from guitar_ml.data.spectrostream import (
    SPECTROSTREAM_EMBEDDING_DIM,
    SpectroStreamExtractor,
)
from guitar_ml.evaluation import EvaluationMetrics, compute_frame_metrics, render_ascii_tab
from guitar_ml.models import (
    GuitarTabTranscriber,
    build_cqt_transcriber,
    build_embedding_transcriber,
    build_hybrid_transcriber,
)
from guitar_ml.training import select_device

EGSET12_DIR = Path("data/egset12")
SS_WEIGHTS_DIR = Path("data/spectrostream/resources/spectrostream")


def _extract_egset12_streams(
    dataset_dir: Path,
    audio_cfg: AudioConfig,
) -> list[dict[str, np.ndarray]]:
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=audio_cfg.frame_rate_hz)
    ss_ext = SpectroStreamExtractor(SS_WEIGHTS_DIR)
    tracks: list[dict[str, np.ndarray]] = []

    for wav_path in sorted(dataset_dir.glob("*.wav")):
        jams_path = wav_path.with_suffix(".jams")
        if not jams_path.exists():
            continue
        cqt = extract_cqt_from_file(wav_path, audio_cfg)
        bp = bp_ext.extract_from_file(wav_path)
        ss = ss_ext.extract_from_file(wav_path)
        min_len = min(len(cqt), len(bp), len(ss))

        notes = load_jams_file(jams_path)
        targets = notes_to_tab_frames(notes, min_len, audio_cfg.frame_rate_hz)
        tracks.append(
            {
                "id": wav_path.stem,
                "cqt": cqt[:min_len],
                "bp": bp[:min_len],
                "ss": ss[:min_len],
                "targets": targets,
            }
        )
    return tracks


def _assemble_features(track: dict[str, np.ndarray], mode: str) -> np.ndarray:
    if mode == "cqt":
        return track["cqt"]
    if mode == "spectrostream":
        return track["ss"]
    if mode == "hybrid":
        return np.concatenate([track["cqt"], track["ss"]], axis=-1)
    if mode == "cqt_bp":
        return np.concatenate([track["cqt"], track["bp"]], axis=-1)
    if mode == "tristream":
        return np.concatenate([track["cqt"], track["bp"], track["ss"]], axis=-1)
    raise ValueError(f"Unknown mode: {mode}")


def _load_model(
    mode: str,
    checkpoint_path: Path,
    audio_cfg: AudioConfig,
    device: torch.device,
) -> GuitarTabTranscriber:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_cfg = ModelConfig(**ckpt["model_config"])
    if mode == "cqt":
        model = build_cqt_transcriber(audio_cfg, model_cfg)
    elif mode == "spectrostream":
        model = build_embedding_transcriber(SPECTROSTREAM_EMBEDDING_DIM, model_cfg)
    elif mode == "hybrid":
        model = build_hybrid_transcriber(audio_cfg, SPECTROSTREAM_EMBEDDING_DIM, model_cfg)
    elif mode == "cqt_bp":
        model = build_hybrid_transcriber(audio_cfg, BASIC_PITCH_FEATURE_DIM, model_cfg)
    else:
        model = build_hybrid_transcriber(
            audio_cfg, BASIC_PITCH_FEATURE_DIM + SPECTROSTREAM_EMBEDDING_DIM, model_cfg
        )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model


@torch.no_grad()
def _evaluate_model(
    mode: str,
    checkpoint_path: Path,
    tracks: list[dict[str, np.ndarray]],
    audio_cfg: AudioConfig,
    device: torch.device,
    window_frames: int = 125,
) -> tuple[EvaluationMetrics, np.ndarray]:
    model = _load_model(mode, checkpoint_path, audio_cfg, device)
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    first_track_pred: np.ndarray | None = None

    for track in tracks:
        feats = _assemble_features(track, mode)
        chunks: list[np.ndarray] = []
        for start in range(0, len(feats), window_frames):
            inp = torch.from_numpy(feats[start : start + window_frames]).unsqueeze(0).to(device)
            logits = model(inp).frame_logits[0]
            chunks.append(torch.argmax(logits, dim=-1).cpu().numpy())
        pred = np.concatenate(chunks, axis=0)
        if first_track_pred is None:
            first_track_pred = pred
        all_preds.append(pred)
        all_targets.append(track["targets"])

    metrics = compute_frame_metrics(
        np.concatenate(all_preds, axis=0), np.concatenate(all_targets, axis=0)
    )
    assert first_track_pred is not None
    return metrics, first_track_pred


def main() -> None:
    """Run zero-shot evaluation of all checkpoints on EGSet12 electric guitar."""
    audio_cfg = AudioConfig()
    device = select_device()
    print(f"Extracting CQT + BasicPitch + SpectroStream for EGSet12 ({device})...", flush=True)
    tracks = _extract_egset12_streams(EGSET12_DIR, audio_cfg)
    print(f"Loaded {len(tracks)} real electric guitar performances.\n", flush=True)

    candidates = [
        ("CQT-CNN", "cqt", Path("checkpoints/baseline_cqt.pt")),
        ("SpectroStream (64 RVQ)", "spectrostream", Path("checkpoints/baseline_spectrostream.pt")),
        ("Hybrid (CQT + SS)", "hybrid", Path("checkpoints/baseline_hybrid.pt")),
        ("CQT + BasicPitch", "cqt_bp", Path("checkpoints/cqt_basic_pitch.pt")),
        ("Tri-Stream (CQT+BP+SS)", "tristream", Path("checkpoints/tristream_cqt_bp_ss.pt")),
    ]

    best_label = ""
    best_tab_f1 = -1.0
    best_preview: np.ndarray | None = None

    print(f"{'Model':<26} | {'Multipitch F1':>13} | {'Tab F1':>8} | {'TDR':>8}")
    print("-" * 66)
    for label, mode, ckpt in candidates:
        if not ckpt.exists():
            continue
        metrics, preview = _evaluate_model(mode, ckpt, tracks, audio_cfg, device)
        print(
            f"{label:<26} | {metrics.multipitch_f1:13.3f} | "
            f"{metrics.tab_f1:8.3f} | {metrics.tdr:8.3f}",
            flush=True,
        )
        if metrics.tab_f1 > best_tab_f1:
            best_tab_f1 = metrics.tab_f1
            best_label = label
            best_preview = preview

    if best_preview is not None:
        print(f"\n--- EGSet12 Track 01 Ground Truth (first 6s) ---")
        print(render_ascii_tab(tracks[0]["targets"][:150], columns_per_line=20, min_hold_frames=1))
        print(f"\n--- EGSet12 Track 01 Predicted by {best_label} (Zero-Shot!) ---")
        print(render_ascii_tab(best_preview[:150], columns_per_line=20, min_hold_frames=2))


if __name__ == "__main__":
    main()
