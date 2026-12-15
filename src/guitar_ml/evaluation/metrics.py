"""Pure evaluation metrics for polyphonic guitar tablature transcription."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI


@dataclass(frozen=True)
class EvaluationMetrics:
    """Standard Automatic Guitar Transcription frame-level metrics."""

    multipitch_precision: float
    multipitch_recall: float
    multipitch_f1: float
    tab_precision: float
    tab_recall: float
    tab_f1: float
    tdr: float  # Tablature Disambiguation Rate: tab_tp / multipitch_tp


@dataclass(frozen=True)
class _Counts:
    true_positives: int
    predicted_positives: int
    actual_positives: int


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0.0 else 0.0


def _precision_recall_f1(counts: _Counts) -> tuple[float, float, float]:
    precision = _safe_divide(counts.true_positives, counts.predicted_positives)
    recall = _safe_divide(counts.true_positives, counts.actual_positives)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)
    return precision, recall, f1


def _count_tab_matches(preds: np.ndarray, targets: np.ndarray) -> _Counts:
    pred_active = preds != SILENT_CLASS
    target_active = targets != SILENT_CLASS
    matches = pred_active & target_active & (preds == targets)
    return _Counts(
        true_positives=int(np.sum(matches)),
        predicted_positives=int(np.sum(pred_active)),
        actual_positives=int(np.sum(target_active)),
    )


def _frames_to_pitch_matrix(frames: np.ndarray) -> np.ndarray:
    """Convert (N, 6) fret classes into a boolean (N, 128) active-MIDI matrix."""
    num_frames = frames.shape[0]
    pitch_matrix = np.zeros((num_frames, 128), dtype=bool)
    row_indices = np.arange(num_frames)
    for string_idx in range(NUM_STRINGS):
        frets = frames[:, string_idx]
        active_mask = frets != SILENT_CLASS
        if not np.any(active_mask):
            continue
        pitches = frets[active_mask] + STANDARD_TUNING_MIDI[string_idx]
        valid = (pitches >= 0) & (pitches < 128)
        pitch_matrix[row_indices[active_mask][valid], pitches[valid]] = True
    return pitch_matrix


def _count_multipitch_matches(preds: np.ndarray, targets: np.ndarray) -> _Counts:
    pred_pitches = _frames_to_pitch_matrix(preds)
    target_pitches = _frames_to_pitch_matrix(targets)
    return _Counts(
        true_positives=int(np.sum(pred_pitches & target_pitches)),
        predicted_positives=int(np.sum(pred_pitches)),
        actual_positives=int(np.sum(target_pitches)),
    )


def compute_frame_metrics(
    pred_frames: np.ndarray,
    target_frames: np.ndarray,
) -> EvaluationMetrics:
    """Compute Multipitch F1, Tab F1, and Tablature Disambiguation Rate (TDR).

    Args:
        pred_frames: Predicted fret-class array with final dimension ``NUM_STRINGS``.
        target_frames: Ground-truth fret-class array of the same shape.

    Returns:
        Immutable ``EvaluationMetrics`` summary.
    """
    if pred_frames.shape != target_frames.shape or pred_frames.shape[-1] != NUM_STRINGS:
        raise ValueError(
            f"Expected matching (..., {NUM_STRINGS}) arrays, "
            f"got {pred_frames.shape} and {target_frames.shape}."
        )

    flat_preds = pred_frames.reshape(-1, NUM_STRINGS)
    flat_targets = target_frames.reshape(-1, NUM_STRINGS)

    tab_counts = _count_tab_matches(flat_preds, flat_targets)
    pitch_counts = _count_multipitch_matches(flat_preds, flat_targets)

    mp_p, mp_r, mp_f1 = _precision_recall_f1(pitch_counts)
    tab_p, tab_r, tab_f1 = _precision_recall_f1(tab_counts)
    tdr = min(1.0, _safe_divide(tab_counts.true_positives, pitch_counts.true_positives))

    return EvaluationMetrics(
        multipitch_precision=mp_p,
        multipitch_recall=mp_r,
        multipitch_f1=mp_f1,
        tab_precision=tab_p,
        tab_recall=tab_r,
        tab_f1=tab_f1,
        tdr=tdr,
    )
