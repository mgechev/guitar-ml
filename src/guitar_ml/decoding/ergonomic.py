"""Onset-gated ergonomic hand-position Viterbi/beam decoder for 6-string guitar tabs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from guitar_ml.config import MAX_FRET, NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS


@dataclass(frozen=True)
class ErgonomicDecodeConfig:
    """Hyperparameters balancing acoustic evidence, onset gating, and fretboard ergonomics."""

    silent_logit_bias: float = 0.60
    onset_threshold: float = 0.30
    onset_boost: float = 0.55
    sustain_bonus: float = 0.25
    untriggered_switch_penalty: float = 0.70
    hand_move_weight: float = 0.08
    max_comfortable_span: int = 4
    span_penalty_weight: float = 0.50
    hand_ema_alpha: float = 0.25
    min_hold_frames: int = 2
    top_k_candidates: int = 3


@dataclass(frozen=True)
class ErgonomicDecodeResult:
    """Decoded fret sequence and frame-by-frame tracked ergonomic hand center."""

    frets: np.ndarray  # [T, 6] int64
    hand_centers: np.ndarray  # [T] float32


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True) + 1e-12)
    return shifted - log_sum_exp


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _score_string_candidates(
    log_probs: np.ndarray,
    onset_prob: float,
    prev_fret: int,
    hand_center: float | None,
    config: ErgonomicDecodeConfig,
) -> np.ndarray:
    """Adjust one string's 21-class log-probabilities with onset, sustain, and hand priors."""
    scores = log_probs.astype(np.float64, copy=True)
    scores[SILENT_CLASS] += config.silent_logit_bias
    has_onset = onset_prob >= config.onset_threshold

    if has_onset:
        scores[:SILENT_CLASS] += config.onset_boost * onset_prob

    if prev_fret != SILENT_CLASS:
        scores[prev_fret] += config.sustain_bonus
        if not has_onset:
            other_mask = np.ones(NUM_FRET_CLASSES, dtype=bool)
            other_mask[prev_fret] = False
            other_mask[SILENT_CLASS] = False
            scores[other_mask] -= config.untriggered_switch_penalty

    if hand_center is not None and config.hand_move_weight > 0.0:
        frets = np.arange(1, MAX_FRET + 1, dtype=np.float64)
        distances = np.maximum(0.0, np.abs(frets - hand_center) - 1.5)
        scores[1:SILENT_CLASS] -= config.hand_move_weight * distances
    return scores


def _fretted_span(frets: tuple[int, ...] | np.ndarray) -> int:
    fretted = [int(f) for f in frets if 0 < int(f) < SILENT_CLASS]
    if len(fretted) < 2:
        return 0
    return max(fretted) - min(fretted)


def _resolve_chord_span(
    string_scores: np.ndarray,
    initial_frets: np.ndarray,
    config: ErgonomicDecodeConfig,
) -> np.ndarray:
    """Refine multi-string voicings when fretted span exceeds comfortable hand reach."""
    if _fretted_span(initial_frets) <= config.max_comfortable_span:
        return initial_frets

    candidates: list[list[int]] = []
    for s in range(NUM_STRINGS):
        chosen = int(initial_frets[s])
        if chosen == SILENT_CLASS:
            candidates.append([SILENT_CLASS])
            continue
        top_idx = np.argsort(string_scores[s])[::-1][: config.top_k_candidates].tolist()
        if chosen not in top_idx:
            top_idx.append(chosen)
        if SILENT_CLASS not in top_idx:
            top_idx.append(SILENT_CLASS)
        candidates.append(top_idx)

    best_score = -1e18
    best_voicing = initial_frets.copy()
    for voicing in product(*candidates):
        total = sum(float(string_scores[s, f]) for s, f in enumerate(voicing))
        excess = max(0, _fretted_span(voicing) - config.max_comfortable_span)
        total -= config.span_penalty_weight * excess
        if total > best_score:
            best_score = total
            best_voicing = np.asarray(voicing, dtype=np.int64)
    return best_voicing


def _remove_short_blips(frets: np.ndarray, min_hold_frames: int) -> np.ndarray:
    """Suppress isolated 1-frame active spikes while keeping legitimate sustained notes."""
    if min_hold_frames <= 1 or len(frets) < 3:
        return frets

    cleaned = frets.copy()
    num_frames = len(cleaned)
    for s in range(NUM_STRINGS):
        t = 0
        while t < num_frames:
            val = int(cleaned[t, s])
            end = t + 1
            while end < num_frames and int(cleaned[end, s]) == val:
                end += 1
            run_len = end - t
            if val != SILENT_CLASS and run_len < min_hold_frames:
                left = int(cleaned[t - 1, s]) if t > 0 else SILENT_CLASS
                right = int(cleaned[end, s]) if end < num_frames else SILENT_CLASS
                cleaned[t:end, s] = left if left == right else SILENT_CLASS
            t = end
    return cleaned


def decode_ergonomic_frames(
    frame_logits: np.ndarray,
    onset_logits: np.ndarray | None = None,
    config: ErgonomicDecodeConfig | None = None,
    initial_prev_frets: np.ndarray | None = None,
    initial_hand_center: float | None = None,
) -> ErgonomicDecodeResult:
    """Decode [T, 6, 21] frame logits and [T, 6] onset logits into playable guitar tabs."""
    cfg = config or ErgonomicDecodeConfig()
    num_frames = len(frame_logits)
    if num_frames == 0:
        return ErgonomicDecodeResult(
            frets=np.empty((0, NUM_STRINGS), dtype=np.int64),
            hand_centers=np.empty((0,), dtype=np.float32),
        )

    log_probs = _log_softmax(frame_logits)
    onset_probs = (
        _sigmoid(onset_logits)
        if onset_logits is not None
        else np.zeros((num_frames, NUM_STRINGS), dtype=np.float32)
    )

    prev_frets = (
        initial_prev_frets.astype(np.int64, copy=True)
        if initial_prev_frets is not None
        else np.full((NUM_STRINGS,), SILENT_CLASS, dtype=np.int64)
    )
    hand_center: float | None = initial_hand_center
    decoded = np.full((num_frames, NUM_STRINGS), SILENT_CLASS, dtype=np.int64)
    hand_centers = np.full((num_frames,), np.nan, dtype=np.float32)

    for t in range(num_frames):
        string_scores = np.empty((NUM_STRINGS, NUM_FRET_CLASSES), dtype=np.float64)
        for s in range(NUM_STRINGS):
            string_scores[s] = _score_string_candidates(
                log_probs[t, s],
                float(onset_probs[t, s]),
                int(prev_frets[s]),
                hand_center,
                cfg,
            )

        best = np.argmax(string_scores, axis=-1).astype(np.int64)
        best = _resolve_chord_span(string_scores, best, cfg)
        decoded[t] = best
        prev_frets = best

        fretted = [int(f) for f in best if 0 < int(f) < SILENT_CLASS]
        if fretted:
            mean_fret = float(np.mean(fretted))
            hand_center = (
                mean_fret
                if hand_center is None
                else (1.0 - cfg.hand_ema_alpha) * hand_center + cfg.hand_ema_alpha * mean_fret
            )
        if hand_center is not None:
            hand_centers[t] = float(hand_center)

    decoded = _remove_short_blips(decoded, cfg.min_hold_frames)
    return ErgonomicDecodeResult(frets=decoded, hand_centers=hand_centers)
