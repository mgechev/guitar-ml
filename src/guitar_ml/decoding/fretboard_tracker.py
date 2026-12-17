"""Stage 2 decoupled FretboardPathTracker: routes Stage-1 detected pitches to playable tabs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from guitar_ml.config import MAX_FRET, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data.basic_pitch import GUITAR_MIN_MIDI, GUITAR_NUM_PITCHES


@dataclass(frozen=True)
class FretboardTrackerConfig:
    """Weights balancing acoustic string-timbre tie-breaking, ergonomics, and hand history."""

    pitch_threshold: float = 0.48
    onset_pitch_threshold: float = 0.36
    exit_pitch_threshold: float = 0.34
    onset_prob_threshold: float = 0.25
    acoustic_weight: float = 4.00
    acoustic_conf_scale: float = 0.35
    hand_move_weight: float = 0.35
    span_weight: float = 0.55
    same_position_bonus: float = 0.65
    fret_height_penalty: float = 0.03
    max_search_span: int = 6
    beam_width: int = 12
    min_pitch_hold_frames: int = 3
    silence_reset_frames: int = 25  # 0.5 s gap softens hand-jump penalty


def _build_pitch_to_candidates() -> dict[int, tuple[tuple[int, int], ...]]:
    mapping: dict[int, tuple[tuple[int, int], ...]] = {}
    for idx in range(GUITAR_NUM_PITCHES):
        midi = GUITAR_MIN_MIDI + idx
        opts = [
            (s, midi - STANDARD_TUNING_MIDI[s])
            for s in range(NUM_STRINGS)
            if 0 <= midi - STANDARD_TUNING_MIDI[s] <= MAX_FRET
        ]
        mapping[midi] = tuple(opts)
    return mapping


PITCH_TO_FRET_CANDIDATES: dict[int, tuple[tuple[int, int], ...]] = _build_pitch_to_candidates()


def _softmax_and_log_softmax(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / (np.sum(exp, axis=-1, keepdims=True) + 1e-12)
    return probs, np.log(probs + 1e-9)


def _voicing_hand_center(voicing: tuple[int, ...]) -> float | None:
    fretted = [f for f in voicing if 0 < f < SILENT_CLASS]
    if not fretted:
        return None
    return float(sum(fretted)) / len(fretted)


def _voicing_span(voicing: tuple[int, ...]) -> int:
    fretted = [f for f in voicing if 0 < f < SILENT_CLASS]
    if len(fretted) < 2:
        return 0
    return max(fretted) - min(fretted)


def _relative_pitch_acoustic_scores(
    frame_probs: np.ndarray | None,
    frame_log_probs: np.ndarray,
    midi: int,
    conf_scale: float,
) -> dict[tuple[int, int], float]:
    """Normalize string-assignment scores strictly across valid (string, fret) options for ``midi``."""
    opts = PITCH_TO_FRET_CANDIDATES.get(midi, ())
    if not opts:
        return {}
    if frame_probs is not None:
        peak_prob = max(float(frame_probs[s, f]) for s, f in opts)
        gate = min(1.0, peak_prob / max(1e-6, conf_scale))
    else:
        gate = 1.0
    raw = np.array([float(frame_log_probs[s, f]) for s, f in opts], dtype=np.float64)
    shifted = raw - np.max(raw)
    log_norm = shifted - np.log(np.sum(np.exp(shifted)) + 1e-12)
    return {opt: gate * float(log_norm[i]) for i, opt in enumerate(opts)}


def enumerate_chord_voicings(
    pitches: tuple[int, ...],
    frame_probs: np.ndarray | None,
    frame_log_probs: np.ndarray | None,
    config: FretboardTrackerConfig,
) -> list[tuple[tuple[int, ...], float]]:
    """Enumerate top physically valid 6-string fingerings for a set of MIDI pitches."""
    valid_pitches = sorted(p for p in pitches if PITCH_TO_FRET_CANDIDATES.get(p))[:NUM_STRINGS]
    if not valid_pitches:
        return [((SILENT_CLASS,) * NUM_STRINGS, 0.0)]

    per_pitch_scores = [
        _relative_pitch_acoustic_scores(
            frame_probs, frame_log_probs, p, config.acoustic_conf_scale
        )
        if frame_log_probs is not None
        else {}
        for p in valid_pitches
    ]
    results: list[tuple[tuple[int, ...], float]] = []
    current = [SILENT_CLASS] * NUM_STRINGS

    def backtrack(idx: int, min_f: int, max_f: int, acc_score: float) -> None:
        if idx == len(valid_pitches):
            span = max(0, max_f - min_f) if max_f > 0 else 0
            erg = -config.span_weight * max(0, span - 3)
            fretted = [f for f in current if 0 < f < SILENT_CLASS]
            if fretted:
                erg -= config.fret_height_penalty * (sum(fretted) / len(fretted))
            results.append((tuple(current), acc_score + erg))
            return

        midi = valid_pitches[idx]
        scores_map = per_pitch_scores[idx]
        for s, f in PITCH_TO_FRET_CANDIDATES[midi]:
            if current[s] != SILENT_CLASS:
                continue
            next_min = min(min_f, f) if (f > 0 and min_f > 0) else (f if f > 0 else min_f)
            next_max = max(max_f, f) if f > 0 else max_f
            if next_min > 0 and (next_max - next_min) > config.max_search_span:
                continue
            current[s] = f
            ac = config.acoustic_weight * scores_map.get((s, f), 0.0)
            backtrack(idx + 1, next_min, next_max, acc_score + ac)
            current[s] = SILENT_CLASS

    backtrack(0, 0, 0, 0.0)
    if not results:
        # Relax span constraint if a wide/noisy pitch set has no tight voicing.
        return [_greedy_fallback_voicing(valid_pitches, per_pitch_scores, config)]

    results.sort(key=lambda item: item[1], reverse=True)
    return results[: config.beam_width]


def _greedy_fallback_voicing(
    valid_pitches: list[int],
    per_pitch_scores: list[dict[tuple[int, int], float]],
    config: FretboardTrackerConfig,
) -> tuple[tuple[int, ...], float]:
    voicing = [SILENT_CLASS] * NUM_STRINGS
    total = 0.0
    for idx, midi in enumerate(valid_pitches):
        opts = [
            (per_pitch_scores[idx].get((s, f), -0.05 * f), s, f)
            for s, f in PITCH_TO_FRET_CANDIDATES[midi]
            if voicing[s] == SILENT_CLASS
        ]
        if opts:
            sc, s, f = max(opts)
            voicing[s] = f
            total += config.acoustic_weight * sc
    return tuple(voicing), total


def _transition_score(
    prev_voicing: tuple[int, ...],
    prev_hand: float | None,
    curr_voicing: tuple[int, ...],
    gap_frames: int,
    config: FretboardTrackerConfig,
) -> float:
    """Score fretboard movement from ``prev_voicing`` to ``curr_voicing``."""
    # After a silence gap, hand has time to relocate smoothly.
    gap_decay = max(0.25, 1.0 - gap_frames / max(1, config.silence_reset_frames))
    score = 0.0

    # Reward keeping identical (string, fret) positions across adjacent events.
    if gap_frames <= 2:
        for s in range(NUM_STRINGS):
            if curr_voicing[s] != SILENT_CLASS and curr_voicing[s] == prev_voicing[s]:
                score += config.same_position_bonus

    curr_hand = _voicing_hand_center(curr_voicing)
    if prev_hand is not None and curr_hand is not None:
        jump = abs(curr_hand - prev_hand)
        score -= config.hand_move_weight * gap_decay * jump
    return score


def _threshold_pitch_matrix(
    pitch_probs: np.ndarray,
    pitch_onsets: np.ndarray | None,
    config: FretboardTrackerConfig,
) -> np.ndarray:
    """Convert [T, 49] pitch probabilities into a hysteresis-smoothed [T, 49] roll."""
    num_frames, num_pitches = pitch_probs.shape
    active = np.zeros((num_frames, num_pitches), dtype=bool)
    hi = config.pitch_threshold
    lo = min(hi, config.exit_pitch_threshold)
    ons_hi = min(hi, config.onset_pitch_threshold)

    for t in range(num_frames):
        prev = active[t - 1] if t > 0 else np.zeros(num_pitches, dtype=bool)
        if pitch_onsets is not None and pitch_onsets.shape == pitch_probs.shape:
            has_onset = pitch_onsets[t] >= config.onset_prob_threshold
        elif pitch_onsets is not None:
            has_onset = np.max(pitch_onsets[t]) >= config.onset_prob_threshold
        else:
            has_onset = False
        enter = np.where(has_onset, pitch_probs[t] >= ons_hi, pitch_probs[t] >= hi)
        active[t] = np.where(prev, pitch_probs[t] >= lo, enter)

    if config.min_pitch_hold_frames > 1 and num_frames >= 3:
        cleaned = active.copy()
        for p in range(num_pitches):
            t = 0
            while t < num_frames:
                if not cleaned[t, p]:
                    t += 1
                    continue
                end = t + 1
                while end < num_frames and cleaned[end, p]:
                    end += 1
                if (end - t) < config.min_pitch_hold_frames:
                    cleaned[t:end, p] = False
                t = end
        return cleaned
    return active


def _segment_pitch_events(
    active_roll: np.ndarray,
) -> list[tuple[int, int, tuple[int, ...]]]:
    """Group consecutive frames with identical active MIDI pitch sets into spans."""
    num_frames = len(active_roll)
    if num_frames == 0:
        return []

    spans: list[tuple[int, int, tuple[int, ...]]] = []
    cur_pitches = tuple(int(p + GUITAR_MIN_MIDI) for p in np.flatnonzero(active_roll[0]))
    start = 0
    for t in range(1, num_frames):
        pitches = tuple(int(p + GUITAR_MIN_MIDI) for p in np.flatnonzero(active_roll[t]))
        if pitches != cur_pitches:
            spans.append((start, t, cur_pitches))
            start = t
            cur_pitches = pitches
    spans.append((start, num_frames, cur_pitches))
    return spans


def track_fretboard_path(
    pitch_probs: np.ndarray,
    acoustic_frame_logits: np.ndarray | None = None,
    onset_probs: np.ndarray | None = None,
    config: FretboardTrackerConfig | None = None,
    causal_only: bool = False,
    raw_assign_logits: bool = False,
) -> np.ndarray:
    """Route Stage-1 [T, 49] pitch probabilities onto a smooth [T, 6] fretboard path.

    Set ``raw_assign_logits=True`` when passing Stage-2 ``V4FretboardAssigner`` [T, 6, 20]
    logits (which are already calibrated across strings per pitch, not per-string softmax).
    """
    cfg = config or FretboardTrackerConfig()
    num_frames = len(pitch_probs)
    if num_frames == 0:
        return np.empty((0, NUM_STRINGS), dtype=np.int64)

    active_roll = _threshold_pitch_matrix(pitch_probs, onset_probs, cfg)
    spans = _segment_pitch_events(active_roll)
    if acoustic_frame_logits is None:
        probs, log_probs = None, None
    elif raw_assign_logits:
        probs, log_probs = None, acoustic_frame_logits.astype(np.float64, copy=False)
    else:
        probs, log_probs = _softmax_and_log_softmax(acoustic_frame_logits)

    # Viterbi DP over non-silent pitch events (keeps silent spans empty).
    silent_voicing = (SILENT_CLASS,) * NUM_STRINGS
    beam: list[tuple[float, tuple[int, ...], float | None, list[tuple[int, ...]]]] = [
        (0.0, silent_voicing, None, [])
    ]
    silence_gap = 0
    event_indices: list[int] = []

    for span_idx, (start, end, pitches) in enumerate(spans):
        valid_pitches = tuple(p for p in pitches if PITCH_TO_FRET_CANDIDATES.get(p))
        if not valid_pitches:
            silence_gap += end - start
            continue
        event_indices.append(span_idx)
        mean_p = probs[start:end].mean(axis=0) if probs is not None else None
        mean_lp = log_probs[start:end].mean(axis=0) if log_probs is not None else None
        candidates = enumerate_chord_voicings(valid_pitches, mean_p, mean_lp, cfg)

        next_beam: list[tuple[float, tuple[int, ...], float | None, list[tuple[int, ...]]]] = []
        for cand_v, emit_score in candidates:
            best_total = -1e18
            best_prev = None
            for prev_score, prev_v, prev_hand, path in beam:
                trans = _transition_score(prev_v, prev_hand, cand_v, silence_gap, cfg)
                total = prev_score + trans + emit_score
                if total > best_total:
                    best_total = total
                    next_hand = _voicing_hand_center(cand_v)
                    merged_hand = next_hand if next_hand is not None else prev_hand
                    best_prev = (total, cand_v, merged_hand, path + [cand_v])
            if best_prev is not None:
                next_beam.append(best_prev)

        next_beam.sort(key=lambda item: item[0], reverse=True)
        beam = next_beam[:1] if causal_only else next_beam[: cfg.beam_width]
        silence_gap = 0

    best_path = beam[0][3] if beam else []
    out = np.full((num_frames, NUM_STRINGS), SILENT_CLASS, dtype=np.int64)
    for ev_pos, span_idx in enumerate(event_indices):
        start, end, _ = spans[span_idx]
        out[start:end] = np.asarray(best_path[ev_pos], dtype=np.int64)
    return out
