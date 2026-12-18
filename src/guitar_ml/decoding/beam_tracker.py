"""Stateful Fixed-Lag Soft-Probability Beam Fretboard Tracker for offline & live decoding.

Eliminates greedy per-frame string flipping and hard pitch thresholds by maintaining
a beam of `(hand_center, prev_frets, sustain_age)` hypotheses scored jointly by:
  1. Calibrated acoustic fret log-probabilities (with onset-guarded offset suppression)
  2. Soft 49-pitch log-odds agreement
  3. Biomechanical chord span & hand-shift cost (open strings exempt from span)
  4. Same-fret hold hysteresis (prevents mid-note e0 <-> B5 flashing without 120ms lag)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from guitar_ml.config import MAX_FRET, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data.basic_pitch import GUITAR_MIN_MIDI


@dataclass(frozen=True)
class BeamTrackerConfig:
    """Hyperparameters for the stateful fixed-lag fretboard beam tracker."""

    beam_width: int = 8
    top_k_per_string: int = 3
    silent_logit_bias: float = 0.0
    pitch_logit_weight: float = 0.25
    offset_threshold: float = 0.40
    onset_guard_threshold: float = 0.42
    offset_penalty: float = 1.8
    same_fret_hold_bonus: float = 0.85
    same_pitch_switch_penalty: float = 1.90
    hand_move_cost: float = 0.09
    max_comfortable_span: int = 4
    span_overflow_cost: float = 0.90
    duplicate_pitch_penalty: float = 3.50
    hand_ema_alpha: float = 0.25


@dataclass(frozen=True)
class _BeamHyp:
    """Immutable beam hypothesis carried across frames."""

    score: float
    frets: tuple[int, ...]
    hand_center: float
    path_idx: int


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x.astype(np.float32, copy=False), -30.0, 30.0)))


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True) + 1e-12)


def _prepare_frame_scores(
    frame_logits: np.ndarray,
    onset_logits: np.ndarray,
    offset_logits: np.ndarray,
    pitch_logits: np.ndarray | None,
    cfg: BeamTrackerConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine fret log-probs, onset-guarded offset suppression, and soft pitch log-odds."""
    adj = np.array(frame_logits, dtype=np.float32, copy=True)
    adj[..., SILENT_CLASS] += cfg.silent_logit_bias

    onset_probs = _sigmoid(onset_logits)
    offset_probs = _sigmoid(offset_logits)
    release = (offset_probs >= cfg.offset_threshold) & (onset_probs < cfg.onset_guard_threshold)
    if np.any(release):
        adj[release, :SILENT_CLASS] -= cfg.offset_penalty * offset_probs[release, None]

    if pitch_logits is not None and cfg.pitch_logit_weight != 0.0:
        for s in range(NUM_STRINGS):
            base = STANDARD_TUNING_MIDI[s] - GUITAR_MIN_MIDI
            for f in range(SILENT_CLASS):
                p_idx = min(pitch_logits.shape[-1] - 1, base + f)
                adj[:, s, f] += cfg.pitch_logit_weight * pitch_logits[:, p_idx]

    return _log_softmax(adj), onset_probs


def _enumerate_frame_voicings(
    string_scores: np.ndarray,
    top_k: int,
    max_candidates: int = 24,
) -> list[tuple[float, tuple[int, ...]]]:
    """Prune 21^6 voicings per frame down to top-scoring acoustic chord candidates."""
    beam: list[tuple[float, list[int]]] = [(0.0, [])]
    for s in range(NUM_STRINGS):
        row = string_scores[s]
        top_idx = np.argpartition(row, -top_k)[-top_k:]
        # Always keep silent class reachable so quiet/muted strings stay valid
        cands = set(int(i) for i in top_idx)
        cands.add(SILENT_CLASS)
        next_beam: list[tuple[float, list[int]]] = []
        for sc, partial in beam:
            for fret in cands:
                next_beam.append((sc + float(row[fret]), partial + [fret]))
        next_beam.sort(key=lambda x: x[0], reverse=True)
        beam = next_beam[:max_candidates]
    return [(sc, tuple(fr)) for sc, fr in beam]


def _voicing_ergonomic_cost(frets: tuple[int, ...], cfg: BeamTrackerConfig) -> float:
    """Compute within-frame hand span and duplicate-pitch penalty (open strings exempt)."""
    fretted = [f for f in frets if 0 < f <= MAX_FRET]
    cost = 0.0
    if len(fretted) >= 2:
        span = max(fretted) - min(fretted)
        if span > cfg.max_comfortable_span:
            cost += cfg.span_overflow_cost * (span - cfg.max_comfortable_span)

    seen_pitches: set[int] = set()
    for s, f in enumerate(frets):
        if f == SILENT_CLASS:
            continue
        midi = STANDARD_TUNING_MIDI[s] + f
        if midi in seen_pitches:
            cost += cfg.duplicate_pitch_penalty
        else:
            seen_pitches.add(midi)
    return cost


def _transition_score(
    prev: _BeamHyp,
    frets: tuple[int, ...],
    onset_row: np.ndarray,
    cfg: BeamTrackerConfig,
) -> tuple[float, float]:
    """Score temporal continuity, same-pitch string-jump hysteresis, and hand movement."""
    bonus = 0.0
    prev_pitches = {
        STANDARD_TUNING_MIDI[s] + prev.frets[s]: s
        for s in range(NUM_STRINGS)
        if prev.frets[s] != SILENT_CLASS
    }
    for s in range(NUM_STRINGS):
        f = frets[s]
        if f == SILENT_CLASS:
            continue
        if f == prev.frets[s]:
            bonus += cfg.same_fret_hold_bonus
        else:
            midi = STANDARD_TUNING_MIDI[s] + f
            prev_s = prev_pitches.get(midi)
            if prev_s is not None and prev_s != s and float(onset_row[s]) < cfg.onset_guard_threshold:
                # Penalize mid-note string jumps for the exact same pitch without a new pluck
                bonus -= cfg.same_pitch_switch_penalty

    fretted = [f for f in frets if 0 < f <= MAX_FRET]
    if fretted:
        mean_f = sum(fretted) / len(fretted)
        bonus -= cfg.hand_move_cost * abs(mean_f - prev.hand_center)
        new_center = (1.0 - cfg.hand_ema_alpha) * prev.hand_center + cfg.hand_ema_alpha * mean_f
    else:
        new_center = prev.hand_center
    return bonus, new_center


class StatefulBeamFretboardTracker:
    """Stateful beam decoder usable both offline (full track) and incrementally in live streaming."""

    def __init__(self, config: BeamTrackerConfig = BeamTrackerConfig()) -> None:
        self._cfg = config
        self._beam: list[_BeamHyp] = []
        self.reset()

    def reset(self) -> None:
        """Reset live beam state after extended silence or new track."""
        silent = (SILENT_CLASS,) * NUM_STRINGS
        self._beam = [_BeamHyp(0.0, silent, 3.0, -1)]

    def decode_sequence(
        self,
        frame_logits: np.ndarray,
        onset_logits: np.ndarray,
        offset_logits: np.ndarray,
        pitch_logits: np.ndarray | None = None,
        reset_state: bool = True,
    ) -> np.ndarray:
        """Decode `[T, 6, 21]` logits via beam Viterbi returning `[T, 6]` fret indices."""
        if len(frame_logits) == 0:
            return np.empty((0, NUM_STRINGS), dtype=np.int64)
        if reset_state:
            self.reset()

        scores, onset_probs = _prepare_frame_scores(
            frame_logits, onset_logits, offset_logits, pitch_logits, self._cfg
        )
        num_frames = len(scores)
        backpointers: list[list[tuple[int, tuple[int, ...]]]] = []

        for t in range(num_frames):
            voicings = _enumerate_frame_voicings(scores[t], self._cfg.top_k_per_string)
            erg_costs = [_voicing_ergonomic_cost(v[1], self._cfg) for v in voicings]
            candidates: dict[tuple[int, ...], tuple[float, float, int]] = {}

            for prev_idx, hyp in enumerate(self._beam):
                for (ac_score, frets), e_cost in zip(voicings, erg_costs):
                    tr_bonus, new_center = _transition_score(hyp, frets, onset_probs[t], self._cfg)
                    tot = hyp.score + ac_score - e_cost + tr_bonus
                    existing = candidates.get(frets)
                    if existing is None or tot > existing[0]:
                        candidates[frets] = (tot, new_center, prev_idx)

            ranked = sorted(candidates.items(), key=lambda kv: kv[1][0], reverse=True)[: self._cfg.beam_width]
            max_sc = ranked[0][1][0]
            step_bp: list[tuple[int, tuple[int, ...]]] = []
            next_beam: list[_BeamHyp] = []
            for frets, (tot, center, prev_idx) in ranked:
                step_bp.append((prev_idx, frets))
                next_beam.append(_BeamHyp(tot - max_sc, frets, center, len(step_bp) - 1))
            backpointers.append(step_bp)
            self._beam = next_beam

        out = np.empty((num_frames, NUM_STRINGS), dtype=np.int64)
        cur = 0  # Highest-scoring final hypothesis
        for t in range(num_frames - 1, -1, -1):
            prev_idx, frets = backpointers[t][cur]
            out[t] = frets
            cur = prev_idx
        return out
