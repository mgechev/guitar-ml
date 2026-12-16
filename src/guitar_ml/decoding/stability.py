"""High-certainty position locking to prevent fretboard flashing and string jumping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from guitar_ml.config import MAX_FRET, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI


@dataclass(frozen=True)
class StabilityConfig:
    """Hysteresis and certainty thresholds controlling steady fretboard display."""

    enter_confidence: float = 0.68
    onset_enter_confidence: float = 0.52
    exit_confidence: float = 0.34
    switch_confidence: float = 0.85
    onset_threshold: float = 0.35
    min_stable_frames: int = 6  # 120 ms minimum hold to kill transient flashes
    relative_certainty_ratio: float = 0.68
    dedupe_same_pitch: bool = True


CERTAINTY_PRESETS: dict[str, StabilityConfig] = {
    "high": StabilityConfig(
        enter_confidence=0.68,
        onset_enter_confidence=0.52,
        exit_confidence=0.34,
        switch_confidence=0.85,
        min_stable_frames=6,
        relative_certainty_ratio=0.68,
        dedupe_same_pitch=True,
    ),
    "strict": StabilityConfig(
        enter_confidence=0.78,
        onset_enter_confidence=0.65,
        exit_confidence=0.40,
        switch_confidence=0.90,
        min_stable_frames=7,
        relative_certainty_ratio=0.80,
        dedupe_same_pitch=True,
    ),
    "balanced": StabilityConfig(
        enter_confidence=0.52,
        onset_enter_confidence=0.40,
        exit_confidence=0.25,
        switch_confidence=0.70,
        min_stable_frames=3,
        relative_certainty_ratio=0.0,
        dedupe_same_pitch=True,
    ),
    "raw": StabilityConfig(
        enter_confidence=0.0,
        onset_enter_confidence=0.0,
        exit_confidence=0.0,
        switch_confidence=0.0,
        min_stable_frames=1,
        relative_certainty_ratio=0.0,
        dedupe_same_pitch=False,
    ),
}


@dataclass(frozen=True)
class StabilizedSequence:
    """Display-locked fret sequence with calibrated per-string confidence scores."""

    frets: np.ndarray  # [T, 6] int64
    confidences: np.ndarray  # [T, 6] float32 (0.0 for silent)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / (np.sum(exp, axis=-1, keepdims=True) + 1e-12)


def _suppress_short_runs(
    frets: np.ndarray,
    min_frames: int,
) -> np.ndarray:
    """Remove brief transient fret flashes shorter than ``min_frames``."""
    if min_frames <= 1 or len(frets) == 0:
        return frets
    out = frets.copy()
    num_frames = len(out)
    for s in range(NUM_STRINGS):
        t = 0
        while t < num_frames:
            val = int(out[t, s])
            end = t + 1
            while end < num_frames and int(out[end, s]) == val:
                end += 1
            if val != SILENT_CLASS and (end - t) < min_frames:
                left = int(out[t - 1, s]) if t > 0 else SILENT_CLASS
                right = int(out[end, s]) if end < num_frames else SILENT_CLASS
                out[t:end, s] = left if left == right else SILENT_CLASS
            t = end
    return out


def _deduplicate_same_pitch_frame(
    frame_frets: np.ndarray,
    frame_probs: np.ndarray,
    prev_frets: np.ndarray,
) -> np.ndarray:
    """Keep only the single highest-certainty string/fret for each sounding MIDI pitch."""
    pitch_best: dict[int, tuple[float, int]] = {}
    out = frame_frets.copy()

    for s in range(NUM_STRINGS):
        fret = int(out[s])
        if fret == SILENT_CLASS or fret > MAX_FRET:
            continue
        midi = STANDARD_TUNING_MIDI[s] + fret
        # Slight bonus for already-locked position prevents string hopping mid-note.
        score = float(frame_probs[s, fret]) + (0.12 if int(prev_frets[s]) == fret else 0.0)
        existing = pitch_best.get(midi)
        if existing is None:
            pitch_best[midi] = (score, s)
        elif score > existing[0]:
            out[existing[1]] = SILENT_CLASS
            pitch_best[midi] = (score, s)
        else:
            out[s] = SILENT_CLASS
    return out


def _apply_relative_certainty_gate(
    frame_frets: np.ndarray,
    frame_probs: np.ndarray,
    frame_onsets: np.ndarray,
    prev_frets: np.ndarray,
    cfg: StabilityConfig,
) -> np.ndarray:
    """Suppress newly appearing low-certainty ghost notes relative to the strongest active note."""
    active_confs = [
        float(frame_probs[s, int(frame_frets[s])])
        for s in range(NUM_STRINGS)
        if int(frame_frets[s]) != SILENT_CLASS
    ]
    if len(active_confs) < 2:
        return frame_frets

    floor = max(active_confs) * cfg.relative_certainty_ratio
    out = frame_frets.copy()
    for s in range(NUM_STRINGS):
        fret = int(out[s])
        if fret == SILENT_CLASS or int(prev_frets[s]) == fret:
            continue
        if float(frame_probs[s, fret]) < floor and float(frame_onsets[s]) < cfg.onset_threshold:
            out[s] = SILENT_CLASS
    return out


def stabilize_for_display(
    frame_logits: np.ndarray,
    decoded_frets: np.ndarray,
    onset_probs: np.ndarray | None = None,
    config: StabilityConfig | None = None,
    initial_locked_frets: np.ndarray | None = None,
) -> StabilizedSequence:
    """Lock fretboard positions to the single most certain candidate without flashing."""
    cfg = config or CERTAINTY_PRESETS["high"]
    num_frames = len(decoded_frets)
    if num_frames == 0:
        return StabilizedSequence(
            frets=np.empty((0, NUM_STRINGS), dtype=np.int64),
            confidences=np.empty((0, NUM_STRINGS), dtype=np.float32),
        )

    probs = _softmax(frame_logits)
    onsets = (
        onset_probs
        if onset_probs is not None
        else np.zeros((num_frames, NUM_STRINGS), dtype=np.float32)
    )

    locked = (
        initial_locked_frets.astype(np.int64, copy=True)
        if initial_locked_frets is not None
        else np.full((NUM_STRINGS,), SILENT_CLASS, dtype=np.int64)
    )
    stable = np.full((num_frames, NUM_STRINGS), SILENT_CLASS, dtype=np.int64)

    for t in range(num_frames):
        next_locked = locked.copy()
        for s in range(NUM_STRINGS):
            cand = int(decoded_frets[t, s])
            cur = int(locked[s])
            has_onset = float(onsets[t, s]) >= cfg.onset_threshold
            enter_thr = cfg.onset_enter_confidence if has_onset else cfg.enter_confidence

            if cur == SILENT_CLASS:
                if cand != SILENT_CLASS and float(probs[t, s, cand]) >= enter_thr:
                    next_locked[s] = cand
            elif cand == cur:
                if float(probs[t, s, cur]) < cfg.exit_confidence:
                    next_locked[s] = SILENT_CLASS
            elif cand == SILENT_CLASS:
                # Keep holding locked note until its own probability genuinely drops below exit.
                if float(probs[t, s, cur]) < cfg.exit_confidence:
                    next_locked[s] = SILENT_CLASS
            else:
                # Candidate wants to jump to a DIFFERENT fret on the same string.
                cand_p = float(probs[t, s, cand])
                cur_p = float(probs[t, s, cur])
                if has_onset and cand_p >= cfg.onset_enter_confidence:
                    next_locked[s] = cand
                elif cand_p >= cfg.switch_confidence and cur_p < cfg.exit_confidence:
                    next_locked[s] = cand
                elif cur_p < cfg.exit_confidence:
                    next_locked[s] = SILENT_CLASS

        if cfg.dedupe_same_pitch:
            next_locked = _deduplicate_same_pitch_frame(next_locked, probs[t], locked)
        if cfg.relative_certainty_ratio > 0.0:
            next_locked = _apply_relative_certainty_gate(
                next_locked, probs[t], onsets[t], locked, cfg
            )
        stable[t] = next_locked
        locked = next_locked

    stable = _suppress_short_runs(stable, cfg.min_stable_frames)
    confs = np.zeros((num_frames, NUM_STRINGS), dtype=np.float32)
    for t in range(num_frames):
        for s in range(NUM_STRINGS):
            fret = int(stable[t, s])
            if fret != SILENT_CLASS:
                confs[t, s] = float(probs[t, s, fret])
    return StabilizedSequence(frets=stable, confidences=confs)
