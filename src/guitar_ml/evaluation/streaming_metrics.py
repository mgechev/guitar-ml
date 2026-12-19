"""Official mir_eval scoring, onset latency, and mid-note flicker metrics for SOTA verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import mir_eval
import numpy as np

from guitar_ml.config import MAX_FRET, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.evaluation.note_events import TabNoteEvent


@dataclass(frozen=True)
class MirEvalSummary:
    """Official mir_eval multipitch + note-level transcription scores."""

    multipitch_f1: float
    multipitch_precision: float
    multipitch_recall: float
    note_onset_f1: float
    note_onset_precision: float
    note_onset_recall: float
    note_onset_offset_f1: float


@dataclass(frozen=True)
class StabilityDiagnostics:
    """Online UX stability metrics: onset lag and mid-note string-flip / flicker rates."""

    median_onset_delay_ms: float
    p90_onset_delay_ms: float
    median_abs_onset_err_ms: float
    string_flips_per_note_sec: float
    flickers_per_note_sec: float
    active_note_seconds: float


def _midi_to_hz(midi: int | float) -> float:
    return float(440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0)))


def frames_to_mir_eval_freqs(frets: np.ndarray, fps: float = 50.0) -> tuple[np.ndarray, list[np.ndarray]]:
    """Convert `[T, 6]` fret indices into `(times, list_of_hz_arrays)` for `mir_eval.multipitch`."""
    num_frames = len(frets)
    times = np.arange(num_frames, dtype=np.float64) / float(fps)
    freqs: list[np.ndarray] = []
    for t in range(num_frames):
        pitches: set[int] = set()
        for s in range(NUM_STRINGS):
            f = int(frets[t, s])
            if 0 <= f <= MAX_FRET and f != SILENT_CLASS:
                pitches.add(STANDARD_TUNING_MIDI[s] + f)
        freqs.append(np.array([_midi_to_hz(p) for p in sorted(pitches)], dtype=np.float64))
    return times, freqs


def pitch_roll_to_mir_eval_freqs(
    roll: np.ndarray,
    min_midi: int = 40,
    fps: float = 50.0,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Convert `[T, P]` boolean pitch roll into `(times, list_of_hz_arrays)` for `mir_eval.multipitch`."""
    num_frames = len(roll)
    times = np.arange(num_frames, dtype=np.float64) / float(fps)
    freqs: list[np.ndarray] = []
    for t in range(num_frames):
        active = np.flatnonzero(roll[t])
        freqs.append(np.array([_midi_to_hz(min_midi + int(p)) for p in active], dtype=np.float64))
    return times, freqs


def _events_to_mir_eval(
    events: Sequence[TabNoteEvent],
) -> tuple[np.ndarray, np.ndarray]:
    if not events:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    intervals = np.array(
        [[ev.onset_sec, max(ev.onset_sec + 0.02, ev.offset_sec)] for ev in events],
        dtype=np.float64,
    )
    pitches = np.array([_midi_to_hz(ev.midi_pitch) for ev in events], dtype=np.float64)
    return intervals, pitches


def compute_official_mir_eval(
    pred_times: np.ndarray,
    pred_freqs: list[np.ndarray],
    ref_times: np.ndarray,
    ref_freqs: list[np.ndarray],
    pred_events: Sequence[TabNoteEvent],
    ref_events: Sequence[TabNoteEvent],
    onset_tolerance: float = 0.05,
) -> MirEvalSummary:
    """Evaluate predictions using official `mir_eval.multipitch` and `mir_eval.transcription`."""
    mp = mir_eval.multipitch.evaluate(ref_times, ref_freqs, pred_times, pred_freqs)
    mp_p = float(mp["Precision"])
    mp_r = float(mp["Recall"])
    mp_f1 = (2.0 * mp_p * mp_r / (mp_p + mp_r)) if (mp_p + mp_r) > 0.0 else 0.0

    ref_int, ref_p = _events_to_mir_eval(ref_events)
    est_int, est_p = _events_to_mir_eval(pred_events)

    if len(ref_p) == 0 or len(est_p) == 0:
        return MirEvalSummary(mp_f1, mp_p, mp_r, 0.0, 0.0, 0.0, 0.0)

    n_p, n_r, n_f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_int,
        ref_p,
        est_int,
        est_p,
        onset_tolerance=onset_tolerance,
        pitch_tolerance=50.0,
        offset_ratio=None,
    )
    _, _, noff_f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_int,
        ref_p,
        est_int,
        est_p,
        onset_tolerance=onset_tolerance,
        pitch_tolerance=50.0,
        offset_ratio=0.2,
    )
    return MirEvalSummary(
        multipitch_f1=mp_f1,
        multipitch_precision=mp_p,
        multipitch_recall=mp_r,
        note_onset_f1=float(n_f1),
        note_onset_precision=float(n_p),
        note_onset_recall=float(n_r),
        note_onset_offset_f1=float(noff_f1),
    )


def compute_stability_diagnostics(
    pred_frets: np.ndarray,
    gt_frets: np.ndarray,
    pred_events: Sequence[TabNoteEvent],
    gt_events: Sequence[TabNoteEvent],
    fps: float = 50.0,
    onset_match_window_sec: float = 0.15,
) -> StabilityDiagnostics:
    """Measure onset detection delay (ms) and mid-note string-flip / flicker rates."""
    # 1. Signed onset delay on pitch-matched note pairs (within +/- 150 ms)
    used_pred: set[int] = set()
    delays_ms: list[float] = []
    for gt in gt_events:
        best_idx = -1
        best_abs = onset_match_window_sec + 1e-9
        for i, pr in enumerate(pred_events):
            if i in used_pred or pr.midi_pitch != gt.midi_pitch:
                continue
            err = abs(pr.onset_sec - gt.onset_sec)
            if err < best_abs:
                best_abs = err
                best_idx = i
        if best_idx >= 0:
            used_pred.add(best_idx)
            delays_ms.append((pred_events[best_idx].onset_sec - gt.onset_sec) * 1000.0)

    med_delay = float(np.median(delays_ms)) if delays_ms else 0.0
    p90_delay = float(np.percentile(delays_ms, 90)) if delays_ms else 0.0
    med_abs = float(np.median(np.abs(delays_ms))) if delays_ms else 0.0

    # 2. Mid-note string-flip and dropout-flicker rate across sustained ground-truth notes
    num_frames = min(len(pred_frets), len(gt_frets))
    string_flips = 0
    flickers = 0
    active_frames = int(np.sum(gt_frets[:num_frames] != SILENT_CLASS))

    prev_pitch_to_str: dict[int, int] = {}
    for t in range(num_frames):
        cur_pitch_to_str: dict[int, int] = {}
        for s in range(NUM_STRINGS):
            pf = int(pred_frets[t, s])
            if 0 <= pf <= MAX_FRET and pf != SILENT_CLASS:
                cur_pitch_to_str[STANDARD_TUNING_MIDI[s] + pf] = s

        if t > 0:
            # Same pitch jumps string on consecutive frames while GT holds a note
            for midi, s_cur in cur_pitch_to_str.items():
                s_prev = prev_pitch_to_str.get(midi)
                if s_prev is not None and s_prev != s_cur:
                    string_flips += 1
            # Single-string dropout/re-entry flicker inside a held GT note (no GT onset)
            for s in range(NUM_STRINGS):
                gt_cur = int(gt_frets[t, s])
                gt_prev = int(gt_frets[t - 1, s])
                if gt_cur != SILENT_CLASS and gt_cur == gt_prev:
                    if int(pred_frets[t, s]) != int(pred_frets[t - 1, s]):
                        flickers += 1
        prev_pitch_to_str = cur_pitch_to_str

    active_sec = max(1e-6, active_frames / float(fps))
    return StabilityDiagnostics(
        median_onset_delay_ms=med_delay,
        p90_onset_delay_ms=p90_delay,
        median_abs_onset_err_ms=med_abs,
        string_flips_per_note_sec=string_flips / active_sec,
        flickers_per_note_sec=flickers / active_sec,
        active_note_seconds=active_frames / float(fps),
    )
