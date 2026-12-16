"""Note-level tab event extraction, onset-tolerant metrics, and clean ASCII rendering."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from guitar_ml.config import (
    MAX_FRET,
    NUM_STRINGS,
    SILENT_CLASS,
    STANDARD_TUNING_MIDI,
    STRING_NAMES_LOW_TO_HIGH,
)

DEFAULT_FPS: float = 50.0
DEFAULT_MIN_DURATION_FRAMES: int = 2
DEFAULT_ONSET_RETRIGGER_THRESHOLD: float = 0.45
DEFAULT_ONSET_TOLERANCE_SEC: float = 0.05
DEFAULT_TAB_COLS: int = 36
_TOLERANCE_EPSILON: float = 1e-9
_EMPTY_CELL: str = "--"


@dataclass(frozen=True)
class TabNoteEvent:
    """Discrete guitar note event localized to a string, fret, and time span."""

    string_index: int
    fret: int
    midi_pitch: int
    onset_frame: int
    offset_frame: int
    onset_sec: float
    offset_sec: float


@dataclass(frozen=True)
class NoteEventMetrics:
    """Onset-tolerant note-level pitch, exact-tab, and disambiguation metrics."""

    note_pitch_f1: float
    note_tab_f1: float
    note_precision: float
    note_recall: float
    note_tdr: float
    matched_notes: int
    pred_notes: int
    gt_notes: int


def _validate_extract_inputs(
    frets: np.ndarray,
    onset_probs: np.ndarray | None,
    fps: float,
    min_duration_frames: int,
) -> None:
    if frets.ndim != 2 or frets.shape[1] != NUM_STRINGS:
        raise ValueError(f"Expected frets of shape (T, {NUM_STRINGS}), got {frets.shape}.")
    if onset_probs is not None and onset_probs.shape != frets.shape:
        raise ValueError(f"Expected onset_probs of shape {frets.shape}, got {onset_probs.shape}.")
    if fps <= 0.0:
        raise ValueError(f"Expected positive fps, got {fps}.")
    if min_duration_frames < 1:
        raise ValueError(f"Expected min_duration_frames >= 1, got {min_duration_frames}.")


def _is_valid_fret(fret: int) -> bool:
    return 0 <= fret <= MAX_FRET and fret != SILENT_CLASS


def _is_retrigger_peak(probs: np.ndarray, frame: int, threshold: float) -> bool:
    curr = float(probs[frame])
    if curr < threshold:
        return False
    prev = float(probs[frame - 1]) if frame > 0 else -1.0
    nxt = float(probs[frame + 1]) if frame + 1 < len(probs) else -1.0
    return curr >= prev and curr >= nxt


def _build_event(s: int, fret: int, onset: int, offset: int, fps: float) -> TabNoteEvent:
    return TabNoteEvent(
        string_index=s,
        fret=fret,
        midi_pitch=STANDARD_TUNING_MIDI[s] + fret,
        onset_frame=onset,
        offset_frame=offset,
        onset_sec=onset / fps,
        offset_sec=offset / fps,
    )


def _extract_string_events(
    string_index: int,
    string_frets: np.ndarray,
    string_onsets: np.ndarray | None,
    fps: float,
    min_duration_frames: int,
    threshold: float,
) -> list[TabNoteEvent]:
    events: list[TabNoteEvent] = []
    active_fret: int | None = None
    onset_frame = 0
    has_dipped = False

    def flush(end_frame: int) -> None:
        if active_fret is not None and (end_frame - onset_frame) >= min_duration_frames:
            events.append(_build_event(string_index, active_fret, onset_frame, end_frame, fps))

    for frame, raw_fret in enumerate(string_frets):
        fret = int(raw_fret)
        if not _is_valid_fret(fret):
            flush(frame)
            active_fret, has_dipped = None, False
            continue
        if active_fret is None or fret != active_fret:
            flush(frame)
            active_fret, onset_frame, has_dipped = fret, frame, False
            continue
        if string_onsets is None:
            continue
        if float(string_onsets[frame]) < threshold:
            has_dipped = True
            continue
        if (
            has_dipped
            and (frame - onset_frame) >= min_duration_frames
            and _is_retrigger_peak(string_onsets, frame, threshold)
        ):
            flush(frame)
            onset_frame, has_dipped = frame, False

    flush(len(string_frets))
    return events


def extract_tab_note_events(
    frets: np.ndarray,
    onset_probs: np.ndarray | None = None,
    fps: float = DEFAULT_FPS,
    min_duration_frames: int = DEFAULT_MIN_DURATION_FRAMES,
    onset_retrigger_threshold: float = DEFAULT_ONSET_RETRIGGER_THRESHOLD,
) -> tuple[TabNoteEvent, ...]:
    """Extract discrete guitar note events from a (T, 6) fret-frame grid.

    Splits repeated same-fret plucks when ``onset_probs[t, s]`` peaks at or above
    ``onset_retrigger_threshold`` after dipping below that threshold.
    """
    _validate_extract_inputs(frets, onset_probs, fps, min_duration_frames)
    if frets.shape[0] == 0:
        return ()

    events: list[TabNoteEvent] = []
    for s in range(NUM_STRINGS):
        s_onsets = onset_probs[:, s] if onset_probs is not None else None
        events.extend(
            _extract_string_events(
                s, frets[:, s], s_onsets, fps, min_duration_frames, onset_retrigger_threshold
            )
        )
    events.sort(key=lambda ev: (ev.onset_frame, ev.string_index, ev.fret))
    return tuple(events)


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0.0 else 0.0


def _f1_score(precision: float, recall: float) -> float:
    return _safe_divide(2.0 * precision * recall, precision + recall)


def _group_by_key(
    events: Sequence[TabNoteEvent],
    key_fn: Callable[[TabNoteEvent], Hashable],
) -> dict[Hashable, list[int]]:
    grouped: dict[Hashable, list[int]] = defaultdict(list)
    for idx, event in enumerate(events):
        grouped[key_fn(event)].append(idx)
    return grouped


def _greedy_bipartite_matches(
    pred_events: Sequence[TabNoteEvent],
    gt_events: Sequence[TabNoteEvent],
    tolerance_sec: float,
    key_fn: Callable[[TabNoteEvent], Hashable],
) -> int:
    pred_groups = _group_by_key(pred_events, key_fn)
    gt_groups = _group_by_key(gt_events, key_fn)
    limit = tolerance_sec + _TOLERANCE_EPSILON
    candidates: list[tuple[float, int, int]] = []

    for key, p_indices in pred_groups.items():
        g_indices = gt_groups.get(key)
        if not g_indices:
            continue
        for p_idx in p_indices:
            p_onset = pred_events[p_idx].onset_sec
            for g_idx in g_indices:
                delta = abs(p_onset - gt_events[g_idx].onset_sec)
                if delta <= limit:
                    candidates.append((delta, p_idx, g_idx))

    candidates.sort()
    used_pred: set[int] = set()
    used_gt: set[int] = set()
    for _, p_idx, g_idx in candidates:
        if p_idx not in used_pred and g_idx not in used_gt:
            used_pred.add(p_idx)
            used_gt.add(g_idx)
    return len(used_pred)


def compute_note_event_metrics(
    pred_events: Sequence[TabNoteEvent],
    gt_events: Sequence[TabNoteEvent],
    onset_tolerance_sec: float = DEFAULT_ONSET_TOLERANCE_SEC,
) -> NoteEventMetrics:
    """Compute greedy one-to-one pitch, exact-tab, and TDR metrics within onset tolerance."""
    if onset_tolerance_sec < 0.0:
        raise ValueError(f"Expected onset_tolerance_sec >= 0, got {onset_tolerance_sec}.")

    matched_tab = _greedy_bipartite_matches(
        pred_events, gt_events, onset_tolerance_sec, lambda ev: (ev.string_index, ev.fret)
    )
    matched_pitch = _greedy_bipartite_matches(
        pred_events, gt_events, onset_tolerance_sec, lambda ev: ev.midi_pitch
    )

    pred_count, gt_count = len(pred_events), len(gt_events)
    tab_p = _safe_divide(matched_tab, pred_count)
    tab_r = _safe_divide(matched_tab, gt_count)
    pitch_p = _safe_divide(matched_pitch, pred_count)
    pitch_r = _safe_divide(matched_pitch, gt_count)

    return NoteEventMetrics(
        note_pitch_f1=_f1_score(pitch_p, pitch_r),
        note_tab_f1=_f1_score(tab_p, tab_r),
        note_precision=tab_p,
        note_recall=tab_r,
        note_tdr=min(1.0, _safe_divide(matched_tab, matched_pitch)),
        matched_notes=matched_tab,
        pred_notes=pred_count,
        gt_notes=gt_count,
    )


def _place_event(
    grid: list[list[str]],
    event: TabNoteEvent,
    window_start_sec: float,
    span_sec: float,
    cols: int,
) -> None:
    if not (0 <= event.string_index < NUM_STRINGS and _is_valid_fret(event.fret)):
        return
    col = min(cols - 1, max(0, int(((event.onset_sec - window_start_sec) / span_sec) * cols)))
    row = grid[event.string_index]
    if row[col] != _EMPTY_CELL and col + 1 < cols and row[col + 1] == _EMPTY_CELL:
        col += 1
    row[col] = f"{event.fret}-" if event.fret < 10 else str(event.fret)


def render_event_ascii_tab(
    events: Sequence[TabNoteEvent],
    window_start_sec: float,
    window_end_sec: float,
    cols: int = DEFAULT_TAB_COLS,
) -> str:
    """Render discrete note events into 6-line ASCII tab placing frets at onsets only."""
    if window_end_sec <= window_start_sec:
        raise ValueError(f"Invalid window [{window_start_sec}, {window_end_sec}].")
    if cols < 1:
        raise ValueError(f"Expected cols >= 1, got {cols}.")

    span_sec = window_end_sec - window_start_sec
    grid = [[_EMPTY_CELL] * cols for _ in range(NUM_STRINGS)]
    for event in events:
        if window_start_sec <= event.onset_sec <= window_end_sec:
            _place_event(grid, event, window_start_sec, span_sec, cols)

    return "\n".join(
        f"{STRING_NAMES_LOW_TO_HIGH[s]}|{''.join(grid[s])}|"
        for s in reversed(range(NUM_STRINGS))
    )
