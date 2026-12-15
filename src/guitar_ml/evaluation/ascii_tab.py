"""Pure conversion from frame-level fret predictions to readable ASCII guitar tab."""

from __future__ import annotations

import numpy as np

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS, STRING_NAMES_LOW_TO_HIGH


def suppress_short_blips(frame_frets: np.ndarray, min_hold_frames: int) -> np.ndarray:
    """Remove isolated fret predictions shorter than ``min_hold_frames``."""
    if min_hold_frames <= 1 or frame_frets.size == 0:
        return frame_frets.copy()

    cleaned = frame_frets.copy()
    num_frames = cleaned.shape[0]
    for string_idx in range(NUM_STRINGS):
        _clean_single_string(cleaned[:, string_idx], num_frames, min_hold_frames)
    return cleaned


def _clean_single_string(column: np.ndarray, num_frames: int, min_hold: int) -> None:
    idx = 0
    while idx < num_frames:
        value = column[idx]
        end = idx + 1
        while end < num_frames and column[end] == value:
            end += 1
        if value != SILENT_CLASS and (end - idx) < min_hold:
            column[idx:end] = SILENT_CLASS
        idx = end


def extract_onset_columns(
    frame_frets: np.ndarray,
    min_hold_frames: int = 2,
) -> tuple[tuple[int, ...], ...]:
    """Extract chronological chord/note onset columns from a (T, 6) frame grid.

    Returns a tuple of 6-element fret tuples where at least one string starts a new note.
    """
    cleaned = suppress_short_blips(frame_frets, min_hold_frames)
    columns: list[tuple[int, ...]] = []
    prev = np.full(NUM_STRINGS, SILENT_CLASS, dtype=np.int64)

    for frame in cleaned:
        is_new_note = (frame != SILENT_CLASS) & (frame != prev)
        if np.any(is_new_note):
            column = tuple(
                int(frame[s]) if is_new_note[s] else SILENT_CLASS
                for s in range(NUM_STRINGS)
            )
            columns.append(column)
        prev = frame

    return tuple(columns)


def render_ascii_tab(
    frame_frets: np.ndarray,
    columns_per_line: int = 20,
    min_hold_frames: int = 2,
) -> str:
    """Render a (T, 6) fret-class grid into standard 6-line ASCII guitar tablature."""
    columns = extract_onset_columns(frame_frets, min_hold_frames=min_hold_frames)
    if not columns:
        return _render_empty_staff()

    blocks: list[str] = []
    for start in range(0, len(columns), columns_per_line):
        chunk = columns[start : start + columns_per_line]
        blocks.append(_render_staff_block(chunk))
    return "\n\n".join(blocks)


def _render_empty_staff() -> str:
    lines = [
        f"{STRING_NAMES_LOW_TO_HIGH[s]}|--------|"
        for s in reversed(range(NUM_STRINGS))
    ]
    return "\n".join(lines)


def _render_staff_block(columns: tuple[tuple[int, ...], ...]) -> str:
    # Standard guitar tab places high e (string 5) on top and low E (string 0) on bottom.
    lines: list[str] = []
    for string_idx in reversed(range(NUM_STRINGS)):
        label = STRING_NAMES_LOW_TO_HIGH[string_idx]
        cells = [_format_fret_cell(col[string_idx]) for col in columns]
        lines.append(f"{label}|-{'-'.join(cells)}-|")
    return "\n".join(lines)


def _format_fret_cell(fret: int) -> str:
    if fret == SILENT_CLASS:
        return "--"
    return f"{fret}-" if fret < 10 else f"{fret}"
