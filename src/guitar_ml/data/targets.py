"""Pure conversions between NoteEvents, frame-level tab rolls, and tab tokens."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from guitar_ml.config import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    FRAME_SEP_TOKEN_ID,
    MAX_FRET,
    NOTE_TOKEN_OFFSET,
    NUM_STRINGS,
    SILENT_CLASS,
    STANDARD_TUNING_MIDI,
)
from guitar_ml.data.guitarset import NoteEvent


def notes_to_tab_frames(
    notes: Sequence[NoteEvent],
    num_frames: int,
    frame_rate_hz: float,
) -> np.ndarray:
    """Rasterize NoteEvents onto a per-frame (T, 6) fret-class grid.

    Each cell holds a fret integer in ``[0, MAX_FRET]`` or ``SILENT_CLASS``.

    Args:
        notes: Sequence of guitar note events.
        num_frames: Number of time frames matching the audio feature sequence.
        frame_rate_hz: Frame rate of the audio features in Hz.

    Returns:
        int64 numpy array of shape ``(num_frames, NUM_STRINGS)``.
    """
    grid = np.full((num_frames, NUM_STRINGS), SILENT_CLASS, dtype=np.int64)
    if num_frames <= 0:
        return grid

    for note in notes:
        start_idx = max(0, int(round(note.onset_sec * frame_rate_hz)))
        end_idx = min(num_frames, max(start_idx + 1, int(round(note.offset_sec * frame_rate_hz))))
        if start_idx >= num_frames:
            continue
        grid[start_idx:end_idx, note.string_index] = note.fret

    return grid


def notes_to_onset_frames(
    notes: Sequence[NoteEvent],
    num_frames: int,
    frame_rate_hz: float,
    soft_neighbor_weight: float = 0.5,
) -> np.ndarray:
    """Rasterize pick/pluck note onsets onto a (T, 6) float32 target matrix in [0, 1].

    Marks ``1.0`` at the exact onset frame and ``soft_neighbor_weight`` at the
    immediately following frame to tolerate sub-frame (~10-20 ms) annotation jitter.
    """
    onsets = np.zeros((num_frames, NUM_STRINGS), dtype=np.float32)
    if num_frames <= 0:
        return onsets

    for note in notes:
        idx = int(round(note.onset_sec * frame_rate_hz))
        if not 0 <= idx < num_frames:
            continue
        onsets[idx, note.string_index] = 1.0
        if idx + 1 < num_frames and soft_neighbor_weight > 0.0:
            onsets[idx + 1, note.string_index] = max(
                float(onsets[idx + 1, note.string_index]), soft_neighbor_weight
            )

    return onsets


def notes_to_offset_frames(
    notes: Sequence[NoteEvent],
    num_frames: int,
    frame_rate_hz: float,
    soft_neighbor_weight: float = 0.5,
) -> np.ndarray:
    """Rasterize note release/offset frames onto a (T, 6) float32 target matrix in [0, 1].

    Marks ``1.0`` at the exact first released frame matching ``notes_to_tab_frames`` and
    ``soft_neighbor_weight`` at the immediately following frame for sub-frame tolerance.
    """
    offsets = np.zeros((num_frames, NUM_STRINGS), dtype=np.float32)
    if num_frames <= 0:
        return offsets

    for note in notes:
        start_idx = max(0, int(round(note.onset_sec * frame_rate_hz)))
        offset_idx = max(start_idx + 1, int(round(note.offset_sec * frame_rate_hz)))
        if not 0 <= offset_idx < num_frames:
            continue
        offsets[offset_idx, note.string_index] = 1.0
        if offset_idx + 1 < num_frames and soft_neighbor_weight > 0.0:
            offsets[offset_idx + 1, note.string_index] = max(
                float(offsets[offset_idx + 1, note.string_index]), soft_neighbor_weight
            )

    return offsets


def targets_to_offset_frames(
    targets: np.ndarray,
    soft_neighbor_weight: float = 0.5,
) -> np.ndarray:
    """Compute (T, 6) soft note-offset targets directly from cached (T, 6) fret targets.

    Detects every frame where a previously active string transitions to silence or a
    different fret without requiring audio or annotation re-caching.
    """
    if targets.ndim != 2 or targets.shape[1] != NUM_STRINGS:
        raise ValueError(
            f"Expected targets of shape (T, {NUM_STRINGS}), got {targets.shape}."
        )

    num_frames = len(targets)
    offsets = np.zeros((num_frames, NUM_STRINGS), dtype=np.float32)
    if num_frames < 2:
        return offsets

    prev_active = targets[:-1] != SILENT_CLASS
    changed = targets[1:] != targets[:-1]
    offsets[1:][prev_active & changed] = 1.0

    if soft_neighbor_weight > 0.0 and num_frames >= 3:
        neighbor = offsets[1:-1] * np.float32(soft_neighbor_weight)
        offsets[2:] = np.maximum(offsets[2:], neighbor)

    return offsets


def tab_frame_to_midi_set(frame_frets: np.ndarray) -> frozenset[int]:
    """Convert a single 6-string fret frame into its set of active MIDI pitches."""
    pitches = {
        STANDARD_TUNING_MIDI[string_idx] + int(fret)
        for string_idx, fret in enumerate(frame_frets)
        if int(fret) != SILENT_CLASS
    }
    return frozenset(pitches)


def note_to_token_id(string_index: int, fret: int) -> int:
    """Encode a (string_index, fret) pair into a Stage 3 vocabulary token ID."""
    if not (0 <= string_index < NUM_STRINGS and 0 <= fret <= MAX_FRET):
        raise ValueError(f"Out-of-range note coordinate: string={string_index}, fret={fret}")
    return NOTE_TOKEN_OFFSET + string_index * (MAX_FRET + 1) + fret


def token_id_to_note(token_id: int) -> tuple[int, int]:
    """Decode a Stage 3 note token ID back into (string_index, fret)."""
    offset = token_id - NOTE_TOKEN_OFFSET
    if offset < 0 or offset >= NUM_STRINGS * (MAX_FRET + 1):
        raise ValueError(f"Token ID {token_id} is not a note token.")
    frets_per_string = MAX_FRET + 1
    return offset // frets_per_string, offset % frets_per_string


def tab_frames_to_tokens(tab_frames: np.ndarray) -> tuple[int, ...]:
    """Serialize a (T, 6) fret-class grid into a Stage 3 autoregressive token sequence."""
    tokens: list[int] = [BOS_TOKEN_ID]
    for frame in tab_frames:
        for string_idx, fret in enumerate(frame):
            fret_int = int(fret)
            if fret_int != SILENT_CLASS:
                tokens.append(note_to_token_id(string_idx, fret_int))
        tokens.append(FRAME_SEP_TOKEN_ID)
    tokens.append(EOS_TOKEN_ID)
    return tuple(tokens)


def tokens_to_tab_frames(tokens: Sequence[int], num_frames: int) -> np.ndarray:
    """Decode a Stage 3 token sequence back into a (num_frames, 6) fret-class grid."""
    grid = np.full((num_frames, NUM_STRINGS), SILENT_CLASS, dtype=np.int64)
    frame_idx = 0

    for token_id in tokens:
        if token_id == EOS_TOKEN_ID or frame_idx >= num_frames:
            break
        if token_id == FRAME_SEP_TOKEN_ID:
            frame_idx += 1
            continue
        if token_id < NOTE_TOKEN_OFFSET:
            continue
        string_idx, fret = token_id_to_note(int(token_id))
        grid[frame_idx, string_idx] = fret

    return grid
