"""Behavioral tests for JAMS parsing, tab-roll rasterization, and token encoding."""

from __future__ import annotations

import numpy as np
import pytest

from guitar_ml.config import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    FRAME_SEP_TOKEN_ID,
    SILENT_CLASS,
)
from guitar_ml.data import (
    NoteEvent,
    note_to_token_id,
    notes_to_tab_frames,
    parse_jams_annotations,
    tab_frames_to_tokens,
    token_id_to_note,
)
from guitar_ml.errors import InvalidAnnotationError


def test_should_rasterize_polyphonic_chord_onto_correct_strings_and_frames() -> None:
    # Arrange: E minor chord (open E2, A2@fret2, D3@fret2) from 0.2s to 0.4s at 25 Hz
    notes = (
        NoteEvent(string_index=0, fret=0, midi_pitch=40, onset_sec=0.2, offset_sec=0.4),
        NoteEvent(string_index=1, fret=2, midi_pitch=47, onset_sec=0.2, offset_sec=0.4),
        NoteEvent(string_index=2, fret=2, midi_pitch=52, onset_sec=0.2, offset_sec=0.4),
    )

    # Act
    grid = notes_to_tab_frames(notes, num_frames=15, frame_rate_hz=25.0)

    # Assert: frames 5..9 are active, frame 0 and frame 12 are silent
    assert grid.shape == (15, 6)
    assert tuple(grid[5]) == (0, 2, 2, SILENT_CLASS, SILENT_CLASS, SILENT_CLASS)
    assert np.all(grid[0] == SILENT_CLASS)
    assert np.all(grid[12] == SILENT_CLASS)


def test_should_roundtrip_note_token_encoding_for_all_valid_coordinates() -> None:
    # Arrange & Act & Assert
    for string_idx in range(6):
        for fret in (0, 5, 12, 19):
            token_id = note_to_token_id(string_idx, fret)
            assert token_id_to_note(token_id) == (string_idx, fret)


def test_should_serialize_tab_frames_into_stage3_token_sequence() -> None:
    # Arrange
    grid = np.full((2, 6), SILENT_CLASS, dtype=np.int64)
    grid[0, 0] = 3  # G2 on low E string
    grid[0, 5] = 3  # G4 on high e string

    # Act
    tokens = tab_frames_to_tokens(grid)

    # Assert
    assert tokens == (
        BOS_TOKEN_ID,
        note_to_token_id(0, 3),
        note_to_token_id(5, 3),
        FRAME_SEP_TOKEN_ID,
        FRAME_SEP_TOKEN_ID,
        EOS_TOKEN_ID,
    )


def test_should_raise_invalid_annotation_error_when_jams_missing_strings() -> None:
    # Arrange
    bad_payload = {"annotations": [{"namespace": "note_midi", "data": []}]}

    # Act & Assert
    with pytest.raises(InvalidAnnotationError):
        parse_jams_annotations(bad_payload)
