"""Behavioral tests for Basic Pitch posteriorgram slicing and resampling."""

from __future__ import annotations

import numpy as np
import pytest

from guitar_ml.data.basic_pitch import (
    BASIC_PITCH_FEATURE_DIM,
    BASIC_PITCH_MIDI_OFFSET,
    GUITAR_MIN_MIDI,
    resample_posteriorgram_to_fps,
    slice_guitar_posteriorgrams,
)


def test_should_slice_guitar_notes_and_onsets_to_98_dims() -> None:
    # Arrange: mark E2 (MIDI 40) in notes and A2 (MIDI 45) in onsets
    notes_88 = np.zeros((4, 88), dtype=np.float32)
    onsets_88 = np.zeros((4, 88), dtype=np.float32)
    notes_88[:, GUITAR_MIN_MIDI - BASIC_PITCH_MIDI_OFFSET] = 0.9
    onsets_88[:, (GUITAR_MIN_MIDI + 5) - BASIC_PITCH_MIDI_OFFSET] = 0.8

    # Act
    sliced = slice_guitar_posteriorgrams(notes_88, onsets_88)

    # Assert
    assert sliced.shape == (4, BASIC_PITCH_FEATURE_DIM)
    assert sliced[0, 0] == pytest.approx(0.9)
    assert sliced[0, 49 + 5] == pytest.approx(0.8)


def test_should_resample_posteriorgram_smoothly_to_25hz() -> None:
    # Arrange: linear ramp from 0.0 to 1.0 over 100 frames representing 1.0s
    ramp = np.linspace(0.0, 1.0, 100, dtype=np.float32)[:, None]

    # Act
    resampled = resample_posteriorgram_to_fps(ramp, duration_sec=1.0, target_fps=25.0)

    # Assert
    assert resampled.shape == (25, 1)
    assert resampled[0, 0] == pytest.approx(0.0, abs=1e-5)
    assert resampled[-1, 0] == pytest.approx(1.0, abs=1e-5)
