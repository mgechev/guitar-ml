"""Behavioral tests for the stateful fixed-lag beam fretboard tracker."""

from __future__ import annotations

import numpy as np

from guitar_ml.config import NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS
from guitar_ml.decoding.beam_tracker import BeamTrackerConfig, StatefulBeamFretboardTracker


def test_beam_tracker_prevents_mid_note_e0_to_b5_glitch() -> None:
    """A 1-frame acoustic glitch favoring B5 during a held open high e0 must stay on e0."""
    t_len = 8
    fl = np.full((t_len, NUM_STRINGS, NUM_FRET_CLASSES), -6.0, dtype=np.float32)
    fl[:, :5, SILENT_CLASS] = 4.0
    fl[:, 5, 0] = 4.0  # Held open high e0 (MIDI 64)

    # Inject a 1-frame glitch on frame 4 slightly favoring B5 instead of e0 (no onset!)
    fl[4, 5, 0] = 2.0
    fl[4, 5, SILENT_CLASS] = 2.6
    fl[4, 4, SILENT_CLASS] = 2.0
    fl[4, 4, 5] = 2.7

    on = np.full((t_len, NUM_STRINGS), -4.0, dtype=np.float32)
    on[0, 5] = 4.0
    off = np.full((t_len, NUM_STRINGS), -4.0, dtype=np.float32)

    tracker = StatefulBeamFretboardTracker(BeamTrackerConfig())
    frets = tracker.decode_sequence(fl, on, off)

    assert np.all(frets[:, 5] == 0)
    assert np.all(frets[:, 4] == SILENT_CLASS)


def test_beam_tracker_eliminates_simultaneous_duplicate_pitch() -> None:
    """Simultaneous high logits on e0 and B5 (both MIDI 64) must resolve to a single string."""
    fl = np.full((4, NUM_STRINGS, NUM_FRET_CLASSES), -6.0, dtype=np.float32)
    fl[:, :4, SILENT_CLASS] = 4.0
    fl[:, 5, 0] = 4.5
    fl[:, 5, SILENT_CLASS] = 2.0
    fl[:, 4, 5] = 4.0
    fl[:, 4, SILENT_CLASS] = 2.5

    on = np.full((4, NUM_STRINGS), -4.0, dtype=np.float32)
    off = np.full((4, NUM_STRINGS), -4.0, dtype=np.float32)

    frets = StatefulBeamFretboardTracker().decode_sequence(fl, on, off)
    # Only the stronger e0 should remain active; B5 must be suppressed to silent
    assert np.all(frets[:, 5] == 0)
    assert np.all(frets[:, 4] == SILENT_CLASS)
