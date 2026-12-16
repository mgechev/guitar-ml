"""Behavioral tests for high-certainty fretboard position locking."""

from __future__ import annotations

import numpy as np

from guitar_ml.config import NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS
from guitar_ml.decoding.stability import CERTAINTY_PRESETS, stabilize_for_display


def test_hysteresis_holds_locked_position_and_suppresses_low_certainty_flashes() -> None:
    num_frames = 12
    logits = np.full((num_frames, NUM_STRINGS, NUM_FRET_CLASSES), -5.0, dtype=np.float32)
    logits[:, :, SILENT_CLASS] = 3.0
    decoded = np.full((num_frames, NUM_STRINGS), SILENT_CLASS, dtype=np.int64)

    # Strong locked note on A-string fret 5 for frames 0..9
    logits[0:10, 1, SILENT_CLASS] = -2.0
    logits[0:10, 1, 5] = 4.0
    decoded[0:10, 1] = 5

    # On frames 4..5 (no onset), candidate tries to jump to fret 7 with mediocre confidence (~0.55)
    # while fret 5 still has decent sustain probability (~0.42 > exit_confidence=0.32).
    logits[4:6, 1, 5] = 1.8
    logits[4:6, 1, 7] = 2.05
    decoded[4:6, 1] = 7

    # Brief 2-frame ghost flash on high-e string fret 12 should be stripped (< min_stable_frames=5).
    logits[3:5, 5, SILENT_CLASS] = -2.0
    logits[3:5, 5, 12] = 4.0
    decoded[3:5, 5] = 12

    res = stabilize_for_display(logits, decoded, config=CERTAINTY_PRESETS["high"])
    assert np.all(res.frets[0:10, 1] == 5)
    assert np.all(res.frets[:, 5] == SILENT_CLASS)
    assert float(res.confidences[2, 1]) > 0.90


def test_deduplicates_same_pitch_across_strings_keeping_most_certain_position() -> None:
    # MIDI 64 (E4) on B-string fret 5 (very certain) AND high-e open 0 (less certain).
    num_frames = 8
    logits = np.full((num_frames, NUM_STRINGS, NUM_FRET_CLASSES), -5.0, dtype=np.float32)
    logits[:, :, SILENT_CLASS] = 3.0
    decoded = np.full((num_frames, NUM_STRINGS), SILENT_CLASS, dtype=np.int64)

    # B-string (4) fret 5 -> MIDI 59 + 5 = 64, high confidence (~0.97)
    logits[:, 4, SILENT_CLASS] = -2.0
    logits[:, 4, 5] = 4.5
    decoded[:, 4] = 5

    # high-e (5) open 0 -> MIDI 64 + 0 = 64, lower confidence (~0.70)
    logits[:, 5, SILENT_CLASS] = 1.0
    logits[:, 5, 0] = 2.0
    decoded[:, 5] = 0

    res = stabilize_for_display(logits, decoded, config=CERTAINTY_PRESETS["high"])
    assert np.all(res.frets[:, 4] == 5)
    assert np.all(res.frets[:, 5] == SILENT_CLASS)
