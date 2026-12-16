"""Behavioral tests for the Stage-2 decoupled FretboardPathTracker."""

from __future__ import annotations

import numpy as np

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data.basic_pitch import GUITAR_MIN_MIDI, GUITAR_NUM_PITCHES
from guitar_ml.decoding.fretboard_tracker import (
    FretboardTrackerConfig,
    enumerate_chord_voicings,
    track_fretboard_path,
)


def test_enumerates_playable_barre_and_open_voicings_for_am_triad() -> None:
    # A2 (45), E3 (52), A3 (57), C4 (60), E4 (64)
    pitches = (45, 52, 57, 60, 64)
    voicings = enumerate_chord_voicings(pitches, None, None, FretboardTrackerConfig())
    assert len(voicings) > 0
    # Open Am (x-0-2-2-1-0) should be among the top playable voicings!
    voicing_tuples = [v for v, _ in voicings]
    assert (SILENT_CLASS, 0, 2, 2, 1, 0) in voicing_tuples


def test_tracks_hand_position_continuously_without_jumping_across_neck() -> None:
    # Sequence: 10 frames of high-position A4 (MIDI 69, playable at e5/B10/G14/D19)
    # anchored by low-E fret 12 E3 + A12 A3 + D14 E4 + G14 A4 -> hand around fret 12-14,
    # followed by 10 frames of G4 (MIDI 67, playable at e3/B8/G12/D17).
    # Without acoustic cue, hand-position history should keep G4 at G-string fret 12 (near 12-14)
    # instead of jumping all the way down to e-string fret 3!
    pitch_probs = np.zeros((20, GUITAR_NUM_PITCHES), dtype=np.float32)
    # Frames 0..9: E4 (64) + A4 (69) + C#5 (73) + E5 (76) -> only playable high up (frets 9-14)!
    for midi in (64, 69, 73, 76):
        pitch_probs[0:10, midi - GUITAR_MIN_MIDI] = 0.95
    # Frames 10..19: single note G4 (67) -> can be played at e3, B8, G12, D17.
    pitch_probs[10:20, 67 - GUITAR_MIN_MIDI] = 0.95

    frets = track_fretboard_path(
        pitch_probs,
        acoustic_frame_logits=None,
        config=FretboardTrackerConfig(min_pitch_hold_frames=2),
    )
    # In frames 10..19, G4 should stay near the high hand position (fret >= 8), not jump to fret 3!
    active_frets_tail = [int(f) for f in frets[15] if f != SILENT_CLASS]
    assert len(active_frets_tail) == 1
    assert active_frets_tail[0] >= 8
    # Verify pitch exactness: string tuning + fret == 67
    s_idx = int(np.flatnonzero(frets[15] != SILENT_CLASS)[0])
    assert STANDARD_TUNING_MIDI[s_idx] + active_frets_tail[0] == 67
