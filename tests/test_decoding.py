"""Behavioral tests for guitar chord identification and ergonomic tab decoding."""

from __future__ import annotations

import numpy as np

from guitar_ml.config import NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS
from guitar_ml.decoding import (
    ErgonomicDecodeConfig,
    decode_ergonomic_frames,
    identify_chord,
)


def test_identify_common_guitar_chords_and_inversions() -> None:
    # Open C major: x-3-2-0-1-0
    c_maj = identify_chord([SILENT_CLASS, 3, 2, 0, 1, 0])
    assert c_maj.symbol == "C"
    assert c_maj.quality == "major"
    assert c_maj.hand_span == (1, 3)

    # Barre Am7 at 5th fret: 5-7-5-5-5-5
    am7 = identify_chord([5, 7, 5, 5, 5, 5])
    assert am7.symbol == "Am7"
    assert am7.root_name == "A"
    assert am7.hand_span == (5, 7)

    # Slash chord D/F#: 2-x-0-2-3-2
    d_over_fsharp = identify_chord([2, SILENT_CLASS, 0, 2, 3, 2])
    assert d_over_fsharp.symbol == "D/F#"
    assert d_over_fsharp.bass_name == "F#"

    # Power chord A5: 5-7-7-x-x-x
    a5 = identify_chord([5, 7, 7, SILENT_CLASS, SILENT_CLASS, SILENT_CLASS])
    assert a5.symbol == "A5"

    # Single note E on 5th string 7th fret
    single = identify_chord([SILENT_CLASS, 7, SILENT_CLASS, SILENT_CLASS, SILENT_CLASS, SILENT_CLASS])
    assert single.symbol == "E"
    assert single.quality == "note"

    # Silence
    silent = identify_chord([SILENT_CLASS] * NUM_STRINGS)
    assert silent.symbol == "—"
    assert silent.active_strings == 0


def test_ergonomic_decoder_prefers_playable_hand_span_and_kills_1frame_glitch() -> None:
    # 6 frames: frames 0..5 have strong fret 5 on low E and A, while G string
    # slightly favors an impossible stretch at fret 14 vs playable fret 5.
    logits = np.full((6, NUM_STRINGS, NUM_FRET_CLASSES), -5.0, dtype=np.float32)
    logits[:, :, SILENT_CLASS] = 2.0
    for s in (0, 1):
        logits[:, s, SILENT_CLASS] = -2.0
        logits[:, s, 5] = 4.0

    # G string has near-tie between fret 14 (span=9!) and fret 5 (span=0).
    logits[:, 3, SILENT_CLASS] = -2.0
    logits[:, 3, 14] = 3.2
    logits[:, 3, 5] = 3.0

    # Inject a 1-frame noise blip on high-e string at frame 2.
    logits[2, 5, SILENT_CLASS] = -1.0
    logits[2, 5, 6] = 2.5

    result = decode_ergonomic_frames(logits, config=ErgonomicDecodeConfig(min_hold_frames=2))
    # Joint span penalty should pull G string from impossible fret 14 down to fret 5.
    assert np.all(result.frets[:, 3] == 5)
    # 1-frame blip on high-e should be removed.
    assert np.all(result.frets[:, 5] == SILENT_CLASS)
