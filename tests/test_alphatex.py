"""Behavioral tests for the alphaTex Guitar Pro parser and symbolic window rasterizer."""

from __future__ import annotations

import numpy as np

from guitar_ml.config import SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data.alphatex import parse_alphatex_track, rasterize_symbolic_window


def test_parses_standard_e_chords_and_maps_alpha_strings_high_to_low() -> None:
    sample = """
\\instrument 27
\\tuning E5 B4 G4 D4 A3 E3
\\frets 24
:4 (0.6 2.5 2.4 1.3 0.2 0.1) (3.6 2.5 0.4 0.3 0.2 3.1) |
:8 5.6 7.6 5.5 7.5 5.4 7.4 5.3 7.3 |
"""
    track = parse_alphatex_track(
        sample, track_id="test_clean", tempo_bpm=120, min_notes=8, min_duration_sec=1.0
    )
    assert track is not None
    assert track.instrument == 27

    # First chord is open E major: 0.6 -> string_index 0 (low E) fret 0, 1.3 -> string 3 (G) fret 1.
    chord0 = [n for n in track.notes if abs(n.onset_sec) < 1e-6]
    by_string = {n.string_index: n.fret for n in chord0}
    assert by_string == {0: 0, 1: 2, 2: 2, 3: 1, 4: 0, 5: 0}
    for n in chord0:
        assert n.midi_pitch == STANDARD_TUNING_MIDI[n.string_index] + n.fret

    targets, onsets = rasterize_symbolic_window(track.notes, 0.0, num_frames=100, fps=50.0)
    assert targets.shape == (100, 6)
    assert int(targets[5, 0]) == 0
    assert int(targets[5, 1]) == 2
    assert float(onsets[0, 0]) == 1.0


def test_rejects_drop_d_and_non_guitar_instruments() -> None:
    drop_d = "\\instrument 27\n\\tuning E5 B4 G4 D4 A3 D3\n:4 " + " ".join(["0.6"] * 30)
    bass = "\\instrument 33\n\\tuning E5 B4 G4 D4 A3 E3\n:4 " + " ".join(["0.6"] * 30)
    assert parse_alphatex_track(drop_d, "drop_d", min_notes=4) is None
    assert parse_alphatex_track(bass, "bass", min_notes=4) is None
