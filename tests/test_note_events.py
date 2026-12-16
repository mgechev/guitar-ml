"""Behavioral tests for note-event tab extraction, onset metrics, and ASCII rendering."""

from __future__ import annotations

import numpy as np
import pytest

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.evaluation import (
    TabNoteEvent,
    compute_note_event_metrics,
    extract_tab_note_events,
    render_event_ascii_tab,
)


def _silent_grid(num_frames: int) -> np.ndarray:
    return np.full((num_frames, NUM_STRINGS), SILENT_CLASS, dtype=np.int64)


def _make_event(
    string_index: int,
    fret: int,
    onset_sec: float,
    offset_sec: float = 0.2,
    fps: float = 50.0,
) -> TabNoteEvent:
    return TabNoteEvent(
        string_index=string_index,
        fret=fret,
        midi_pitch=STANDARD_TUNING_MIDI[string_index] + fret,
        onset_frame=int(round(onset_sec * fps)),
        offset_frame=int(round(offset_sec * fps)),
        onset_sec=onset_sec,
        offset_sec=offset_sec,
    )


def test_splits_repeated_same_fret_attacks_after_onset_dip() -> None:
    frets = _silent_grid(14)
    frets[1:13, 2] = 5  # Sustained fret 5 on D string across two picked attacks.

    onset_probs = np.zeros((14, NUM_STRINGS), dtype=np.float32)
    onset_probs[1, 2] = 0.90  # Initial pluck
    onset_probs[2, 2] = 0.55  # Soft neighbor should NOT split before a dip
    onset_probs[3:6, 2] = 0.08  # Sustain dip below threshold
    onset_probs[6, 2] = 0.50  # Rising edge of second pluck
    onset_probs[7, 2] = 0.85  # Local peak of second pluck
    onset_probs[8:13, 2] = 0.10

    events = extract_tab_note_events(
        frets,
        onset_probs=onset_probs,
        fps=50.0,
        min_duration_frames=2,
        onset_retrigger_threshold=0.45,
    )

    assert len(events) == 2
    assert (events[0].string_index, events[0].fret) == (2, 5)
    assert (events[0].onset_frame, events[0].offset_frame) == (1, 7)
    assert (events[1].onset_frame, events[1].offset_frame) == (7, 13)
    assert events[0].midi_pitch == STANDARD_TUNING_MIDI[2] + 5


def test_does_not_split_without_dip_and_filters_short_blips() -> None:
    frets = _silent_grid(10)
    frets[1:7, 0] = 3  # Continuous fret 3 on low E
    frets[4, 5] = 7  # 1-frame noise blip on high e

    onset_probs = np.zeros((10, NUM_STRINGS), dtype=np.float32)
    onset_probs[1:7, 0] = 0.80  # Never dips below threshold -> single event

    events = extract_tab_note_events(
        frets, onset_probs=onset_probs, fps=50.0, min_duration_frames=2
    )

    assert len(events) == 1
    assert events[0].string_index == 0
    assert events[0].fret == 3
    assert (events[0].onset_frame, events[0].offset_frame) == (1, 7)


def test_matches_onsets_within_50ms_tolerance_greedily() -> None:
    gt = (
        _make_event(1, 5, onset_sec=0.10),
        _make_event(1, 5, onset_sec=0.30),
        _make_event(2, 7, onset_sec=0.50),
    )
    preds = (
        _make_event(1, 5, onset_sec=0.14),  # +40 ms -> matches 0.10
        _make_event(1, 5, onset_sec=0.15),  # +50 ms -> already taken by closer 0.14
        _make_event(1, 5, onset_sec=0.35),  # +50 ms -> matches 0.30 boundary
        _make_event(2, 7, onset_sec=0.56),  # +60 ms -> outside ±50 ms tolerance
    )

    metrics = compute_note_event_metrics(preds, gt, onset_tolerance_sec=0.05)

    assert metrics.matched_notes == 2
    assert metrics.pred_notes == 4
    assert metrics.gt_notes == 3
    assert metrics.note_precision == pytest.approx(2 / 4)
    assert metrics.note_recall == pytest.approx(2 / 3)
    assert metrics.note_tab_f1 == pytest.approx(4 / 7)
    assert metrics.note_pitch_f1 == pytest.approx(4 / 7)
    assert metrics.note_tdr == pytest.approx(1.0)


def test_wrong_string_same_pitch_lowers_note_tdr_but_keeps_pitch_f1() -> None:
    # A2 (MIDI 45) on low E fret 5 vs open A fret 0; D3 (MIDI 50) matched on exact string.
    gt = (
        _make_event(0, 5, onset_sec=0.20),  # Low E fret 5 = MIDI 45
        _make_event(2, 0, onset_sec=0.60),  # Open D fret 0 = MIDI 50
    )
    preds = (
        _make_event(1, 0, onset_sec=0.22),  # Open A fret 0 = MIDI 45 (wrong string!)
        _make_event(2, 0, onset_sec=0.61),  # Open D fret 0 = MIDI 50 (exact match)
    )

    metrics = compute_note_event_metrics(preds, gt, onset_tolerance_sec=0.05)

    assert metrics.note_pitch_f1 == pytest.approx(1.0)
    assert metrics.note_tab_f1 == pytest.approx(0.5)
    assert metrics.note_tdr == pytest.approx(0.5)
    assert metrics.matched_notes == 1


def test_render_event_ascii_tab_places_frets_only_at_onset_columns() -> None:
    events = (
        _make_event(0, 5, onset_sec=0.25, offset_sec=0.95),  # Long sustained note
        _make_event(0, 7, onset_sec=0.75, offset_sec=0.95),
        _make_event(3, 12, onset_sec=0.25, offset_sec=0.60),  # Chord partner with 2-digit fret
        _make_event(5, 3, onset_sec=1.50, offset_sec=1.80),  # Outside window -> omitted
    )

    rendered = render_event_ascii_tab(events, window_start_sec=0.0, window_end_sec=1.0, cols=8)
    lines = rendered.splitlines()

    assert len(lines) == NUM_STRINGS
    assert [line[:2] for line in lines] == ["e|", "B|", "G|", "D|", "A|", "E|"]
    assert len({len(line) for line in lines}) == 1

    low_e_line = lines[5]
    g_line = lines[2]
    high_e_line = lines[0]

    # Fret 5 and fret 7 appear exactly once each — never repeated across sustain frames.
    assert low_e_line.count("5") == 1
    assert low_e_line.count("7") == 1
    assert "5-5" not in low_e_line
    assert g_line.count("12") == 1
    assert "3" not in high_e_line
    # Vertical chord alignment: fret 12 on G starts at the same column as fret 5 on low E.
    assert g_line.index("12") == low_e_line.index("5")
