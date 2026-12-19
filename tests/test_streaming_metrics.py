"""Behavioral unit tests for official mir_eval and online streaming stability diagnostics."""

from __future__ import annotations

import numpy as np

from guitar_ml.config import SILENT_CLASS
from guitar_ml.evaluation.note_events import extract_tab_note_events
from guitar_ml.evaluation.streaming_metrics import (
    compute_official_mir_eval,
    compute_stability_diagnostics,
    frames_to_mir_eval_freqs,
)


def test_official_mir_eval_perfect_match() -> None:
    frets = np.full((100, 6), SILENT_CLASS, dtype=np.int64)
    frets[10:60, 0] = 0  # E2
    frets[10:60, 1] = 2  # B2
    frets[10:60, 2] = 2  # E3
    times, freqs = frames_to_mir_eval_freqs(frets, fps=50.0)
    events = extract_tab_note_events(frets, fps=50.0)

    res = compute_official_mir_eval(times, freqs, times, freqs, events, events)
    assert res.multipitch_f1 == 1.0
    assert res.note_onset_f1 == 1.0
    assert res.note_onset_offset_f1 == 1.0


def test_stability_diagnostics_detects_onset_delay_and_string_flip() -> None:
    gt = np.full((100, 6), SILENT_CLASS, dtype=np.int64)
    gt[10:60, 5] = 0  # High E4 open string for 1.0 s

    pred = np.full((100, 6), SILENT_CLASS, dtype=np.int64)
    # Delayed by 2 frames (+40 ms) and flips mid-note to B string fret 5 (same pitch E4)
    pred[12:35, 5] = 0
    pred[35:60, 4] = 5

    gt_events = extract_tab_note_events(gt, fps=50.0)
    pred_events = extract_tab_note_events(pred, fps=50.0)
    diag = compute_stability_diagnostics(pred, gt, pred_events, gt_events, fps=50.0)

    assert abs(diag.median_onset_delay_ms - 40.0) < 1e-6
    assert diag.string_flips_per_note_sec > 0.5
    assert diag.flickers_per_note_sec > 0.5
