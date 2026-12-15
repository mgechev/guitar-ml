"""Behavioral tests for Multipitch F1, Tab F1, and TDR metrics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from guitar_ml.config import NUM_FRET_CLASSES, SILENT_CLASS
from guitar_ml.evaluation import compute_frame_metrics
from guitar_ml.training.trainer import compute_multipitch_bce_loss


def test_should_return_perfect_scores_for_identical_predictions() -> None:
    # Arrange
    targets = np.full((4, 6), SILENT_CLASS, dtype=np.int64)
    targets[0, 0] = 5  # A2 on low E fret 5
    targets[1, 2] = 7  # A3 on D fret 7

    # Act
    metrics = compute_frame_metrics(targets, targets)

    # Assert
    assert metrics.multipitch_f1 == pytest.approx(1.0)
    assert metrics.tab_f1 == pytest.approx(1.0)
    assert metrics.tdr == pytest.approx(1.0)


def test_should_distinguish_correct_pitch_on_wrong_string_via_tdr() -> None:
    # Arrange: target is A2 on low E fret 5 (MIDI 45); pred is open A string fret 0 (MIDI 45)
    targets = np.full((2, 6), SILENT_CLASS, dtype=np.int64)
    preds = np.full((2, 6), SILENT_CLASS, dtype=np.int64)
    targets[0, 0] = 5  # E2 + 5 = 45
    preds[0, 1] = 0  # A2 + 0 = 45

    # Act
    metrics = compute_frame_metrics(preds, targets)

    # Assert: pitch is 100% right, exact string/fret is 0% right -> TDR = 0
    assert metrics.multipitch_f1 == pytest.approx(1.0)
    assert metrics.tab_f1 == pytest.approx(0.0)
    assert metrics.tdr == pytest.approx(0.0)


def test_should_compute_lower_multipitch_bce_for_aligned_logits_than_wrong_logits() -> None:
    # Arrange: target has A2 (string 0, fret 5) active at frame 0
    targets = torch.full((1, 2, 6), SILENT_CLASS, dtype=torch.long)
    targets[0, 0, 0] = 5

    good_logits = torch.full((1, 2, 6, NUM_FRET_CLASSES), -5.0)
    good_logits[:, :, :, SILENT_CLASS] = 5.0
    good_logits[0, 0, 0, SILENT_CLASS] = -5.0
    good_logits[0, 0, 0, 5] = 5.0

    bad_logits = torch.full((1, 2, 6, NUM_FRET_CLASSES), -5.0)
    bad_logits[:, :, :, SILENT_CLASS] = 5.0

    # Act
    good_loss = float(compute_multipitch_bce_loss(good_logits, targets).item())
    bad_loss = float(compute_multipitch_bce_loss(bad_logits, targets).item())

    # Assert
    assert good_loss < bad_loss * 0.1
