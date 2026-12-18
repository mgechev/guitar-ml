"""Behavioral tests for v6 semi-supervised losses, pitch-roll shifts, and Log-Mel pitch warping."""

from __future__ import annotations

import torch

from guitar_ml.config import NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS
from guitar_ml.data.basic_pitch import GUITAR_NUM_PITCHES
from guitar_ml.data.logmel import shift_logmel_semitones
from guitar_ml.training.v6_losses import (
    build_class_weights,
    compute_masked_bce_logits,
    compute_masked_frame_ce,
    compute_multipitch_bce_from_roll,
    shift_pitch_roll_semitones,
    targets_to_pitch_roll,
)


def test_targets_to_pitch_roll_maps_open_strings_accurately() -> None:
    targets = torch.full((4, NUM_STRINGS), SILENT_CLASS, dtype=torch.int64)
    targets[1, 0] = 0  # Low E2 -> pitch index 0
    targets[1, 5] = 0  # High E4 -> pitch index 24 (MIDI 64 - 40)

    roll = targets_to_pitch_roll(targets)

    assert roll.shape == (4, GUITAR_NUM_PITCHES)
    assert float(roll[1, 0]) == 1.0
    assert float(roll[1, 24]) == 1.0
    assert float(roll.sum()) == 2.0


def test_shift_pitch_roll_shifts_up_without_mutating_input() -> None:
    roll = torch.zeros((3, GUITAR_NUM_PITCHES), dtype=torch.float32)
    roll[0, 5] = 1.0
    roll[2, 47] = 1.0

    shifted = shift_pitch_roll_semitones(roll, 3)

    assert float(roll[0, 5]) == 1.0
    assert float(shifted[0, 8]) == 1.0
    assert float(shifted[0, 5]) == 0.0
    assert float(shifted[2].sum()) == 0.0  # 47 + 3 = 50 overflows 49 bins


def test_masked_frame_ce_ignores_pitch_only_samples() -> None:
    logits = torch.randn((2, 6, NUM_STRINGS, NUM_FRET_CLASSES), requires_grad=True)
    targets = torch.full((2, 6, NUM_STRINGS), SILENT_CLASS, dtype=torch.int64)
    targets[0, :, 0] = 3
    weights = build_class_weights(0.8, logits.device)

    loss_all_masked = compute_masked_frame_ce(logits, targets, torch.tensor([0.0, 0.0]), weights)
    loss_first_only = compute_masked_frame_ce(logits, targets, torch.tensor([1.0, 0.0]), weights)

    assert float(loss_all_masked.item()) == 0.0
    assert float(loss_first_only.item()) > 0.0
    loss_first_only.backward()
    assert logits.grad is not None
    assert float(logits.grad[1].abs().sum().item()) == 0.0
    assert float(logits.grad[0].abs().sum().item()) > 0.0


def test_semi_supervised_multipitch_bce_propagates_gradients() -> None:
    logits = torch.zeros((2, 5, NUM_STRINGS, NUM_FRET_CLASSES), requires_grad=True)
    pitch_roll = torch.zeros((2, 5, GUITAR_NUM_PITCHES), dtype=torch.float32)
    pitch_roll[:, :, 12] = 1.0

    loss = compute_multipitch_bce_from_roll(logits, pitch_roll)
    loss.backward()

    assert float(loss.item()) > 0.0
    assert logits.grad is not None
    assert float(logits.grad.abs().sum().item()) > 0.0


def test_masked_bce_logits_respects_sample_mask() -> None:
    logits = torch.zeros((2, 4, NUM_STRINGS), requires_grad=True)
    targets = torch.ones((2, 4, NUM_STRINGS))
    loss = compute_masked_bce_logits(logits, targets, torch.tensor([0.0, 1.0]))
    loss.backward()

    assert float(loss.item()) > 0.0
    assert logits.grad is not None
    assert float(logits.grad[0].abs().sum().item()) == 0.0
    assert float(logits.grad[1].abs().sum().item()) > 0.0


def test_shift_logmel_semitones_preserves_shape_and_shifts_energy_up() -> None:
    mel = torch.zeros((8, 64), dtype=torch.float32)
    mel[:, 20] = 1.0

    shifted = shift_logmel_semitones(mel, 4)

    assert shifted.shape == (8, 64)
    assert int(shifted[0].argmax().item()) > 20
