"""Behavioral tests for v4 decoupled Stage-1 Pitch Combiner and Stage-2 Fretboard Assigner."""

from __future__ import annotations

import torch

from guitar_ml.config import NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS
from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, GUITAR_NUM_PITCHES
from guitar_ml.models.v4_decoupled import (
    V4FretboardAssigner,
    V4FretboardConfig,
    V4PitchCombiner,
    V4PitchConfig,
    compute_pitch_conditioned_assign_loss,
    extract_relative_string_prefs,
)


def test_relative_string_prefs_normalize_strictly_within_same_pitch_candidates() -> None:
    # Single frame: MIDI 64 (E4) is strong on B-string fret 5 (59+5=64) and weak on high-e open 0.
    logits = torch.full((1, 2, NUM_STRINGS, NUM_FRET_CLASSES), -4.0)
    logits[:, :, :, SILENT_CLASS] = 2.0
    logits[0, 0, 4, SILENT_CLASS] = -2.0
    logits[0, 0, 4, 5] = 4.0  # Strong E4 on B5
    logits[0, 0, 5, 0] = 0.0  # Weak E4 on e0

    prefs = extract_relative_string_prefs(logits)
    assert prefs.shape == (1, 2, NUM_STRINGS, 20)
    # Active frame 0: B5 should strongly dominate e0, and sum of E4 prefs ~ 1.0.
    assert float(prefs[0, 0, 4, 5]) > 0.90
    assert float(prefs[0, 0, 5, 0]) < 0.10
    # Silent frame 1: gated near zero so noise doesn't override ergonomics.
    assert float(prefs[0, 1].max()) < 0.05


def test_v4_stage1_and_stage2_forward_and_pitch_conditioned_loss_flow_gradients() -> None:
    stage1 = V4PitchCombiner(V4PitchConfig(d_model=64, num_heads=4, num_layers=1, dim_feedforward=128))
    stage2 = V4FretboardAssigner(
        V4FretboardConfig(d_model=64, num_heads=4, num_layers=1, dim_feedforward=128)
    )

    bp = torch.rand(2, 25, BASIC_PITCH_FEATURE_DIM)
    v3_p = torch.randn(2, 25, GUITAR_NUM_PITCHES)
    v3_on = torch.randn(2, 25, NUM_STRINGS)
    v3_off = torch.randn(2, 25, NUM_STRINGS)
    out1 = stage1(bp, v3_p, v3_on, v3_off)
    assert out1.pitch_logits.shape == (2, 25, GUITAR_NUM_PITCHES)
    assert out1.pitch_onset_logits.shape == (2, 25, GUITAR_NUM_PITCHES)

    prefs = torch.rand(2, 25, NUM_STRINGS, 20) * 0.5
    assign_logits = stage2(
        torch.sigmoid(out1.pitch_logits), torch.sigmoid(out1.pitch_onset_logits), prefs
    )
    assert assign_logits.shape == (2, 25, NUM_STRINGS, 20)

    targets = torch.full((2, 25, NUM_STRINGS), SILENT_CLASS, dtype=torch.long)
    targets[:, 5:15, 1] = 7  # E3 on A7 (also playable at D2, E12)
    targets[:, 5:15, 3] = 5  # C4 on G5 (also playable at B1, D10)

    loss = compute_pitch_conditioned_assign_loss(assign_logits, targets)
    assert float(loss.item()) > 0.0
    loss.backward()
    grad_s2 = sum(p.grad.abs().sum().item() for p in stage2.parameters() if p.grad is not None)
    assert grad_s2 > 0.0
