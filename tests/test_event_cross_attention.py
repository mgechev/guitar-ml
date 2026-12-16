"""Behavioral tests for the causal Event-Level Cross-Attention refinement head."""

from __future__ import annotations

import torch

from guitar_ml.config import NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS
from guitar_ml.models.event_cross_attention import (
    EventCrossAttentionConfig,
    EventCrossAttentionHead,
    detect_event_boundaries,
)


def test_event_boundaries_debounce_onsets_and_cover_long_sustains() -> None:
    onsets = torch.zeros((40, NUM_STRINGS))
    onsets[5, 0] = 0.9
    onsets[6, 1] = 0.85  # Within min_event_gap=3 of frame 5 -> merged into same strum
    onsets[12, 2] = 0.8

    starts = detect_event_boundaries(onsets, onset_threshold=0.3, min_event_gap=3, max_event_span=15)
    assert starts[0] == 0
    assert 5 in starts
    assert 6 not in starts
    assert 12 in starts
    # Max span of 15 ensures another boundary appears by frame 27.
    assert 27 in starts


def test_event_cross_attention_zero_init_starts_at_v2_baseline_and_trains() -> None:
    cfg = EventCrossAttentionConfig(d_model=64, num_heads=4, num_layers=1, dim_feedforward=128)
    head = EventCrossAttentionHead(cfg)

    encoded = torch.randn(2, 30, 64)
    base_logits = torch.randn(2, 30, NUM_STRINGS, NUM_FRET_CLASSES)
    onset_logits = torch.full((2, 30, NUM_STRINGS), -2.0)
    onset_logits[:, 10, 0] = 3.0
    targets = torch.full((2, 30, NUM_STRINGS), SILENT_CLASS, dtype=torch.long)
    targets[:, 10:20, 0] = 5

    # Zero-initialized residual means initial output matches base v2 logits exactly.
    head.eval()
    refined_eval = head.infer_sequence(encoded, base_logits, onset_logits)
    assert torch.allclose(refined_eval, base_logits, atol=1e-5)

    # Teacher-forced forward produces gradients cleanly.
    head.train()
    refined_train = head.forward_teacher_forced(encoded, base_logits, onset_logits, targets)
    loss = refined_train.pow(2).mean()
    loss.backward()
    grad_norm = sum(p.grad.abs().sum().item() for p in head.parameters() if p.grad is not None)
    assert grad_norm > 0.0
