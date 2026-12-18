"""Behavioral tests for v9 True 2D Harmonic-Axial Time-Frequency Transcriber."""

from __future__ import annotations

import torch

from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, GUITAR_NUM_PITCHES
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v9_axial import V9AxialHarmonicTranscriber
from guitar_ml.training.v6_losses import build_class_weights
from guitar_ml.training.v7_losses import V7LossConfig, compute_v7_total_loss


def test_v9_axial_forward_shapes_and_dual_mode_gradients() -> None:
    conf_cfg = V7ConformerConfig(d_model=64, num_heads=4, num_layers=2, dropout=0.1, chunk_size=4, lookahead_frames=10)
    model = V9AxialHarmonicTranscriber(HcqtConfig(), LogMelConfig(), conf_cfg, BASIC_PITCH_FEATURE_DIM, axial_dim=32)

    hcqt = torch.randn(2, 40, 6, 144)
    bp = torch.rand(2, 40, BASIC_PITCH_FEATURE_DIM)
    mel = torch.randn(2, 40, 64)

    for causal in (False, True):
        out = model(hcqt, bp, mel, causal_chunked=causal)
        assert out.frame_logits.shape == (2, 40, 6, 21)
        assert out.onset_logits.shape == (2, 40, 6)
        assert out.offset_logits.shape == (2, 40, 6)
        assert out.pitch_logits.shape == (2, 40, GUITAR_NUM_PITCHES)
        assert out.pitch_onset_logits.shape == (2, 40, GUITAR_NUM_PITCHES)
        assert torch.isfinite(out.frame_logits).all()

    targets = torch.full((2, 40, 6), 20, dtype=torch.long)
    targets[:, 5:12, 1] = 3
    onsets = torch.zeros((2, 40, 6))
    offsets = torch.zeros((2, 40, 6))
    pitch_roll = torch.zeros((2, 40, GUITAR_NUM_PITCHES))
    pitch_onsets = torch.zeros((2, 40, GUITAR_NUM_PITCHES))
    string_mask = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])

    loss = compute_v7_total_loss(
        out,
        targets,
        onsets,
        offsets,
        pitch_roll,
        pitch_onsets,
        build_class_weights(0.8, torch.device("cpu")),
        torch.tensor([6.0]),
        torch.tensor([6.0]),
        V7LossConfig(),
        string_mask=string_mask,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_v9_axial_blocks_are_strictly_causal_when_enabled() -> None:
    """Perturbing future frames must have zero effect on earlier frames in causal Harmonic-Axial blocks."""
    from guitar_ml.models.v9_axial import _HarmonicAxialBlock

    blocks = [
        _HarmonicAxialBlock(channels=32, num_heads=4, dilation=d, dropout=0.0).eval()
        for d in (1, 3, 9, 27)
    ]
    x_a = torch.randn(1, 50, 48, 32)
    x_b = x_a.clone()
    x_b[:, 20:] += 5.0

    with torch.no_grad():
        y_a, y_b = x_a, x_b
        for blk in blocks:
            y_a = blk(y_a, causal_chunked=True)
            y_b = blk(y_b, causal_chunked=True)

    diff = (y_a[:, :20] - y_b[:, :20]).abs().max().item()
    assert diff < 1e-5, f"Future leakage detected in causal Harmonic-Axial blocks: {diff}"
