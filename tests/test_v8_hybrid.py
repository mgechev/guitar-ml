"""Behavioral tests for v8 Hybrid Semitone-Axial RoPE Conformer and -1.5 silence-fill shift."""

from __future__ import annotations

import torch

from guitar_ml.config import NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS
from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, GUITAR_NUM_PITCHES
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.data.v8_dataset import ZSCORE_SILENCE_FILL, _shift_zscore_hcqt_fill, _shift_zscore_logmel_fill
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v8_hybrid import V8HybridSemitoneTranscriber
from guitar_ml.training.v6_losses import build_class_weights, targets_to_pitch_roll
from guitar_ml.training.v7_losses import V7LossConfig, compute_v7_total_loss, targets_to_pitch_onsets


def test_v8_hybrid_supports_both_full_and_causal_200ms_modes() -> None:
    conf = V7ConformerConfig(d_model=128, num_heads=4, num_layers=2, dropout=0.1, chunk_size=4, lookahead_frames=10)
    model = V8HybridSemitoneTranscriber(
        HcqtConfig(), LogMelConfig(), conf, BASIC_PITCH_FEATURE_DIM,
        conv_channels=(16, 32), freq_gru_layers=1, freq_gru_hidden=24, per_pitch_dim=16,
    )
    hcqt = torch.randn(2, 20, 6, 144)
    bp = torch.rand(2, 20, BASIC_PITCH_FEATURE_DIM)
    mel = torch.randn(2, 20, 64)

    out_full = model(hcqt, bp, mel, causal_chunked=False)
    out_causal = model(hcqt, bp, mel, causal_chunked=True)

    assert out_full.frame_logits.shape == (2, 20, NUM_STRINGS, NUM_FRET_CLASSES)
    assert out_causal.pitch_logits.shape == (2, 20, GUITAR_NUM_PITCHES)

    targets = torch.full((2, 20, NUM_STRINGS), SILENT_CLASS, dtype=torch.int64)
    targets[:, 5:12, 5] = 0
    onsets = torch.zeros((2, 20, NUM_STRINGS))
    onsets[:, 5, 5] = 1.0
    offsets = torch.zeros((2, 20, NUM_STRINGS))

    loss = compute_v7_total_loss(
        out_causal, targets, onsets, offsets,
        targets_to_pitch_roll(targets), targets_to_pitch_onsets(targets, onsets),
        build_class_weights(0.8, hcqt.device), torch.tensor([6.0]), torch.tensor([6.0]),
        V7LossConfig(),
    )
    loss.backward()
    assert float(loss.item()) > 0.0


def test_zscore_silence_fill_replaces_vacated_low_bins_with_minus_1_5() -> None:
    hcqt = torch.zeros((8, 6, 144))
    shifted_h = _shift_zscore_hcqt_fill(hcqt, semitones=3, bins_per_semitone=3)
    assert torch.all(shifted_h[:, :, :9] == ZSCORE_SILENCE_FILL)
    assert torch.all(shifted_h[:, :, 9:] == 0.0)

    mel = torch.ones((8, 64))
    shifted_m = _shift_zscore_logmel_fill(mel, semitones=4, mel_cfg=LogMelConfig())
    assert float(shifted_m[:, 0].mean().item()) == ZSCORE_SILENCE_FILL
