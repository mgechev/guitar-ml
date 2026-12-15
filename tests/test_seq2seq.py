"""Behavioral tests for Stage 3 token decoding, collation, and greedy inference."""

from __future__ import annotations

import numpy as np
import torch

from guitar_ml.config import AudioConfig, ModelConfig, SILENT_CLASS
from guitar_ml.data import tab_frames_to_tokens, tokens_to_tab_frames
from guitar_ml.models import build_cqt_transcriber
from guitar_ml.training import collate_seq2seq_batch, decode_greedy_batch


def test_should_roundtrip_tab_frames_through_stage3_tokens() -> None:
    # Arrange
    grid = np.full((5, 6), SILENT_CLASS, dtype=np.int64)
    grid[0, 0] = 3
    grid[0, 1] = 5
    grid[2, 4] = 12
    grid[4, 5] = 0

    # Act
    tokens = tab_frames_to_tokens(grid)
    reconstructed = tokens_to_tab_frames(tokens, num_frames=5)

    # Assert
    assert np.array_equal(reconstructed, grid)


def test_should_collate_and_greedily_decode_cross_attention_batch() -> None:
    # Arrange
    audio_cfg = AudioConfig()
    model_cfg = ModelConfig(
        d_model=64, num_heads=4, num_encoder_layers=1, num_decoder_layers=1, use_decoder=True
    )
    model = build_cqt_transcriber(audio_cfg, model_cfg)
    sample_a = (torch.randn(8, audio_cfg.num_freq_bins), torch.full((8, 6), SILENT_CLASS))
    sample_b = (torch.randn(8, audio_cfg.num_freq_bins), torch.full((8, 6), SILENT_CLASS))
    sample_b[1][0, 0] = 5

    # Act
    batch = collate_seq2seq_batch([sample_a, sample_b])
    decoded_tokens = decode_greedy_batch(model, batch.features, max_decode_steps=10)

    # Assert
    assert batch.decoder_inputs.shape == batch.decoder_targets.shape
    assert len(decoded_tokens) == 2
    assert all(len(seq) <= 10 for seq in decoded_tokens)
