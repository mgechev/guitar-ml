"""Behavioral tests for Stage 2 and Stage 3 modular transcriber architectures."""

from __future__ import annotations

import torch

from guitar_ml.config import (
    AudioConfig,
    BOS_TOKEN_ID,
    ModelConfig,
    NUM_FRET_CLASSES,
    NUM_STRINGS,
    TAB_VOCAB_SIZE,
)
from guitar_ml.models import (
    build_cqt_transcriber,
    build_embedding_transcriber,
    build_hybrid_transcriber,
)


def test_should_produce_frame_logits_with_cqt_cnn_and_transformer_encoder() -> None:
    # Arrange
    audio_cfg = AudioConfig()
    model_cfg = ModelConfig(d_model=64, num_heads=4, num_encoder_layers=2, use_decoder=False)
    model = build_cqt_transcriber(audio_cfg, model_cfg)
    dummy_cqt = torch.randn(2, 50, audio_cfg.num_freq_bins)

    # Act
    output = model(dummy_cqt)

    # Assert
    assert output.frame_logits.shape == (2, 50, NUM_STRINGS, NUM_FRET_CLASSES)
    assert output.decoder_logits is None


def test_should_support_spectrostream_style_embeddings_and_cross_attention_decoder() -> None:
    # Arrange
    model_cfg = ModelConfig(
        d_model=64,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        use_decoder=True,
    )
    model = build_embedding_transcriber(embedding_dim=128, model_config=model_cfg)
    dummy_codec_latents = torch.randn(2, 40, 128)
    dummy_target_tokens = torch.full((2, 12), BOS_TOKEN_ID, dtype=torch.long)

    # Act
    output = model(dummy_codec_latents, decoder_input_ids=dummy_target_tokens)

    # Assert
    assert output.frame_logits.shape == (2, 40, NUM_STRINGS, NUM_FRET_CLASSES)
    assert output.decoder_logits is not None
    assert output.decoder_logits.shape == (2, 12, TAB_VOCAB_SIZE)


def test_should_fuse_cqt_and_spectrostream_streams_in_hybrid_transcriber() -> None:
    # Arrange
    audio_cfg = AudioConfig()
    model_cfg = ModelConfig(d_model=64, num_heads=4, num_encoder_layers=2, use_decoder=False)
    model = build_hybrid_transcriber(audio_cfg, embedding_dim=256, model_config=model_cfg)
    dummy_hybrid = torch.randn(2, 50, audio_cfg.num_freq_bins + 256)

    # Act
    output = model(dummy_hybrid)

    # Assert
    assert output.frame_logits.shape == (2, 50, NUM_STRINGS, NUM_FRET_CLASSES)
