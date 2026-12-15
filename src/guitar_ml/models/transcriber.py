"""Composable guitar tablature transcription model."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn

from guitar_ml.config import AudioConfig, ModelConfig
from guitar_ml.models.encoder import GuitarTransformerEncoder
from guitar_ml.models.frontends import (
    CqtCnnFrontEnd,
    HybridFrontEnd,
    PrecomputedEmbeddingFrontEnd,
)
from guitar_ml.models.heads import CrossAttentionTabDecoder, FrameTabHead


@dataclass(frozen=True)
class TranscriberOutput:
    """Structured forward output supporting Stage 2 and Stage 3 training."""

    frame_logits: Tensor  # [B, T, 6, 21]
    decoder_logits: Tensor | None  # [B, L, vocab_size] when decoder is active


class GuitarTabTranscriber(nn.Module):
    """Composable pipeline: Front-end -> Transformer Encoder -> Frame/Decoder Heads."""

    def __init__(
        self,
        front_end: nn.Module,
        encoder: GuitarTransformerEncoder,
        frame_head: FrameTabHead,
        decoder: CrossAttentionTabDecoder | None = None,
    ) -> None:
        super().__init__()
        self._front_end = front_end
        self._encoder = encoder
        self._frame_head = frame_head
        self._decoder = decoder

    def encode_audio(self, features: Tensor) -> Tensor:
        """Run front-end and Transformer encoder to obtain [B, T, D] audio memory."""
        frame_embeddings = self._front_end(features)
        return self._encoder(frame_embeddings)

    def decode_tokens(self, target_tokens: Tensor, encoder_memory: Tensor) -> Tensor:
        """Run cross-attention decoder over target tokens and precomputed audio memory."""
        if self._decoder is None:
            raise ValueError("Model was initialized without a CrossAttentionTabDecoder.")
        return self._decoder(target_tokens, encoder_memory)

    def forward(
        self,
        features: Tensor,
        decoder_input_ids: Tensor | None = None,
    ) -> TranscriberOutput:
        """Run transcription forward pass.

        Args:
            features: Audio feature tensor [B, T, F].
            decoder_input_ids: Optional [B, L] token IDs for Stage 3 teacher forcing.

        Returns:
            ``TranscriberOutput`` containing frame logits and optional decoder logits.
        """
        memory = self.encode_audio(features)
        frame_logits = self._frame_head(memory)
        decoder_logits = None
        if self._decoder is not None and decoder_input_ids is not None:
            decoder_logits = self._decoder(decoder_input_ids, memory)
        return TranscriberOutput(
            frame_logits=frame_logits,
            decoder_logits=decoder_logits,
        )


def build_cqt_transcriber(
    audio_config: AudioConfig,
    model_config: ModelConfig,
) -> GuitarTabTranscriber:
    """Build a transcriber with the CQT 2D CNN front-end."""
    front_end = CqtCnnFrontEnd(
        num_freq_bins=audio_config.num_freq_bins,
        d_model=model_config.d_model,
        dropout=model_config.dropout,
    )
    return _assemble_transcriber(front_end, model_config)


def build_embedding_transcriber(
    embedding_dim: int,
    model_config: ModelConfig,
) -> GuitarTabTranscriber:
    """Build a transcriber for precomputed codec latents (e.g. SpectroStream)."""
    front_end = PrecomputedEmbeddingFrontEnd(
        embedding_dim=embedding_dim,
        d_model=model_config.d_model,
        dropout=model_config.dropout,
    )
    return _assemble_transcriber(front_end, model_config)


def build_hybrid_transcriber(
    audio_config: AudioConfig,
    embedding_dim: int,
    model_config: ModelConfig,
) -> GuitarTabTranscriber:
    """Build a transcriber fusing CQT-CNN and SpectroStream embeddings."""
    front_end = HybridFrontEnd(
        num_freq_bins=audio_config.num_freq_bins,
        embedding_dim=embedding_dim,
        d_model=model_config.d_model,
        dropout=model_config.dropout,
    )
    return _assemble_transcriber(front_end, model_config)


def _assemble_transcriber(
    front_end: nn.Module,
    model_config: ModelConfig,
) -> GuitarTabTranscriber:
    encoder = GuitarTransformerEncoder(model_config)
    frame_head = FrameTabHead(model_config.d_model, model_config.dropout)
    decoder = CrossAttentionTabDecoder(model_config) if model_config.use_decoder else None
    return GuitarTabTranscriber(
        front_end=front_end,
        encoder=encoder,
        frame_head=frame_head,
        decoder=decoder,
    )
