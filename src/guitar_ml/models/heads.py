"""Stage 2 frame-level classification head and Stage 3 cross-attention decoder."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from guitar_ml.config import (
    ModelConfig,
    NUM_FRET_CLASSES,
    NUM_STRINGS,
    PAD_TOKEN_ID,
    TAB_VOCAB_SIZE,
)
from guitar_ml.models.encoder import SinusoidalPositionalEncoding


class FrameTabHead(nn.Module):
    """Stage 2 head predicting 6 independent string-fret distributions per frame."""

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self._head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, NUM_STRINGS * NUM_FRET_CLASSES),
        )

    def forward(self, encoded_frames: Tensor) -> Tensor:
        """Map [B, T, D] encoder outputs to [B, T, 6, 21] fret logits."""
        batch_size, num_frames, _ = encoded_frames.shape
        raw_logits = self._head(encoded_frames)
        return raw_logits.view(batch_size, num_frames, NUM_STRINGS, NUM_FRET_CLASSES)


class CrossAttentionTabDecoder(nn.Module):
    """Stage 3 autoregressive Transformer decoder with cross-attention over audio."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self._token_embedding = nn.Embedding(
            TAB_VOCAB_SIZE, config.d_model, padding_idx=PAD_TOKEN_ID
        )
        self._pos_encoding = SinusoidalPositionalEncoding(
            d_model=config.d_model,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
        )
        layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self._decoder = nn.TransformerDecoder(
            layer,
            num_layers=config.num_decoder_layers,
            norm=nn.LayerNorm(config.d_model),
        )
        self._output_proj = nn.Linear(config.d_model, TAB_VOCAB_SIZE)

    def forward(self, target_tokens: Tensor, encoder_memory: Tensor) -> Tensor:
        """Decode [B, L] target tokens attending to [B, T, D] encoder memory."""
        seq_len = target_tokens.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len, device=target_tokens.device, dtype=torch.bool
        )
        padding_mask = target_tokens == PAD_TOKEN_ID
        embedded = self._pos_encoding(self._token_embedding(target_tokens))
        decoded = self._decoder(
            tgt=embedded,
            memory=encoder_memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask,
        )
        return self._output_proj(decoded)
