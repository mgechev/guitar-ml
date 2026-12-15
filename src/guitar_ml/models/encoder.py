"""Positional encoding and Transformer encoder for temporal guitar context."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from guitar_ml.config import ModelConfig


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding added to [B, T, D] sequences."""

    def __init__(self, d_model: int, max_seq_len: int, dropout: float) -> None:
        super().__init__()
        self._dropout = nn.Dropout(dropout)
        pe = _build_sinusoidal_table(d_model, max_seq_len)
        self.register_buffer("_pe", pe, persistent=False)

    def forward(self, sequence: Tensor) -> Tensor:
        """Add positional encodings to a [B, T, D] tensor."""
        seq_len = sequence.size(1)
        if seq_len > self._pe.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self._pe.size(1)}."
            )
        return self._dropout(sequence + self._pe[:, :seq_len, :])


def _build_sinusoidal_table(d_model: int, max_seq_len: int) -> Tensor:
    positions = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    table = torch.zeros(1, max_seq_len, d_model, dtype=torch.float32)
    table[0, :, 0::2] = torch.sin(positions * div_term)
    table[0, :, 1::2] = torch.cos(positions * div_term)
    return table


class GuitarTransformerEncoder(nn.Module):
    """Multi-layer Pre-LN Transformer encoder modeling chords and hand position."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self._pos_encoding = SinusoidalPositionalEncoding(
            d_model=config.d_model,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self._encoder = nn.TransformerEncoder(
            layer,
            num_layers=config.num_encoder_layers,
            norm=nn.LayerNorm(config.d_model),
            enable_nested_tensor=False,
        )

    def forward(self, frame_embeddings: Tensor) -> Tensor:
        """Contextualize [B, T, D] frame embeddings via self-attention."""
        positioned = self._pos_encoding(frame_embeddings)
        return self._encoder(positioned)
