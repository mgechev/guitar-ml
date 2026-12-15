"""Pluggable audio front-ends converting raw features into [B, T, D] frame embeddings."""

from __future__ import annotations

from typing import Protocol

import torch
from torch import Tensor, nn

CNN_CHANNELS: tuple[int, int, int] = (32, 64, 64)
FREQ_POOL_FACTOR: int = 2


class AudioFrontEnd(Protocol):
    """Contract for any front-end producing frame-aligned [B, T, d_model] embeddings."""

    def __call__(self, features: Tensor) -> Tensor:
        """Transform input features of shape [B, T, F] into [B, T, d_model]."""


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
        nn.MaxPool2d(kernel_size=(1, FREQ_POOL_FACTOR)),
    )


class CqtCnnFrontEnd(nn.Module):
    """2D CNN front-end that extracts harmonic and string-timbre features from CQT frames."""

    def __init__(self, num_freq_bins: int, d_model: int, dropout: float) -> None:
        super().__init__()
        pool_divisor = FREQ_POOL_FACTOR ** len(CNN_CHANNELS)
        if num_freq_bins % pool_divisor != 0:
            raise ValueError(
                f"num_freq_bins ({num_freq_bins}) must be divisible by {pool_divisor}."
            )

        c1, c2, c3 = CNN_CHANNELS
        self._conv_stack = nn.Sequential(
            _conv_block(1, c1),
            _conv_block(c1, c2),
            _conv_block(c2, c3),
        )
        reduced_freq = num_freq_bins // pool_divisor
        self._projection = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(c3 * reduced_freq, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, features: Tensor) -> Tensor:
        """Encode CQT spectrogram [B, T, F] into frame embeddings [B, T, d_model]."""
        conv_input = features.unsqueeze(1)
        encoded = self._conv_stack(conv_input)  # [B, C, T, F']
        batch_size, channels, num_frames, reduced_freq = encoded.shape
        flattened = encoded.permute(0, 2, 1, 3).reshape(
            batch_size, num_frames, channels * reduced_freq
        )
        return self._projection(flattened)


class PrecomputedEmbeddingFrontEnd(nn.Module):
    """Projection front-end for pretrained neural codecs such as SpectroStream."""

    def __init__(self, embedding_dim: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self._projection = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, features: Tensor) -> Tensor:
        """Project codec frame latents [B, T, E] into [B, T, d_model]."""
        return self._projection(features)


class HybridFrontEnd(nn.Module):
    """Fuses CQT-CNN pitch features with pretrained SpectroStream timbre latents."""

    def __init__(
        self,
        num_freq_bins: int,
        embedding_dim: int,
        d_model: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self._cqt_bins = num_freq_bins
        self._cqt_branch = CqtCnnFrontEnd(num_freq_bins, d_model, dropout)
        self._codec_branch = PrecomputedEmbeddingFrontEnd(embedding_dim, d_model, dropout)
        self._fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )

    def forward(self, features: Tensor) -> Tensor:
        """Fuse concatenated [B, T, F + E] features into [B, T, d_model]."""
        cqt_part = features[:, :, : self._cqt_bins]
        codec_part = features[:, :, self._cqt_bins :]
        cqt_emb = self._cqt_branch(cqt_part)
        codec_emb = self._codec_branch(codec_part)
        fused = self._fusion(torch.cat([cqt_emb, codec_emb], dim=-1))
        return fused + cqt_emb
