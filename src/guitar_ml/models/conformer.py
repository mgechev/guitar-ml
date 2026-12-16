"""Macaron-style Conformer encoder combining local depthwise convolutions and self-attention."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn

from guitar_ml.models.encoder import SinusoidalPositionalEncoding


@dataclass(frozen=True)
class ConformerConfig:
    """Hyperparameters for the v2 HCQT ResNet-Conformer architecture."""

    d_model: int = 192
    num_heads: int = 6
    num_layers: int = 4
    ffn_expansion: int = 2
    conv_kernel_size: int = 15  # 300 ms local attack/decay window at 50 Hz
    dropout: float = 0.15
    max_seq_len: int = 1024


class _FeedForwardModule(nn.Module):
    """Half-step Macaron feed-forward block with SiLU activation."""

    def __init__(self, d_model: int, expansion: int, dropout: float) -> None:
        super().__init__()
        hidden = d_model * expansion
        self._net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self._net(x)


class _ConformerConvModule(nn.Module):
    """Depthwise separable temporal convolution capturing pick attack and string decay."""

    def __init__(self, d_model: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self._norm = nn.LayerNorm(d_model)
        self._pointwise_in = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self._depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
            bias=False,
        )
        self._batch_norm = nn.BatchNorm1d(d_model)
        self._activation = nn.SiLU()
        self._pointwise_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self._dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = self._norm(x).transpose(1, 2)  # [B, D, T]
        h = nn.functional.glu(self._pointwise_in(h), dim=1)
        h = self._activation(self._batch_norm(self._depthwise(h)))
        h = self._dropout(self._pointwise_out(h))
        return h.transpose(1, 2)


class ConformerBlock(nn.Module):
    """Single Macaron Conformer block: 0.5*FFN -> MHSA -> DepthwiseConv -> 0.5*FFN -> LN."""

    def __init__(self, config: ConformerConfig) -> None:
        super().__init__()
        self._ffn1 = _FeedForwardModule(config.d_model, config.ffn_expansion, config.dropout)
        self._attn_norm = nn.LayerNorm(config.d_model)
        self._attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self._attn_dropout = nn.Dropout(config.dropout)
        self._conv = _ConformerConvModule(
            config.d_model, config.conv_kernel_size, config.dropout
        )
        self._ffn2 = _FeedForwardModule(config.d_model, config.ffn_expansion, config.dropout)
        self._final_norm = nn.LayerNorm(config.d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Transform [B, T, D] sequence through Macaron Conformer layers."""
        x = x + 0.5 * self._ffn1(x)
        normed = self._attn_norm(x)
        attn_out, _ = self._attn(normed, normed, normed, need_weights=False)
        x = x + self._attn_dropout(attn_out)
        x = x + self._conv(x)
        x = x + 0.5 * self._ffn2(x)
        return self._final_norm(x)


class GuitarConformerEncoder(nn.Module):
    """Stack of Conformer blocks with sinusoidal positional encoding."""

    def __init__(self, config: ConformerConfig) -> None:
        super().__init__()
        self._pos = SinusoidalPositionalEncoding(
            d_model=config.d_model,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
        )
        self._blocks = nn.ModuleList(
            [ConformerBlock(config) for _ in range(config.num_layers)]
        )

    def forward(self, frame_embeddings: Tensor) -> Tensor:
        """Contextualize [B, T, D] frame embeddings via Conformer blocks."""
        x = self._pos(frame_embeddings)
        for block in self._blocks:
            x = block(x)
        return x
