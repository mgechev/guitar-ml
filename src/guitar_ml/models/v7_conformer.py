"""Chunked Causal RoPE Conformer encoder for low-latency live & offline guitar transcription."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class V7ConformerConfig:
    """Hyperparameters for the v7 Chunked Causal RoPE Conformer."""

    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 6
    ffn_mult: int = 4
    conv_kernel_size: int = 15
    dropout: float = 0.18
    chunk_size: int = 4  # 80 ms per streaming chunk at 50 Hz
    lookahead_frames: int = 4  # 80 ms right lookahead (~120 ms total algorithmic latency)
    max_past_frames: int = 160  # 3.2 s causal history window


def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Compute cosine and sine Rotary Position Embedding tables [1, 1, T, head_dim//2]."""
    half = head_dim // 2
    inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # [T, half]
    return angles.cos().to(dtype)[None, None, :, :], angles.sin().to(dtype)[None, None, :, :]


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary position embeddings to [B, H, T, D] tensor."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def build_chunked_lookahead_mask(
    seq_len: int,
    chunk_size: int,
    lookahead: int,
    max_past: int,
    device: torch.device,
) -> Tensor:
    """Build boolean attention mask [T, T] where True means ALLOWED to attend.

    Frame `i` in chunk `c = i // chunk_size` attends to frames `j` satisfying:
      `i - max_past <= j < (c + 1) * chunk_size + lookahead`.
    """
    idx = torch.arange(seq_len, device=device)
    chunk_end = ((idx // chunk_size) + 1) * chunk_size + lookahead
    j = idx.unsqueeze(0)
    i = idx.unsqueeze(1)
    return (j < chunk_end.unsqueeze(1)) & (j >= (i - max_past))


class _RoPEChunkedAttention(nn.Module):
    """Multi-head self-attention with RoPE and chunked bounded-lookahead masking."""

    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must divide by num_heads ({num_heads}).")
        self._heads = num_heads
        self._head_dim = d_model // num_heads
        self._qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self._out = nn.Linear(d_model, d_model)
        self._drop_p = dropout

    def forward(self, x: Tensor, attn_mask: Tensor | None) -> Tensor:
        b, t, d = x.shape
        qkv = self._qkv(x).view(b, t, 3, self._heads, self._head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        cos, sin = _build_rope_cache(t, self._head_dim, x.device, x.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        drop_p = self._drop_p if self.training else 0.0
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        return self._out(ctx.transpose(1, 2).reshape(b, t, d))


class _CausalConformerConv(nn.Module):
    """Causal depthwise-separable Conformer convolution with GroupNorm (zero future leakage)."""

    def __init__(self, d_model: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self._left_pad = kernel_size - 1
        self._norm = nn.LayerNorm(d_model)
        self._pw1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self._dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model)
        self._gn = nn.GroupNorm(8, d_model)
        self._pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self._drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = self._norm(x).transpose(1, 2)  # [B, D, T]
        h = F.glu(self._pw1(h), dim=1)
        h = F.pad(h, (self._left_pad, 0))
        h = F.silu(self._gn(self._dw(h)))
        h = self._drop(self._pw2(h)).transpose(1, 2)
        return h


class _FeedForward(nn.Module):
    """Pre-LN Swish/GELU macaron feed-forward block."""

    def __init__(self, d_model: int, mult: int, dropout: float) -> None:
        super().__init__()
        hidden = d_model * mult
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


class _StreamingConformerBlock(nn.Module):
    """Macaron Conformer layer: 0.5*FFN -> RoPE Chunked MHSA -> Causal Conv -> 0.5*FFN -> LN."""

    def __init__(self, cfg: V7ConformerConfig) -> None:
        super().__init__()
        self._ff1 = _FeedForward(cfg.d_model, cfg.ffn_mult, cfg.dropout)
        self._attn_norm = nn.LayerNorm(cfg.d_model)
        self._attn = _RoPEChunkedAttention(cfg.d_model, cfg.num_heads, cfg.dropout)
        self._attn_drop = nn.Dropout(cfg.dropout)
        self._conv = _CausalConformerConv(cfg.d_model, cfg.conv_kernel_size, cfg.dropout)
        self._ff2 = _FeedForward(cfg.d_model, cfg.ffn_mult, cfg.dropout)
        self._out_norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x: Tensor, attn_mask: Tensor | None) -> Tensor:
        x = x + 0.5 * self._ff1(x)
        x = x + self._attn_drop(self._attn(self._attn_norm(x), attn_mask))
        x = x + self._conv(x)
        x = x + 0.5 * self._ff2(x)
        return self._out_norm(x)


class StreamingRoPEConformer(nn.Module):
    """6-layer Chunked Causal RoPE Conformer with identical offline and live receptive fields."""

    def __init__(self, cfg: V7ConformerConfig) -> None:
        super().__init__()
        self._cfg = cfg
        self._layers = nn.ModuleList([_StreamingConformerBlock(cfg) for _ in range(cfg.num_layers)])

    def forward(self, x: Tensor, causal_chunked: bool = True) -> Tensor:
        """Encode [B, T, D] with bounded chunked lookahead (live-exact) or full context."""
        attn_mask: Tensor | None = None
        if causal_chunked:
            attn_mask = build_chunked_lookahead_mask(
                x.size(1),
                self._cfg.chunk_size,
                self._cfg.lookahead_frames,
                self._cfg.max_past_frames,
                x.device,
            )
        h = x
        for layer in self._layers:
            h = layer(h, attn_mask)
        return h
