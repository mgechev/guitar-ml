"""v9 True 2D Harmonic-Axial Time-Frequency Transcriber.

Directly targets the measured v8 bottlenecks:
  1. Delta-HCQT (`hcqt[t] - hcqt[t-1]`, 100% causal) separates crisp attacks from ringing tails.
  2. 2D Harmonic-Axial Stack over all 48 semitones:
     - Explicit Harmonic-Shift Mixer (`-12, -7, 0, +7, +12, +19, +24`) kills octave/5th FPs.
     - 48-semitone Frequency Self-Attention disambiguates dense polyphonic chords.
     - Per-Semitone Multi-Scale Dilated Temporal Conv (`d=1,3,9`) + Causal Per-Semitone GRU
       gives every single pitch its own dedicated sustain-tail memory trajectory.
  3. 6-layer RoPE Conformer (d=320) + causal ToneFiLM models 6-string fretboard ergonomics.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.models.frontends import PrecomputedEmbeddingFrontEnd
from guitar_ml.models.v7_conformer import StreamingRoPEConformer, V7ConformerConfig
from guitar_ml.models.v7_streaming import (
    NUM_SEMITONE_BINS,
    ToneFiLM,
    V7FactorizedHead,
    V7Output,
    _GroupNormResBlock2d,
)
from guitar_ml.models.v8_hybrid import _compute_inline_tone_summary

HARMONIC_SEMITONE_SHIFTS: tuple[int, ...] = (-12, -7, 0, 7, 12, 19, 24)
MAX_NEG_SHIFT: int = 12
MAX_POS_SHIFT: int = 24


def _compute_causal_delta(hcqt: Tensor) -> Tensor:
    """Compute causal first-order temporal derivative `hcqt[t] - hcqt[t-1]` (zero at t=0)."""
    delta = torch.zeros_like(hcqt)
    if hcqt.size(1) > 1:
        delta[:, 1:] = hcqt[:, 1:] - hcqt[:, :-1]
    return delta


class _HarmonicShiftMixer(nn.Module):
    """Gather harmonic-related semitones (-12, -7, 0, +7, +12, +19, +24) to suppress overtone FPs."""

    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self._norm = nn.LayerNorm(channels)
        self._proj = nn.Sequential(
            nn.Linear(channels * len(HARMONIC_SEMITONE_SHIFTS), channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Mix harmonically related semitone bins on `[B, T, 48, C]`."""
        h = self._norm(x)
        padded = F.pad(h, (0, 0, MAX_NEG_SHIFT, MAX_POS_SHIFT))
        gathered = [
            padded[:, :, MAX_NEG_SHIFT + s : MAX_NEG_SHIFT + s + NUM_SEMITONE_BINS, :]
            for s in HARMONIC_SEMITONE_SHIFTS
        ]
        return x + self._proj(torch.cat(gathered, dim=-1))


class _FrequencySelfAttention(nn.Module):
    """Multi-head self-attention across the 48 semitone bins at each time frame."""

    def __init__(self, channels: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self._num_heads = num_heads
        self._head_dim = channels // num_heads
        self._norm = nn.LayerNorm(channels)
        self._qkv = nn.Linear(channels, channels * 3, bias=False)
        self._out = nn.Linear(channels, channels)
        self._drop = nn.Dropout(dropout)
        self._attn_drop = dropout

    def forward(self, x: Tensor) -> Tensor:
        b, t, f, c = x.shape
        h = self._norm(x).reshape(b * t, f, c)
        q, k, v = self._qkv(h).chunk(3, dim=-1)
        q = q.view(b * t, f, self._num_heads, self._head_dim).transpose(1, 2)
        k = k.view(b * t, f, self._num_heads, self._head_dim).transpose(1, 2)
        v = v.view(b * t, f, self._num_heads, self._head_dim).transpose(1, 2)
        dp = self._attn_drop if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=dp)
        out = attn.transpose(1, 2).reshape(b, t, f, c)
        return x + self._drop(self._out(out))


class _PerSemitoneTemporalConv(nn.Module):
    """Dual-mode (strictly causal / full) dilated depthwise temporal conv per semitone bin."""

    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self._kernel = 7
        self._dilation = dilation
        self._norm = nn.LayerNorm(channels)
        self._pw_in = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self._dw = nn.Conv1d(channels, channels, kernel_size=self._kernel, dilation=dilation, groups=channels)
        self._post_norm = nn.LayerNorm(channels)
        self._pw_out = nn.Conv1d(channels, channels, kernel_size=1)
        self._drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, causal_chunked: bool = False) -> Tensor:
        b, t, f, c = x.shape
        h = self._norm(x).permute(0, 2, 3, 1).reshape(b * f, c, t)  # [B*48, C, T]
        h = F.glu(self._pw_in(h), dim=1)
        span = (self._kernel - 1) * self._dilation
        left, right = (span, 0) if causal_chunked else (span // 2, span - span // 2)
        h = self._dw(F.pad(h, (left, right)))
        # Channel-only LayerNorm preserves strict causality (zero cross-time statistics leakage)
        h = F.silu(self._post_norm(h.transpose(1, 2)).transpose(1, 2))
        h = self._drop(self._pw_out(h))
        return x + h.view(b, f, c, t).permute(0, 3, 1, 2)


class _HarmonicAxialBlock(nn.Module):
    """One 2D Harmonic-Axial block: Harmonic-Shift -> Freq Self-Attn -> Per-Semitone Temporal Conv."""

    def __init__(self, channels: int, num_heads: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self._harm = _HarmonicShiftMixer(channels, dropout)
        self._freq_attn = _FrequencySelfAttention(channels, num_heads, dropout)
        self._temp_conv = _PerSemitoneTemporalConv(channels, dilation, dropout)

    def forward(self, x: Tensor, causal_chunked: bool = False) -> Tensor:
        x = self._harm(x)
        x = self._freq_attn(x)
        return self._temp_conv(x, causal_chunked=causal_chunked)


class _AxialSemitoneFrontEnd(nn.Module):
    """HCQT+Delta-HCQT -> 48-semitone stem -> 3x Harmonic-Axial blocks -> Causal Per-Semitone GRU."""

    def __init__(
        self,
        num_harmonics: int,
        n_mels: int,
        d_model: int,
        axial_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        c_fine, c_semi = 64, 80
        self._stem = nn.Sequential(
            nn.Conv2d(num_harmonics * 2, c_fine, kernel_size=(3, 3), padding=(1, 1), bias=False),
            nn.GroupNorm(8, c_fine),
            nn.GELU(),
        )
        self._res_fine = _GroupNormResBlock2d(c_fine, c_fine, k_t=1, k_f=3)
        self._to_semitone = nn.Sequential(
            nn.Conv2d(c_fine, c_semi, kernel_size=(1, 3), stride=(1, 3), bias=False),
            nn.GroupNorm(8, c_semi),
            nn.GELU(),
        )
        self._res_semi = _GroupNormResBlock2d(c_semi, c_semi, k_t=1, k_f=3)
        self._in_proj = nn.Sequential(
            nn.Linear(c_semi + 2, axial_dim),
            nn.LayerNorm(axial_dim),
            nn.GELU(),
        )
        self._axial_blocks = nn.ModuleList(
            [_HarmonicAxialBlock(axial_dim, num_heads=4, dilation=d, dropout=dropout) for d in (1, 3, 9, 27)]
        )
        # 4 dilated per-semitone scales (d=1,3,9,27 -> 241 frames = 4.82s sustain memory, 100% parallel!)
        self._sustain_norm = nn.LayerNorm(axial_dim)

        self._frame_compress = nn.Sequential(nn.Linear(axial_dim, 16), nn.GELU())
        self._frame_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(NUM_SEMITONE_BINS * 16, d_model),
            nn.LayerNorm(d_model),
        )
        self._mel_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=(1, 1), bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(1, 2)),
            nn.Conv2d(32, 64, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(1, 2)),
        )
        self._mel_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(64 * (n_mels // 4), d_model),
            nn.LayerNorm(d_model),
        )
        self._mel_gate = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(
        self,
        hcqt: Tensor,
        aux_pitch: Tensor,
        logmel: Tensor,
        causal_chunked: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return `(frame_emb [B, T, d_model], per_pitch [B, T, 48, axial_dim])`."""
        delta = _compute_causal_delta(hcqt)
        x = torch.cat([hcqt, delta], dim=2).permute(0, 2, 1, 3)  # [B, 12, T, 144]
        h = self._res_fine(self._stem(x))
        h = self._res_semi(self._to_semitone(h))  # [B, 80, T, 48]
        b, _, t, f = h.shape
        bp_notes = aux_pitch[:, :, :NUM_SEMITONE_BINS].unsqueeze(-1)
        bp_onsets = aux_pitch[:, :, 49 : 49 + NUM_SEMITONE_BINS].unsqueeze(-1)
        feat = self._in_proj(torch.cat([h.permute(0, 2, 3, 1), bp_notes, bp_onsets], dim=-1))

        for blk in self._axial_blocks:
            feat = blk(feat, causal_chunked=causal_chunked)
        per_pitch = self._sustain_norm(feat)

        frame_h = self._frame_compress(per_pitch).reshape(b, t, f * 16)
        emb = self._frame_proj(frame_h)
        m = self._mel_conv(logmel.unsqueeze(1)).permute(0, 2, 1, 3).reshape(b, t, -1)
        emb = emb + self._mel_gate * self._mel_proj(m)
        return emb, per_pitch


class V9AxialHarmonicTranscriber(nn.Module):
    """v9 True 2D Harmonic-Axial Time-Frequency + RoPE Conformer Guitar Tab Transcriber."""

    def __init__(
        self,
        hcqt_cfg: HcqtConfig = HcqtConfig(),
        mel_cfg: LogMelConfig = LogMelConfig(),
        conf_cfg: V7ConformerConfig = V7ConformerConfig(
            d_model=320, num_heads=8, num_layers=6, dropout=0.22, chunk_size=4, lookahead_frames=10
        ),
        aux_pitch_dim: int = BASIC_PITCH_FEATURE_DIM,
        axial_dim: int = 64,
    ) -> None:
        super().__init__()
        self._axial_dim = axial_dim
        self._frontend = _AxialSemitoneFrontEnd(
            num_harmonics=len(hcqt_cfg.harmonics),
            n_mels=mel_cfg.n_mels,
            d_model=conf_cfg.d_model,
            axial_dim=axial_dim,
            dropout=conf_cfg.dropout,
        )
        self._aux_net = PrecomputedEmbeddingFrontEnd(aux_pitch_dim, conf_cfg.d_model, conf_cfg.dropout)
        self._aux_fusion = nn.Sequential(
            nn.Linear(conf_cfg.d_model * 2, conf_cfg.d_model),
            nn.GELU(),
            nn.Dropout(conf_cfg.dropout),
            nn.LayerNorm(conf_cfg.d_model),
        )
        self._aux_gate = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self._encoder = StreamingRoPEConformer(conf_cfg)
        self._tone_film = ToneFiLM(16, conf_cfg.d_model)
        self._head = V7FactorizedHead(conf_cfg.d_model, axial_dim + 2, conf_cfg.dropout)

    def forward(
        self,
        hcqt: Tensor,
        aux_pitch: Tensor,
        logmel: Tensor,
        causal_chunked: bool = False,
    ) -> V7Output:
        """Predict tabs, onsets, offsets, and 49 pitches from HCQT + BasicPitch + 20 ms Log-Mel."""
        emb, per_pitch = self._frontend(hcqt, aux_pitch, logmel, causal_chunked=causal_chunked)
        aux_emb = self._aux_net(aux_pitch)
        emb = emb + self._aux_gate * self._aux_fusion(torch.cat([emb, aux_emb], dim=-1))

        encoded = self._encoder(emb, causal_chunked=causal_chunked)
        tone = _compute_inline_tone_summary(hcqt, logmel)
        conditioned = self._tone_film(encoded, tone)

        bp_notes = aux_pitch[:, :, :NUM_SEMITONE_BINS].unsqueeze(-1)
        bp_onsets = aux_pitch[:, :, 49 : 49 + NUM_SEMITONE_BINS].unsqueeze(-1)
        fused_per_pitch = torch.cat([per_pitch, bp_notes, bp_onsets], dim=-1)
        return self._head(conditioned, fused_per_pitch)
