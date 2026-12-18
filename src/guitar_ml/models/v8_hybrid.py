"""v8 Hybrid Semitone-Axial Transcriber: Log-HCQT + 20 ms Log-Mel + BasicPitch + RoPE Conformer."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.data.v7_features import V7FeatureConfig
from guitar_ml.models.frontends import PrecomputedEmbeddingFrontEnd
from guitar_ml.models.v7_conformer import StreamingRoPEConformer, V7ConformerConfig
from guitar_ml.models.v7_streaming import (
    NUM_SEMITONE_BINS,
    SemitoneAxialFrontEnd,
    ToneFiLM,
    V7FactorizedHead,
    V7Output,
)


def _compute_inline_tone_summary(hcqt: Tensor, logmel: Tensor) -> Tensor:
    """Compute differentiable [B, T, 16] window-level spectral/harmonic tone summary for FiLM."""
    # Static band slices match torch.tensor_split(logmel, 6, dim=-1) identically and export cleanly to ONNX
    n_mel = int(logmel.shape[-1])
    base, rem = divmod(n_mel, 6)
    bands: list[Tensor] = []
    pos = 0
    for i in range(6):
        width = base + (1 if i < rem else 0)
        bands.append(logmel[..., pos : pos + width].mean(dim=-1))
        pos += width
    mel_bands = torch.stack(bands, dim=-1)  # [B, T, 6]
    h_means = hcqt.mean(dim=-1)  # [B, T, 6] harmonic brightness profile (0.5x..5x)
    mel_std = logmel.std(dim=-1, keepdim=True)  # [B, T, 1]
    mel_max = logmel.max(dim=-1, keepdim=True).values  # [B, T, 1]
    h_std = hcqt.std(dim=(2, 3), keepdim=False).unsqueeze(-1)  # [B, T, 1]
    h_tilt = (h_means[..., 3:].mean(dim=-1, keepdim=True) - h_means[..., 1:2])  # [B, T, 1]
    raw = torch.cat([mel_bands, h_means, mel_std, mel_max, h_std, h_tilt], dim=-1)  # [B, T, 16]
    # Smooth over time via cumulative mean (100% causal, zero future leakage!)
    t_steps = torch.arange(1, raw.size(1) + 1, device=raw.device, dtype=raw.dtype).view(1, -1, 1)
    return torch.cumsum(raw, dim=1) / t_steps


class V8HybridSemitoneTranscriber(nn.Module):
    """v8 Hybrid: 6-Harmonic Log-HCQT + 20ms Log-Mel + BasicPitch -> 48-Semitone Axial RoPE Conformer."""

    def __init__(
        self,
        hcqt_cfg: HcqtConfig = HcqtConfig(),
        mel_cfg: LogMelConfig = LogMelConfig(),
        conf_cfg: V7ConformerConfig = V7ConformerConfig(
            d_model=288, num_heads=8, num_layers=6, dropout=0.18, chunk_size=4, lookahead_frames=10
        ),
        aux_pitch_dim: int = BASIC_PITCH_FEATURE_DIM,
        conv_channels: tuple[int, int] = (64, 96),
        freq_gru_layers: int = 2,
        freq_gru_hidden: int = 64,
        per_pitch_dim: int = 40,
    ) -> None:
        super().__init__()
        feat_cfg = V7FeatureConfig(
            sample_rate=hcqt_cfg.sample_rate,
            hop_length=hcqt_cfg.hop_length,
            num_freq_bins=hcqt_cfg.num_freq_bins,
            harmonics=hcqt_cfg.harmonics,
            n_mels=mel_cfg.n_mels,
        )
        self._frontend = SemitoneAxialFrontEnd(
            feat_cfg,
            conf_cfg.d_model,
            conf_cfg.dropout,
            per_pitch_dim=per_pitch_dim,
            conv_channels=conv_channels,
            freq_gru_layers=freq_gru_layers,
            freq_gru_hidden=freq_gru_hidden,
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
        # Concatenate semitone-aligned BasicPitch note & onset probs directly onto per_pitch features!
        self._head = V7FactorizedHead(conf_cfg.d_model, per_pitch_dim + 2, conf_cfg.dropout)

    def forward(
        self,
        hcqt: Tensor,
        aux_pitch: Tensor,
        logmel: Tensor,
        causal_chunked: bool = False,
    ) -> V7Output:
        """Predict tabs, onsets, offsets, and 49 pitches from HCQT + BasicPitch + 20 ms Log-Mel."""
        emb, per_pitch = self._frontend(hcqt, logmel)
        aux_emb = self._aux_net(aux_pitch)
        emb = emb + self._aux_gate * self._aux_fusion(torch.cat([emb, aux_emb], dim=-1))

        encoded = self._encoder(emb, causal_chunked=causal_chunked)
        tone = _compute_inline_tone_summary(hcqt, logmel)
        conditioned = self._tone_film(encoded, tone)

        # Fuse semitone-aligned BasicPitch [B, T, 48, 2] directly with local 48-semitone acoustics
        bp_notes = aux_pitch[:, :, :NUM_SEMITONE_BINS].unsqueeze(-1)
        bp_onsets = aux_pitch[:, :, 49 : 49 + NUM_SEMITONE_BINS].unsqueeze(-1)
        fused_per_pitch = torch.cat([per_pitch, bp_notes, bp_onsets], dim=-1)
        return self._head(conditioned, fused_per_pitch)
