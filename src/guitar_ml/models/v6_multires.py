"""v6 Dual-Resolution (6-Harmonic CQT + 20 ms Log-Mel) ResNet-Conformer Transcriber."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.hcqt_transcriber import RESNET_CHANNELS
from guitar_ml.models.v3_transcriber import FactorizedOnsetsOffsetsTranscriber, V3Output


class ShortWindowLogMelFrontEnd(nn.Module):
    """Lightweight 2D Conv branch encoding [B, T, 64] 20 ms Log-Mel -> [B, T, d_model]."""

    def __init__(self, n_mels: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self._conv = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(1, 2)),  # 64 -> 32
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(1, 2)),  # 32 -> 16
        )
        self._proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(48 * (n_mels // 4), d_model),
            nn.LayerNorm(d_model),
        )
        # Learnable residual gate initialized small so warm-started HCQT backbone stays stable
        self._mel_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(self, logmel: Tensor) -> Tensor:
        """Encode [B, T, 64] Log-Mel into gated [B, T, d_model] temporal-attack features."""
        x = logmel.unsqueeze(1)  # [B, 1, T, 64]
        h = self._conv(x)  # [B, 48, T, 16]
        b, c, t, f = h.shape
        flat = h.permute(0, 2, 1, 3).reshape(b, t, c * f)
        return self._mel_gate * self._proj(flat)


class DualResGuitarTranscriber(FactorizedOnsetsOffsetsTranscriber):
    """v6 Dual-Resolution transcriber fusing 6-Harmonic CQT + 20 ms Log-Mel + Basic Pitch."""

    def __init__(
        self,
        hcqt_config: HcqtConfig,
        conformer_config: ConformerConfig,
        aux_pitch_dim: int = BASIC_PITCH_FEATURE_DIM,
        resnet_channels: tuple[int, int, int] = RESNET_CHANNELS,
        logmel_config: LogMelConfig = LogMelConfig(),
    ) -> None:
        super().__init__(
            hcqt_config=hcqt_config,
            conformer_config=conformer_config,
            aux_pitch_dim=aux_pitch_dim,
            resnet_channels=resnet_channels,
        )
        self._mel_net = ShortWindowLogMelFrontEnd(
            n_mels=logmel_config.n_mels,
            d_model=conformer_config.d_model,
            dropout=conformer_config.dropout,
        )

    def encode_dual(
        self,
        hcqt: Tensor,
        aux_pitch: Tensor | None = None,
        logmel: Tensor | None = None,
    ) -> Tensor:
        """Encode HCQT + optional 20 ms Log-Mel + optional Basic Pitch into [B, T, d_model]."""
        emb = self._hcqt_net(hcqt)
        if logmel is not None:
            emb = emb + self._mel_net(logmel)
        if self._aux_net is not None and self._fusion is not None and aux_pitch is not None:
            aux_emb = self._aux_net(aux_pitch)
            emb = self._fusion(torch.cat([emb, aux_emb], dim=-1)) + emb
        return self._encoder(emb)

    def forward(
        self,
        hcqt: Tensor,
        aux_pitch: Tensor | None = None,
        logmel: Tensor | None = None,
    ) -> V3Output:
        """Run forward pass with HCQT, Basic Pitch, and optional 20 ms Log-Mel features."""
        return self.decode_head(self.encode_dual(hcqt, aux_pitch, logmel))
