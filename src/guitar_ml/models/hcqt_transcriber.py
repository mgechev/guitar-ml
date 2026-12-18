"""v2 HCQT ResNet-Conformer with Onsets-and-Frames dual head."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from guitar_ml.config import NUM_FRET_CLASSES, NUM_STRINGS
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.models.conformer import ConformerConfig, GuitarConformerEncoder
from guitar_ml.models.frontends import PrecomputedEmbeddingFrontEnd

RESNET_CHANNELS: tuple[int, int, int] = (48, 64, 96)
FREQ_POOL_FACTOR: int = 2


@dataclass(frozen=True)
class OnsetsAndFramesOutput:
    """Dual-head output with per-string pick onset logits and onset-conditioned fret logits."""

    frame_logits: Tensor  # [B, T, 6, 21]
    onset_logits: Tensor  # [B, T, 6]


class _ResidualConv2dBlock(nn.Module):
    """2D residual block preserving time resolution while downsampling frequency by 2x."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self._conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self._bn1 = nn.BatchNorm2d(out_channels)
        self._conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self._bn2 = nn.BatchNorm2d(out_channels)
        self._skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )
        self._act = nn.GELU()
        self._pool = nn.MaxPool2d(kernel_size=(1, FREQ_POOL_FACTOR))

    def forward(self, x: Tensor) -> Tensor:
        residual = self._skip(x)
        h = self._act(self._bn1(self._conv1(x)))
        h = self._bn2(self._conv2(h))
        return self._pool(self._act(h + residual))


class HcqtResNetFrontEnd(nn.Module):
    """2D ResNet encoding 6-harmonic CQT [B, T, H, F] into [B, T, d_model]."""

    def __init__(
        self,
        hcqt_config: HcqtConfig,
        d_model: int,
        dropout: float,
        resnet_channels: tuple[int, int, int] = RESNET_CHANNELS,
    ) -> None:
        super().__init__()
        divisor = FREQ_POOL_FACTOR ** len(resnet_channels)
        if hcqt_config.num_freq_bins % divisor != 0:
            raise ValueError(
                f"HCQT num_freq_bins ({hcqt_config.num_freq_bins}) must divide by {divisor}."
            )

        c1, c2, c3 = resnet_channels
        self._stem = nn.Sequential(
            nn.Conv2d(hcqt_config.num_harmonics, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self._stages = nn.Sequential(
            _ResidualConv2dBlock(32, c1),
            _ResidualConv2dBlock(c1, c2),
            _ResidualConv2dBlock(c2, c3),
        )
        reduced_freq = hcqt_config.num_freq_bins // divisor
        self._proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(c3 * reduced_freq, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, hcqt: Tensor) -> Tensor:
        """Encode [B, T, H, F] HCQT tensor into [B, T, d_model] embeddings."""
        x = hcqt.permute(0, 2, 1, 3)  # [B, H, T, F]
        encoded = self._stages(self._stem(x))  # [B, C, T, F']
        batch_size, channels, num_frames, reduced_freq = encoded.shape
        flat = encoded.permute(0, 2, 1, 3).reshape(
            batch_size, num_frames, channels * reduced_freq
        )
        return self._proj(flat)


class OnsetsAndFramesTabHead(nn.Module):
    """Dual head predicting per-string pick onsets and onset-conditioned fret classes."""

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self._onset_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, NUM_STRINGS),
        )
        self._frame_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model + NUM_STRINGS, NUM_STRINGS * NUM_FRET_CLASSES),
        )

    def forward(self, encoded: Tensor) -> OnsetsAndFramesOutput:
        """Predict [B, T, 6] onset logits and [B, T, 6, 21] frame fret logits."""
        onset_logits = self._onset_head(encoded)
        onset_probs = torch.sigmoid(onset_logits)
        conditioned = torch.cat([encoded, onset_probs], dim=-1)
        batch_size, num_frames, _ = encoded.shape
        frame_logits = self._frame_head(conditioned).view(
            batch_size, num_frames, NUM_STRINGS, NUM_FRET_CLASSES
        )
        return OnsetsAndFramesOutput(frame_logits=frame_logits, onset_logits=onset_logits)


class HcqtConformerTranscriber(nn.Module):
    """v2 Transcriber: HCQT ResNet (+ optional BasicPitch) -> Conformer -> Onsets & Frames."""

    def __init__(
        self,
        hcqt_config: HcqtConfig,
        conformer_config: ConformerConfig,
        aux_pitch_dim: int = 0,
    ) -> None:
        super().__init__()
        self._hcqt_net = HcqtResNetFrontEnd(
            hcqt_config, conformer_config.d_model, conformer_config.dropout
        )
        self._aux_net = (
            PrecomputedEmbeddingFrontEnd(
                aux_pitch_dim, conformer_config.d_model, conformer_config.dropout
            )
            if aux_pitch_dim > 0
            else None
        )
        self._fusion = (
            nn.Sequential(
                nn.Linear(conformer_config.d_model * 2, conformer_config.d_model),
                nn.GELU(),
                nn.Dropout(conformer_config.dropout),
                nn.LayerNorm(conformer_config.d_model),
            )
            if aux_pitch_dim > 0
            else None
        )
        self._encoder = GuitarConformerEncoder(conformer_config)
        self._head = OnsetsAndFramesTabHead(
            conformer_config.d_model, conformer_config.dropout
        )

    def encode(
        self,
        hcqt: Tensor,
        aux_pitch: Tensor | None = None,
    ) -> Tensor:
        """Encode [B, T, H, F] HCQT + optional Basic Pitch into [B, T, d_model] features."""
        emb = self._hcqt_net(hcqt)
        if self._aux_net is not None and self._fusion is not None and aux_pitch is not None:
            aux_emb = self._aux_net(aux_pitch)
            emb = self._fusion(torch.cat([emb, aux_emb], dim=-1)) + emb
        return self._encoder(emb)

    def decode_head(self, contextual: Tensor) -> OnsetsAndFramesOutput:
        """Run the Onsets-and-Frames dual head on [B, T, d_model] Conformer features."""
        return self._head(contextual)

    def forward(
        self,
        hcqt: Tensor,
        aux_pitch: Tensor | None = None,
    ) -> OnsetsAndFramesOutput:
        """Run forward pass on [B, T, H, F] HCQT and optional [B, T, E] Basic Pitch features."""
        return self.decode_head(self.encode(hcqt, aux_pitch))
