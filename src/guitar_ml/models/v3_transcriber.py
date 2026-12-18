"""v3 Factorized Pitch-to-Fretboard Onsets & Offsets HCQT ResNet-Conformer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from guitar_ml.config import (
    MAX_FRET,
    NUM_FRET_CLASSES,
    NUM_STRINGS,
    SILENT_CLASS,
    STANDARD_TUNING_MIDI,
)
from guitar_ml.data.basic_pitch import (
    BASIC_PITCH_FEATURE_DIM,
    GUITAR_MAX_MIDI,
    GUITAR_MIN_MIDI,
    GUITAR_NUM_PITCHES,
)
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.models.conformer import ConformerConfig, GuitarConformerEncoder
from guitar_ml.models.frontends import PrecomputedEmbeddingFrontEnd
from guitar_ml.models.hcqt_transcriber import HcqtResNetFrontEnd, RESNET_CHANNELS

INITIAL_PITCH_GATE_ALPHA: float = 0.5
INITIAL_SILENT_SUPPRESSION_BETA: float = 0.5
V2_WARM_START_PREFIXES: tuple[str, ...] = (
    "_hcqt_net.",
    "_aux_net.",
    "_fusion.",
    "_encoder.",
    "_head._onset_head.",
)


@dataclass(frozen=True)
class V3Output:
    """Factorized v3 model outputs: fret logits, per-string onsets/offsets, and 49 pitches."""

    frame_logits: Tensor  # [B, T, 6, 21]
    onset_logits: Tensor  # [B, T, 6]
    offset_logits: Tensor  # [B, T, 6]
    pitch_logits: Tensor  # [B, T, 49]


def _build_pitch_routing_tables() -> tuple[Tensor, Tensor]:
    """Build [6, 20] MIDI pitch index map and validity mask for standard tuning."""
    num_frets = MAX_FRET + 1
    indices = torch.zeros((NUM_STRINGS, num_frets), dtype=torch.long)
    valid = torch.zeros((NUM_STRINGS, num_frets), dtype=torch.bool)

    for string_idx, open_midi in enumerate(STANDARD_TUNING_MIDI):
        for fret in range(num_frets):
            midi = open_midi + fret
            if GUITAR_MIN_MIDI <= midi <= GUITAR_MAX_MIDI:
                indices[string_idx, fret] = midi - GUITAR_MIN_MIDI
                valid[string_idx, fret] = True

    return indices, valid


class FactorizedPitchFretboardHead(nn.Module):
    """Factorized head predicting 49 pitches, onsets, offsets, and pitch-routed fret logits."""

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self._pitch_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, GUITAR_NUM_PITCHES),
        )
        self._onset_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, NUM_STRINGS),
        )
        self._offset_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, NUM_STRINGS),
        )
        cond_dim = d_model + NUM_STRINGS + NUM_STRINGS + GUITAR_NUM_PITCHES
        self._frame_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(cond_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, NUM_STRINGS * NUM_FRET_CLASSES),
        )
        self._pitch_alpha = nn.Parameter(
            torch.full((NUM_STRINGS,), INITIAL_PITCH_GATE_ALPHA, dtype=torch.float32)
        )
        self._silent_beta = nn.Parameter(
            torch.full((NUM_STRINGS,), INITIAL_SILENT_SUPPRESSION_BETA, dtype=torch.float32)
        )
        pitch_indices, valid_mask = _build_pitch_routing_tables()
        self.register_buffer("_pitch_index_map", pitch_indices, persistent=False)
        self.register_buffer("_pitch_valid_mask", valid_mask, persistent=False)

    def _apply_pitch_routing(self, raw_frame_logits: Tensor, pitch_logits: Tensor) -> Tensor:
        """Couple timbre-invariant pitch logits directly into valid (string, fret) classes."""
        routed_pitch = pitch_logits[:, :, self._pitch_index_map]  # [B, T, 6, 20]
        valid = self._pitch_valid_mask.to(dtype=pitch_logits.dtype)
        alpha = self._pitch_alpha.view(1, 1, NUM_STRINGS, 1)
        active_residual = alpha * routed_pitch * valid

        max_pitch_prob = (torch.sigmoid(routed_pitch) * valid).max(dim=-1).values
        silent_residual = -self._silent_beta.view(1, 1, NUM_STRINGS) * max_pitch_prob

        active_logits = raw_frame_logits[..., :SILENT_CLASS] + active_residual
        silent_logits = raw_frame_logits[..., SILENT_CLASS:] + silent_residual.unsqueeze(-1)
        return torch.cat([active_logits, silent_logits], dim=-1)

    def forward(self, encoded: Tensor) -> V3Output:
        """Predict pitch, onset, offset, and pitch-consistent fretboard logits."""
        pitch_logits = self._pitch_head(encoded)
        onset_logits = self._onset_head(encoded)
        offset_logits = self._offset_head(encoded)

        conditioned = torch.cat(
            [
                encoded,
                torch.sigmoid(onset_logits),
                torch.sigmoid(offset_logits),
                torch.sigmoid(pitch_logits),
            ],
            dim=-1,
        )
        batch_size, num_frames, _ = encoded.shape
        raw_frame_logits = self._frame_head(conditioned).view(
            batch_size, num_frames, NUM_STRINGS, NUM_FRET_CLASSES
        )
        frame_logits = self._apply_pitch_routing(raw_frame_logits, pitch_logits)
        return V3Output(
            frame_logits=frame_logits,
            onset_logits=onset_logits,
            offset_logits=offset_logits,
            pitch_logits=pitch_logits,
        )


class FactorizedOnsetsOffsetsTranscriber(nn.Module):
    """v3 Transcriber: HCQT ResNet + BasicPitch -> Conformer -> Factorized Pitch/Tab Head."""

    def __init__(
        self,
        hcqt_config: HcqtConfig,
        conformer_config: ConformerConfig,
        aux_pitch_dim: int = BASIC_PITCH_FEATURE_DIM,
        resnet_channels: tuple[int, int, int] = RESNET_CHANNELS,
    ) -> None:
        super().__init__()
        self._hcqt_net = HcqtResNetFrontEnd(
            hcqt_config,
            conformer_config.d_model,
            conformer_config.dropout,
            resnet_channels=resnet_channels,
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
        self._head = FactorizedPitchFretboardHead(
            conformer_config.d_model, conformer_config.dropout
        )

    def load_v2_backbone_weights(self, v2_state_dict: Mapping[str, Tensor]) -> tuple[str, ...]:
        """Warm-start matching backbone and onset-head weights from a v2 state dict."""
        current_state = self.state_dict()
        compatible = {
            key: tensor
            for key, tensor in v2_state_dict.items()
            if key.startswith(V2_WARM_START_PREFIXES)
            and key in current_state
            and current_state[key].shape == tensor.shape
        }
        if not compatible:
            raise ValueError("No shape-compatible v2 backbone keys found in state dict.")
        self.load_state_dict(compatible, strict=False)
        return tuple(sorted(compatible))

    def backbone_parameters(self) -> list[nn.Parameter]:
        """Return trainable parameters belonging to the v2-compatible encoder backbone."""
        modules: list[nn.Module] = [self._hcqt_net, self._encoder]
        if self._aux_net is not None:
            modules.append(self._aux_net)
        if self._fusion is not None:
            modules.append(self._fusion)
        return [param for mod in modules for param in mod.parameters()]

    def head_parameters(self) -> list[nn.Parameter]:
        """Return trainable parameters belonging to the factorized v3 prediction head."""
        return list(self._head.parameters())

    def encode(self, hcqt: Tensor, aux_pitch: Tensor | None = None) -> Tensor:
        """Encode [B, T, H, F] HCQT + optional BasicPitch into [B, T, d_model] features."""
        emb = self._hcqt_net(hcqt)
        if self._aux_net is not None and self._fusion is not None and aux_pitch is not None:
            aux_emb = self._aux_net(aux_pitch)
            emb = self._fusion(torch.cat([emb, aux_emb], dim=-1)) + emb
        return self._encoder(emb)

    def decode_head(self, contextual: Tensor) -> V3Output:
        """Run the factorized pitch, onset, offset, and fretboard head."""
        return self._head(contextual)

    def forward(self, hcqt: Tensor, aux_pitch: Tensor | None = None) -> V3Output:
        """Run forward pass on [B, T, H, F] HCQT and optional [B, T, E] BasicPitch features."""
        return self.decode_head(self.encode(hcqt, aux_pitch))
