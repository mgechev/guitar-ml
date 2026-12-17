"""v4 Decoupled Architecture: Stage 1 Timbre-Invariant Pitch Combiner + Stage 2 Fretboard Assigner."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from guitar_ml.config import MAX_FRET, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, GUITAR_MIN_MIDI, GUITAR_NUM_PITCHES

NUM_PLAYABLE_FRETS: int = MAX_FRET + 1  # 0..19


@dataclass(frozen=True)
class V4PitchConfig:
    """Hyperparameters for Stage 1 Timbre-Invariant Pitch Combiner."""

    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.15


@dataclass(frozen=True)
class V4FretboardConfig:
    """Hyperparameters for Stage 2 Pitch-Conditioned Fretboard Sequence Assigner."""

    d_model: int = 160
    num_heads: int = 4
    num_layers: int = 3
    dim_feedforward: int = 320
    dropout: float = 0.15


@dataclass(frozen=True)
class V4PitchOutput:
    """Stage-1 calibrated 49-pitch note and onset logits."""

    pitch_logits: Tensor  # [B, T, 49]
    pitch_onset_logits: Tensor  # [B, T, 49]


def _build_pitch_candidate_table() -> tuple[Tensor, Tensor]:
    """Build [49, 6] fret indices (-1 if invalid) and [49, 6] boolean validity mask."""
    fret_table = torch.full((GUITAR_NUM_PITCHES, NUM_STRINGS), -1, dtype=torch.long)
    valid_mask = torch.zeros((GUITAR_NUM_PITCHES, NUM_STRINGS), dtype=torch.bool)
    for p_idx in range(GUITAR_NUM_PITCHES):
        midi = GUITAR_MIN_MIDI + p_idx
        for s in range(NUM_STRINGS):
            fret = midi - STANDARD_TUNING_MIDI[s]
            if 0 <= fret <= MAX_FRET:
                fret_table[p_idx, s] = fret
                valid_mask[p_idx, s] = True
    return fret_table, valid_mask


def extract_relative_string_prefs(v3_frame_logits: Tensor) -> Tensor:
    """Convert [..., 6, 21] acoustic logits into per-pitch normalized [..., 6, 20] string prefs.

    For each MIDI pitch p, normalizes logits ONLY across the valid (string, fret) options
    producing pitch p, weighted by v3's peak active probability for pitch p so silent
    frames produce near-zero preference (preventing flat noise from overriding ergonomics).
    """
    orig_shape = v3_frame_logits.shape[:-2]
    flat_logits = v3_frame_logits.reshape(-1, NUM_STRINGS, NUM_PLAYABLE_FRETS + 1)
    probs = torch.softmax(flat_logits, dim=-1)[..., :NUM_PLAYABLE_FRETS]  # [N, 6, 20]
    active_logits = flat_logits[..., :NUM_PLAYABLE_FRETS]
    device = flat_logits.device

    fret_table, valid_mask = _build_pitch_candidate_table()
    fret_table = fret_table.to(device)
    valid_mask = valid_mask.to(device)

    out = torch.zeros_like(probs)
    n_items = flat_logits.size(0)
    string_arange = torch.arange(NUM_STRINGS, device=device)

    for p_idx in range(GUITAR_NUM_PITCHES):
        mask = valid_mask[p_idx]
        if not bool(mask.any()):
            continue
        strings = string_arange[mask]
        frets = fret_table[p_idx, mask]
        cand_probs = probs[:, strings, frets]  # [N, C]
        cand_logits = active_logits[:, strings, frets]  # [N, C]
        gate = torch.clamp(cand_probs.max(dim=-1, keepdim=True).values / 0.35, 0.0, 1.0)
        rel = torch.softmax(cand_logits, dim=-1) * gate
        out[:, strings, frets] = rel

    return out.reshape(*orig_shape, NUM_STRINGS, NUM_PLAYABLE_FRETS)


class _TemporalConvBlock(nn.Module):
    """Depthwise-separable temporal Conv1d residual block capturing local attack/decay shape."""

    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.15) -> None:
        super().__init__()
        self._norm = nn.LayerNorm(d_model)
        self._dw = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self._pw = nn.Conv1d(d_model, d_model, kernel_size=1)
        self._act = nn.GELU()
        self._drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = self._norm(x).transpose(1, 2)
        h = self._pw(self._act(self._dw(h))).transpose(1, 2)
        return x + self._drop(h)


class V4PitchCombiner(nn.Module):
    """Stage 1: Fuses BasicPitch + frozen v3 pitch/onset/offset into timbre-invariant pitches."""

    def __init__(self, config: V4PitchConfig | None = None) -> None:
        super().__init__()
        cfg = config or V4PitchConfig()
        self.config = cfg
        in_dim = BASIC_PITCH_FEATURE_DIM + GUITAR_NUM_PITCHES + NUM_STRINGS * 2
        self._in_proj = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        self._conv1 = _TemporalConvBlock(cfg.d_model, kernel_size=7, dropout=cfg.dropout)
        self._conv2 = _TemporalConvBlock(cfg.d_model, kernel_size=7, dropout=cfg.dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self._encoder = nn.TransformerEncoder(
            enc_layer, num_layers=cfg.num_layers, enable_nested_tensor=False
        )
        self._pitch_head = nn.Linear(cfg.d_model, GUITAR_NUM_PITCHES)
        self._onset_head = nn.Linear(cfg.d_model, GUITAR_NUM_PITCHES)
        # Learnable skip weights anchoring predictions directly to BasicPitch log-odds.
        self._bp_skip = nn.Parameter(torch.tensor(0.65))
        self._v3_skip = nn.Parameter(torch.tensor(0.35))

    def forward(
        self,
        bp_features: Tensor,
        v3_pitch_logits: Tensor,
        v3_onset_logits: Tensor,
        v3_offset_logits: Tensor,
    ) -> V4PitchOutput:
        """Fuse BasicPitch [B,T,98] with frozen v3 pitch/onset/offset streams."""
        bp_notes = torch.clamp(bp_features[:, :, :GUITAR_NUM_PITCHES], 1e-4, 1.0 - 1e-4)
        bp_note_logits = torch.logit(bp_notes)
        v3_pitch_probs = torch.sigmoid(v3_pitch_logits)
        v3_onset_probs = torch.sigmoid(v3_onset_logits)
        v3_offset_probs = torch.sigmoid(v3_offset_logits)

        feats = torch.cat(
            [bp_features, v3_pitch_probs, v3_onset_probs, v3_offset_probs], dim=-1
        )
        h = self._encoder(self._conv2(self._conv1(self._in_proj(feats))))
        skip = self._bp_skip * bp_note_logits + self._v3_skip * v3_pitch_logits
        return V4PitchOutput(
            pitch_logits=self._pitch_head(h) + skip,
            pitch_onset_logits=self._onset_head(h),
        )


class V4FretboardAssigner(nn.Module):
    """Stage 2: Sequence Transformer assigning Stage-1 pitches to optimal (string, fret) paths."""

    def __init__(self, config: V4FretboardConfig | None = None) -> None:
        super().__init__()
        cfg = config or V4FretboardConfig()
        self.config = cfg
        in_dim = GUITAR_NUM_PITCHES * 2 + NUM_STRINGS * NUM_PLAYABLE_FRETS
        self._in_proj = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        self._conv = _TemporalConvBlock(cfg.d_model, kernel_size=9, dropout=cfg.dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self._encoder = nn.TransformerEncoder(
            enc_layer, num_layers=cfg.num_layers, enable_nested_tensor=False
        )
        self._out = nn.Linear(cfg.d_model, NUM_STRINGS * NUM_PLAYABLE_FRETS)
        self._timbre_skip = nn.Parameter(torch.tensor(1.5))

    def forward(
        self,
        pitch_probs: Tensor,
        pitch_onset_probs: Tensor,
        acoustic_string_prefs: Tensor,
    ) -> Tensor:
        """Predict [B, T, 6, 20] fretboard assignment preference logits."""
        bsz, num_frames, _ = pitch_probs.shape
        flat_prefs = acoustic_string_prefs.reshape(bsz, num_frames, NUM_STRINGS * NUM_PLAYABLE_FRETS)
        feats = torch.cat([pitch_probs, pitch_onset_probs, flat_prefs], dim=-1)
        h = self._encoder(self._conv(self._in_proj(feats)))
        logits = self._out(h).view(bsz, num_frames, NUM_STRINGS, NUM_PLAYABLE_FRETS)
        return logits + self._timbre_skip * acoustic_string_prefs


def compute_pitch_conditioned_assign_loss(
    assign_logits: Tensor,
    targets: Tensor,
) -> Tensor:
    """Cross-entropy strictly over valid (string, fret) candidates for every active target note."""
    device = assign_logits.device
    fret_table, valid_mask = _build_pitch_candidate_table()
    fret_table = fret_table.to(device)
    valid_mask = valid_mask.to(device)

    flat_logits = assign_logits.reshape(-1, NUM_STRINGS, NUM_PLAYABLE_FRETS)
    flat_targets = targets.reshape(-1, NUM_STRINGS)
    string_arange = torch.arange(NUM_STRINGS, device=device)

    losses: list[Tensor] = []
    for s in range(NUM_STRINGS):
        active_rows = torch.nonzero(flat_targets[:, s] != SILENT_CLASS, as_tuple=False).squeeze(-1)
        if active_rows.numel() == 0:
            continue
        gt_frets = flat_targets[active_rows, s]
        p_idx = gt_frets + STANDARD_TUNING_MIDI[s] - GUITAR_MIN_MIDI
        in_range = (p_idx >= 0) & (p_idx < GUITAR_NUM_PITCHES)
        active_rows = active_rows[in_range]
        p_idx = p_idx[in_range]
        if active_rows.numel() == 0:
            continue

        # Gather the 6-string candidate logits for each active note's exact MIDI pitch.
        cand_frets = fret_table[p_idx].clamp(min=0)  # [M, 6]
        cand_valid = valid_mask[p_idx]  # [M, 6]
        row_logits = flat_logits[active_rows]  # [M, 6, 20]
        gathered = row_logits.gather(dim=2, index=cand_frets.unsqueeze(-1)).squeeze(-1)  # [M, 6]
        masked = gathered.masked_fill(~cand_valid, -1e4)
        gt_strings = torch.full((active_rows.numel(),), s, dtype=torch.long, device=device)
        losses.append(F.cross_entropy(masked, gt_strings, reduction="sum"))

    if not losses:
        return assign_logits.sum() * 0.0
    total_active = int((flat_targets != SILENT_CLASS).sum().item())
    return torch.stack(losses).sum() / max(1, total_active)
