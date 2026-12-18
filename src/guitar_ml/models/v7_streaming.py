"""v7 Streaming Semitone-Axial Conformer Transcriber (48 exact semitones + Freq BiGRU + FiLM)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from guitar_ml.config import MAX_FRET, NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data.basic_pitch import GUITAR_MAX_MIDI, GUITAR_MIN_MIDI, GUITAR_NUM_PITCHES
from guitar_ml.data.v7_features import V7FeatureConfig
from guitar_ml.models.v7_conformer import StreamingRoPEConformer, V7ConformerConfig

NUM_SEMITONE_BINS: int = 48  # 144 bins / 3 bins-per-semitone = 48 exact semitones (E2..D#6)


@dataclass(frozen=True)
class V7Output:
    """Factorized v7 outputs: fret logits, per-string & per-pitch onsets, offsets, and 49 pitches."""

    frame_logits: Tensor  # [B, T, 6, 21]
    onset_logits: Tensor  # [B, T, 6]
    offset_logits: Tensor  # [B, T, 6]
    pitch_logits: Tensor  # [B, T, 49]
    pitch_onset_logits: Tensor  # [B, T, 49]


def _build_pitch_routing_tables() -> tuple[Tensor, Tensor]:
    num_frets = MAX_FRET + 1
    indices = torch.zeros((NUM_STRINGS, num_frets), dtype=torch.long)
    valid = torch.zeros((NUM_STRINGS, num_frets), dtype=torch.bool)
    for s_idx, open_midi in enumerate(STANDARD_TUNING_MIDI):
        for fret in range(num_frets):
            midi = open_midi + fret
            if GUITAR_MIN_MIDI <= midi <= GUITAR_MAX_MIDI:
                indices[s_idx, fret] = midi - GUITAR_MIN_MIDI
                valid[s_idx, fret] = True
    return indices, valid


class _GroupNormResBlock2d(nn.Module):
    """Domain-stable GroupNorm 2D residual block with configurable (k_t, k_f) kernel."""

    def __init__(self, in_ch: int, out_ch: int, k_t: int = 1, k_f: int = 3) -> None:
        super().__init__()
        pad = (k_t // 2, k_f // 2)
        self._conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=(k_t, k_f), padding=pad, bias=False)
        self._gn1 = nn.GroupNorm(8, out_ch)
        self._conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=(1, k_f), padding=(0, k_f // 2), bias=False)
        self._gn2 = nn.GroupNorm(8, out_ch)
        self._skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self._act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        h = self._act(self._gn1(self._conv1(x)))
        h = self._gn2(self._conv2(h))
        return self._act(h + self._skip(x))


class SemitoneAxialFrontEnd(nn.Module):
    """Preserves 1-bin-per-semitone (48 bins) + Frequency BiGRU + parallel 20 ms Log-Mel branch."""

    def __init__(
        self,
        feat_cfg: V7FeatureConfig,
        d_model: int,
        dropout: float,
        per_pitch_dim: int = 32,
        conv_channels: tuple[int, int] = (48, 64),
        freq_gru_layers: int = 2,
        freq_gru_hidden: int = 64,
    ) -> None:
        super().__init__()
        c_fine, c_semi = conv_channels
        gru_out_dim = freq_gru_hidden * 2
        # Only stem uses k_t=3 (±20 ms); subsequent blocks use k_t=1 (zero pre-Conformer time blur!)
        self._stem = nn.Sequential(
            nn.Conv2d(feat_cfg.num_harmonics, c_fine, kernel_size=(3, 3), padding=(1, 1), bias=False),
            nn.GroupNorm(8, c_fine),
            nn.GELU(),
        )
        self._res_fine = _GroupNormResBlock2d(c_fine, c_fine, k_t=1, k_f=3)
        # Exact 3-bins-per-semitone -> 48 semitone bins via strided conv (no MaxPool loss!)
        self._to_semitone = nn.Sequential(
            nn.Conv2d(c_fine, c_semi, kernel_size=(1, 3), stride=(1, 3), bias=False),
            nn.GroupNorm(8, c_semi),
            nn.GELU(),
        )
        self._res_semi = _GroupNormResBlock2d(c_semi, c_semi, k_t=1, k_f=3)
        # Frequency-axis BiGRU lets every semitone attend across all 48 fretboard bins & overtones
        self._freq_gru = nn.GRU(
            c_semi,
            freq_gru_hidden,
            num_layers=freq_gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if freq_gru_layers > 1 else 0.0,
        )
        self._gru_out_dim = gru_out_dim
        self._pitch_proj = nn.Sequential(
            nn.Linear(gru_out_dim, per_pitch_dim),
            nn.GELU(),
        )
        # Learned 16-channel reduction per semitone -> compact frame embedding
        self._frame_compress = nn.Sequential(
            nn.Linear(gru_out_dim, 16),
            nn.GELU(),
        )
        self._frame_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(NUM_SEMITONE_BINS * 16, d_model),
            nn.LayerNorm(d_model),
        )
        # Parallel 20 ms Log-Mel transient/attack branch (GroupNorm)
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
            nn.Linear(64 * (feat_cfg.n_mels // 4), d_model),
            nn.LayerNorm(d_model),
        )
        self._mel_gate = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(self, hspec: Tensor, logmel: Tensor) -> tuple[Tensor, Tensor]:
        """Return `(frame_emb [B, T, d_model], per_pitch_feat [B, T, 48, per_pitch_dim])`."""
        x = hspec.permute(0, 2, 1, 3)  # [B, H, T, 144]
        h = self._res_fine(self._stem(x))
        h = self._res_semi(self._to_semitone(h))  # [B, C, T, 48]
        b, c, t, f = h.shape
        seq_f = h.permute(0, 2, 3, 1).reshape(b * t, f, c)  # [B*T, 48, C]
        gru_out, _ = self._freq_gru(seq_f)  # [B*T, 48, gru_out_dim]
        gru_out = gru_out.view(b, t, f, self._gru_out_dim)

        per_pitch = self._pitch_proj(gru_out)  # [B, T, 48, per_pitch_dim]
        frame_h = self._frame_compress(gru_out).reshape(b, t, f * 16)
        emb = self._frame_proj(frame_h)

        m = self._mel_conv(logmel.unsqueeze(1))  # [B, 64, T, 16]
        m_flat = m.permute(0, 2, 1, 3).reshape(b, t, -1)
        emb = emb + self._mel_gate * self._mel_proj(m_flat)
        return emb, per_pitch


class ToneFiLM(nn.Module):
    """Causal FiLM conditioning adapting encoder features to nylon/steel/DI/amp tone."""

    def __init__(self, tone_dim: int, d_model: int) -> None:
        super().__init__()
        self._mlp = nn.Sequential(
            nn.Linear(tone_dim, 64),
            nn.GELU(),
            nn.Linear(64, d_model * 2),
        )
        # Initialize near identity (gamma=0 -> scale=1, beta=0) for stable startup
        nn.init.zeros_(self._mlp[-1].weight)
        nn.init.zeros_(self._mlp[-1].bias)

    def forward(self, x: Tensor, tone: Tensor) -> Tensor:
        gamma, beta = self._mlp(tone).chunk(2, dim=-1)
        return x * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta


class V7FactorizedHead(nn.Module):
    """High-res pitch + pitch-onset + string onset/offset + pitch-routed fretboard head."""

    def __init__(self, d_model: int, per_pitch_dim: int, dropout: float) -> None:
        super().__init__()
        self._pitch_local = nn.Linear(per_pitch_dim, 2)  # Direct 48-semitone shortcut (active + onset)
        self._pitch_global = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, GUITAR_NUM_PITCHES * 2),
        )
        self._onset_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model + GUITAR_NUM_PITCHES, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, NUM_STRINGS),
        )
        self._offset_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model + GUITAR_NUM_PITCHES, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, NUM_STRINGS),
        )
        cond_dim = d_model + NUM_STRINGS * 2 + GUITAR_NUM_PITCHES * 2
        self._frame_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(cond_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, NUM_STRINGS * NUM_FRET_CLASSES),
        )
        self._pitch_alpha = nn.Parameter(torch.full((NUM_STRINGS,), 0.6, dtype=torch.float32))
        self._silent_beta = nn.Parameter(torch.full((NUM_STRINGS,), 0.6, dtype=torch.float32))
        indices, valid = _build_pitch_routing_tables()
        self.register_buffer("_pitch_index_map", indices, persistent=False)
        self.register_buffer("_pitch_valid_mask", valid, persistent=False)

    def _route_pitch_to_frets(self, raw_frame: Tensor, pitch_logits: Tensor) -> Tensor:
        routed = pitch_logits[:, :, self._pitch_index_map]  # [B, T, 6, 20]
        valid = self._pitch_valid_mask.to(dtype=pitch_logits.dtype)
        active = raw_frame[..., :SILENT_CLASS] + self._pitch_alpha.view(1, 1, NUM_STRINGS, 1) * routed * valid
        max_p = (torch.sigmoid(routed) * valid).max(dim=-1).values
        silent = raw_frame[..., SILENT_CLASS:] - self._silent_beta.view(1, 1, NUM_STRINGS, 1) * max_p.unsqueeze(-1)
        return torch.cat([active, silent], dim=-1)

    def forward(self, encoded: Tensor, per_pitch: Tensor) -> V7Output:
        b, t, _ = encoded.shape
        g_pitch, g_onset = self._pitch_global(encoded).chunk(2, dim=-1)  # each [B, T, 49]
        local = self._pitch_local(per_pitch)  # [B, T, 48, 2]
        # Add direct 48-semitone local acoustic residual to pitches 0..47 (E2..D#6)
        pitch_logits = g_pitch.clone()
        pitch_onset_logits = g_onset.clone()
        pitch_logits[:, :, :NUM_SEMITONE_BINS] = pitch_logits[:, :, :NUM_SEMITONE_BINS] + local[..., 0]
        pitch_onset_logits[:, :, :NUM_SEMITONE_BINS] = pitch_onset_logits[:, :, :NUM_SEMITONE_BINS] + local[..., 1]

        p_prob = torch.sigmoid(pitch_logits)
        po_prob = torch.sigmoid(pitch_onset_logits)
        onset_logits = self._onset_head(torch.cat([encoded, po_prob], dim=-1))
        offset_logits = self._offset_head(torch.cat([encoded, p_prob], dim=-1))

        cond = torch.cat([encoded, torch.sigmoid(onset_logits), torch.sigmoid(offset_logits), p_prob, po_prob], dim=-1)
        raw_frame = self._frame_head(cond).view(b, t, NUM_STRINGS, NUM_FRET_CLASSES)
        frame_logits = self._route_pitch_to_frets(raw_frame, pitch_logits)
        return V7Output(frame_logits, onset_logits, offset_logits, pitch_logits, pitch_onset_logits)


class V7StreamingSemitoneTranscriber(nn.Module):
    """Unified single-model v7 Streaming Guitar Tab Transcriber (no BasicPitch required)."""

    def __init__(
        self,
        feat_cfg: V7FeatureConfig = V7FeatureConfig(),
        conf_cfg: V7ConformerConfig = V7ConformerConfig(),
        per_pitch_dim: int = 40,
        conv_channels: tuple[int, int] = (64, 96),
        freq_gru_layers: int = 2,
        freq_gru_hidden: int = 64,
    ) -> None:
        super().__init__()
        self._frontend = SemitoneAxialFrontEnd(
            feat_cfg,
            conf_cfg.d_model,
            conf_cfg.dropout,
            per_pitch_dim=per_pitch_dim,
            conv_channels=conv_channels,
            freq_gru_layers=freq_gru_layers,
            freq_gru_hidden=freq_gru_hidden,
        )
        self._encoder = StreamingRoPEConformer(conf_cfg)
        self._tone_film = ToneFiLM(feat_cfg.tone_dim, conf_cfg.d_model)
        self._head = V7FactorizedHead(conf_cfg.d_model, per_pitch_dim, conf_cfg.dropout)

    def forward(
        self,
        hspec: Tensor,
        logmel: Tensor,
        tone: Tensor,
        causal_chunked: bool = True,
    ) -> V7Output:
        """Predict tabs, onsets, offsets, and 49 pitches from streaming PCEN features."""
        emb, per_pitch = self._frontend(hspec, logmel)
        encoded = self._encoder(emb, causal_chunked=causal_chunked)
        conditioned = self._tone_film(encoded, tone)
        return self._head(conditioned, per_pitch)
