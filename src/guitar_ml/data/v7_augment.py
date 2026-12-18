"""Synchronized v7 PCEN augmentations across harmonic STFT-LogFreq, 20 ms Log-Mel, and Tone.

Fixes every v6 augmentation bug:
  - Identical pitch shift (+1..+5 semitones) across hspec, logmel, targets, onsets, offsets,
    pitch_roll, pitch_onsets, and teacher_onsets — with exact 0.0 PCEN silence fill.
  - Synchronized spectral tilt, harmonic brightness tilt, mic bass rolloff, room reverb tail,
    and SpecAugment time/frequency masking across BOTH hspec and logmel.
  - Recomputes the 16-dim causal tone descriptor after timbre transforms so FiLM stays consistent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from guitar_ml.config import MAX_FRET, NUM_STRINGS, SILENT_CLASS
from guitar_ml.data.logmel import LogMelConfig, shift_logmel_semitones
from guitar_ml.data.v3_dataset import _mask_overflow_offsets
from guitar_ml.data.v7_features import V7FeatureConfig, compute_causal_tone_descriptor
from guitar_ml.training.v6_losses import shift_pitch_roll_semitones


@dataclass(frozen=True)
class V7AugmentConfig:
    """Hyperparameters for synchronized v7 PCEN multi-guitar & room/amp augmentation."""

    pitch_shift_prob: float = 0.50
    max_pitch_shift: int = 5
    gain_scale_min: float = 0.72
    gain_scale_max: float = 1.28
    harmonic_tilt_prob: float = 0.65
    harmonic_tilt_range: float = 0.35
    spectral_tilt_prob: float = 0.65
    spectral_tilt_range: float = 0.30
    mic_bass_rolloff_prob: float = 0.35
    room_reverb_prob: float = 0.45
    noise_floor_prob: float = 0.40
    noise_floor_max: float = 0.06
    freq_mask_prob: float = 0.35
    time_mask_prob: float = 0.25


def _u(lo: float, hi: float) -> float:
    return float(torch.empty(1).uniform_(lo, hi).item())


def _shift_hspec_targets_pcen(
    hspec: Tensor,
    targets: Tensor,
    onsets: Tensor,
    offsets: Tensor,
    semitones: int,
    bins_per_semitone: int = 3,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Shift [T, H, 144] PCEN hspec & fret targets upward by `semitones` with 0.0 silence fill."""
    shift_bins = semitones * bins_per_semitone
    shifted_h = torch.zeros_like(hspec)
    if shift_bins < hspec.size(-1):
        shifted_h[:, :, shift_bins:] = hspec[:, :, :-shift_bins]

    shifted_t = targets.clone()
    shifted_on = onsets.clone()
    active = targets != SILENT_CLASS
    new_frets = targets + semitones
    overflow = active & (new_frets > MAX_FRET)
    valid = active & ~overflow
    shifted_t = torch.where(valid, new_frets, torch.full_like(targets, SILENT_CLASS))
    shifted_on = torch.where(overflow, torch.zeros_like(shifted_on), shifted_on)
    shifted_off = _mask_overflow_offsets(offsets, targets, semitones)
    return shifted_h, shifted_t, shifted_on, shifted_off


def _apply_synchronized_timbre_and_room(
    hspec: Tensor,
    logmel: Tensor,
    cfg: V7AugmentConfig,
) -> tuple[Tensor, Tensor]:
    """Apply matched multiplicative gain, tilt, harmonic brightness, bass rolloff, and reverb."""
    h, m = hspec, logmel
    num_frames, num_h, num_f = h.shape
    num_m = m.shape[1]

    # 1. Shared loudness scaling
    scale = _u(cfg.gain_scale_min, cfg.gain_scale_max)
    h = h * scale
    m = m * scale

    # 2. Shared spectral tilt across frequency (warm nylon vs bright bridge pickup / piezo)
    if float(torch.rand(1).item()) < cfg.spectral_tilt_prob:
        slope = _u(-cfg.spectral_tilt_range, cfg.spectral_tilt_range)
        h_tilt = torch.exp(torch.linspace(-slope, slope, num_f, dtype=h.dtype)).view(1, 1, -1)
        m_tilt = torch.exp(torch.linspace(-slope, slope, num_m, dtype=m.dtype)).view(1, -1)
        h = h * h_tilt
        m = m * m_tilt

    # 3. Harmonic brightness tilt (attenuates or boosts 2x..5x overtones relative to 1x)
    if float(torch.rand(1).item()) < cfg.harmonic_tilt_prob and num_h >= 2:
        h_slope = _u(-cfg.harmonic_tilt_range, cfg.harmonic_tilt_range * 0.7)
        h_curve = torch.exp(torch.linspace(-0.15, 1.0, num_h, dtype=h.dtype) * h_slope).view(1, -1, 1)
        h = h * h_curve

    # 4. Shared laptop/phone mic bass roll-off (< 130 Hz: first 24 CQT bins & first 8 mel bins)
    if float(torch.rand(1).item()) < cfg.mic_bass_rolloff_prob:
        drop = _u(0.30, 0.70)
        h_ramp = torch.ones(num_f, dtype=h.dtype)
        h_ramp[:24] = torch.linspace(drop, 1.0, 24, dtype=h.dtype)
        m_ramp = torch.ones(num_m, dtype=m.dtype)
        m_ramp[:8] = torch.linspace(drop, 1.0, 8, dtype=m.dtype)
        h = h * h_ramp.view(1, 1, -1)
        m = m * m_ramp.view(1, -1)

    # 5. Shared room reverb decay tail (40..100 ms acoustic smear in both streams)
    if float(torch.rand(1).item()) < cfg.room_reverb_prob and num_frames >= 6:
        wet = _u(0.15, 0.35)
        dec = _u(0.45, 0.72)
        h_rev = h.clone()
        m_rev = m.clone()
        for lag in (1, 2, 3):
            w = dec ** lag
            h_rev[lag:] = torch.maximum(h_rev[lag:], h[:-lag] * w)
            m_rev[lag:] = torch.maximum(m_rev[lag:], m[:-lag] * w)
        h = (1.0 - wet) * h + wet * h_rev
        m = (1.0 - wet) * m + wet * m_rev

    # 6. Light positive ambient room noise floor (PCEN is non-negative)
    if float(torch.rand(1).item()) < cfg.noise_floor_prob:
        sigma = _u(0.01, cfg.noise_floor_max)
        h = (h + torch.randn_like(h).abs() * sigma).clamp(min=0.0)
        m = (m + torch.randn_like(m).abs() * sigma).clamp(min=0.0)

    return h, m


def _apply_synchronized_spec_augment(
    hspec: Tensor,
    logmel: Tensor,
    cfg: V7AugmentConfig,
) -> tuple[Tensor, Tensor]:
    """Apply identical time masks and proportional frequency masks to both streams."""
    h = hspec.clone()
    m = logmel.clone()
    num_frames, _, num_f = h.shape
    num_m = m.shape[1]

    if float(torch.rand(1).item()) < cfg.freq_mask_prob:
        frac_pos = _u(0.0, 0.85)
        frac_w = _u(0.03, 0.12)
        hf0 = int(frac_pos * num_f)
        hf1 = min(num_f, hf0 + max(3, int(frac_w * num_f)))
        mf0 = int(frac_pos * num_m)
        mf1 = min(num_m, mf0 + max(2, int(frac_w * num_m)))
        h[:, :, hf0:hf1] = 0.0
        m[:, mf0:mf1] = 0.0

    if float(torch.rand(1).item()) < cfg.time_mask_prob and num_frames >= 6:
        tw = int(torch.randint(2, 6, (1,)).item())
        t0 = int(torch.randint(0, max(1, num_frames - tw + 1), (1,)).item())
        h[t0 : t0 + tw] = 0.0
        m[t0 : t0 + tw] = 0.0

    return h, m


def augment_v7_sample(
    hspec: Tensor,
    logmel: Tensor,
    targets: Tensor,
    onsets: Tensor,
    offsets: Tensor,
    pitch_roll: Tensor,
    pitch_onsets: Tensor,
    teacher_onsets: Tensor,
    aug_cfg: V7AugmentConfig = V7AugmentConfig(),
    feat_cfg: V7FeatureConfig = V7FeatureConfig(),
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Apply synchronized pitch-shift, timbre/room, and SpecAugment; return recomputed tone."""
    mel_cfg = LogMelConfig(
        sample_rate=feat_cfg.sample_rate,
        n_fft=feat_cfg.short_n_fft,
        hop_length=feat_cfg.hop_length,
        n_mels=feat_cfg.n_mels,
        fmin_hz=feat_cfg.mel_fmin_hz,
        fmax_hz=feat_cfg.mel_fmax_hz,
    )
    if float(torch.rand(1).item()) < aug_cfg.pitch_shift_prob:
        shift = int(torch.randint(1, aug_cfg.max_pitch_shift + 1, (1,)).item())
        hspec, targets, onsets, offsets = _shift_hspec_targets_pcen(hspec, targets, onsets, offsets, shift)
        logmel = shift_logmel_semitones(logmel, shift, mel_cfg)
        pitch_roll = shift_pitch_roll_semitones(pitch_roll, shift)
        pitch_onsets = shift_pitch_roll_semitones(pitch_onsets, shift)
        teacher_onsets = shift_pitch_roll_semitones(teacher_onsets, shift)

    hspec, logmel = _apply_synchronized_timbre_and_room(hspec, logmel, aug_cfg)
    # Compute physically matched causal tone descriptor BEFORE SpecAugment masking holes
    tone_np = compute_causal_tone_descriptor(hspec.numpy(), logmel.numpy(), feat_cfg)
    tone = torch.from_numpy(tone_np)
    hspec, logmel = _apply_synchronized_spec_augment(hspec, logmel, aug_cfg)
    return hspec, logmel, tone, targets, onsets, offsets, pitch_roll, pitch_onsets, teacher_onsets
