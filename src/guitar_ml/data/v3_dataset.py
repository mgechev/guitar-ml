"""v3 50 Hz HCQT + BasicPitch windowed dataset with offsets and pickup-EQ augmentation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from guitar_ml.config import MAX_FRET, SILENT_CLASS
from guitar_ml.data.hcqt_dataset import (
    CachedHcqtTrack,
    _build_hcqt_windows,
    shift_pitch_up_semitones,
)
from guitar_ml.data.targets import targets_to_offset_frames

V3Sample = tuple[Tensor, Tensor, Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class V3AugmentConfig:
    """Immutable hyperparameters for v3 electric-guitar DI augmentation in HCQT+BP space."""

    pitch_shift_prob: float = 0.55
    max_pitch_shift_semitones: int = 5
    spectral_tilt_range: float = 0.50
    resonance_gain_range: float = 0.45
    resonance_sigma_min: float = 6.0
    resonance_sigma_max: float = 24.0
    global_gain_range: float = 0.35
    bp_scale_min: float = 0.82
    bp_scale_max: float = 1.18
    freq_mask_prob: float = 0.35
    freq_mask_min_width: int = 4
    freq_mask_max_width: int = 16
    time_mask_prob: float = 0.25
    time_mask_min_width: int = 2
    time_mask_max_width: int = 5
    harmonic_tilt_prob: float = 0.65
    harmonic_tilt_range: float = 0.65
    room_reverb_prob: float = 0.40
    room_noise_std_max: float = 0.14
    mic_bass_rolloff_prob: float = 0.35


def _mask_overflow_offsets(offsets: Tensor, targets: Tensor, semitones: int) -> Tensor:
    """Zero offset targets whose originating note overflowed MAX_FRET after pitch shift."""
    active = targets != SILENT_CLASS
    overflow = active & ((targets + semitones) > MAX_FRET)
    if not torch.any(overflow):
        return offsets.clone()

    num_frames = targets.size(0)
    masked = offsets.clone()
    if num_frames >= 2:
        prev_overflow = torch.zeros_like(overflow)
        prev_overflow[1:] = overflow[:-1]
        masked = torch.where(prev_overflow, torch.zeros_like(masked), masked)
    if num_frames >= 3:
        prev2_overflow = torch.zeros_like(overflow)
        prev2_overflow[2:] = overflow[:-2]
        prev_valid = torch.zeros_like(overflow)
        prev_valid[1:] = active[:-1] & ~overflow[:-1]
        soft_overflow = prev2_overflow & ~prev_valid
        masked = torch.where(soft_overflow, torch.zeros_like(masked), masked)
    return masked


def shift_pitch_up_semitones_v3(
    hcqt: Tensor,
    basic_pitch: Tensor,
    targets: Tensor,
    onsets: Tensor,
    offsets: Tensor,
    semitones: int,
    bins_per_semitone: int = 3,
) -> V3Sample:
    """Apply fret-consistent upward pitch shift (+1..+5 semitones) to all v3 tensors."""
    if semitones <= 0:
        return hcqt, basic_pitch, targets, onsets, offsets

    shifted_hcqt, shifted_bp, shifted_targets, shifted_onsets = shift_pitch_up_semitones(
        hcqt, basic_pitch, targets, onsets, semitones, bins_per_semitone
    )
    shifted_offsets = _mask_overflow_offsets(offsets, targets, semitones)
    return shifted_hcqt, shifted_bp, shifted_targets, shifted_onsets, shifted_offsets


def _uniform(low: float, high: float) -> float:
    return float(torch.empty(1).uniform_(low, high).item())


def _apply_pickup_eq_and_gain(
    hcqt: Tensor,
    bp: Tensor,
    cfg: V3AugmentConfig,
) -> tuple[Tensor, Tensor]:
    """Simulate diverse electric pickups via spectral tilt, Gaussian resonance, and gain."""
    num_bins = hcqt.size(-1)
    slope = _uniform(-cfg.spectral_tilt_range, cfg.spectral_tilt_range)
    tilt = torch.linspace(-slope, slope, num_bins, dtype=hcqt.dtype)

    center = _uniform(0.0, float(max(1, num_bins - 1)))
    sigma = _uniform(cfg.resonance_sigma_min, cfg.resonance_sigma_max)
    amp = _uniform(-cfg.resonance_gain_range, cfg.resonance_gain_range)
    bin_axis = torch.arange(num_bins, dtype=hcqt.dtype)
    resonance = amp * torch.exp(-0.5 * ((bin_axis - center) / sigma) ** 2)

    global_gain = _uniform(-cfg.global_gain_range, cfg.global_gain_range)
    eq_curve = (tilt + resonance).view(1, 1, -1)
    augmented_hcqt = hcqt + eq_curve + global_gain

    bp_scale = _uniform(cfg.bp_scale_min, cfg.bp_scale_max)
    augmented_bp = (bp * bp_scale).clamp(0.0, 1.0)
    return augmented_hcqt, augmented_bp


def _apply_spec_augment(hcqt: Tensor, cfg: V3AugmentConfig) -> Tensor:
    """Apply SpecAugment frequency masking (4..16 bins) and short time masking (2..5 frames)."""
    masked = hcqt.clone()
    num_frames, _, num_bins = masked.shape

    if float(torch.rand(1).item()) < cfg.freq_mask_prob:
        width = int(torch.randint(cfg.freq_mask_min_width, cfg.freq_mask_max_width + 1, (1,)).item())
        width = min(width, num_bins)
        pos = int(torch.randint(0, max(1, num_bins - width + 1), (1,)).item())
        masked[:, :, pos : pos + width] = 0.0

    if float(torch.rand(1).item()) < cfg.time_mask_prob and num_frames >= cfg.time_mask_min_width:
        t_width = int(torch.randint(cfg.time_mask_min_width, cfg.time_mask_max_width + 1, (1,)).item())
        t_width = min(t_width, num_frames)
        t_pos = int(torch.randint(0, max(1, num_frames - t_width + 1), (1,)).item())
        masked[t_pos : t_pos + t_width] = 0.0

    return masked


def _apply_nylon_and_mic_augment(hcqt: Tensor, cfg: V3AugmentConfig) -> Tensor:
    """Simulate nylon harmonic roll-off, room-mic reverb smearing, bass roll-off, and noise."""
    out = hcqt
    num_frames, num_harmonics, num_bins = out.shape

    # 1. Per-harmonic brightness tilt (attenuates or boosts 2x..5x overtones relative to 1x)
    if float(torch.rand(1).item()) < cfg.harmonic_tilt_prob and num_harmonics >= 2:
        h_slope = _uniform(-cfg.harmonic_tilt_range, cfg.harmonic_tilt_range * 0.6)
        h_axis = torch.linspace(-0.2, 1.0, num_harmonics, dtype=out.dtype).view(1, -1, 1)
        out = out + h_slope * h_axis

    # 2. Laptop/phone mic low-end roll-off below ~130 Hz (first ~24 CQT bins)
    if float(torch.rand(1).item()) < cfg.mic_bass_rolloff_prob and num_bins >= 24:
        drop = _uniform(0.15, 0.75)
        ramp = torch.zeros(num_bins, dtype=out.dtype)
        ramp[:24] = torch.linspace(-drop, 0.0, 24, dtype=out.dtype)
        out = out + ramp.view(1, 1, -1)

    # 3. Short room-reverb decay tail along time (2..4 frames = 40..80 ms at 50 Hz)
    if float(torch.rand(1).item()) < cfg.room_reverb_prob and num_frames >= 6:
        decay = _uniform(0.12, 0.32)
        rev = out.clone()
        rev[1:] = torch.maximum(rev[1:], out[:-1] - (1.0 - decay) * 0.45)
        rev[2:] = torch.maximum(rev[2:], out[:-2] - (1.0 - decay) * 0.85)
        out = 0.75 * out + 0.25 * rev

    # 4. Light ambient room noise floor
    if cfg.room_noise_std_max > 0.0 and float(torch.rand(1).item()) < 0.45:
        sigma = _uniform(0.02, cfg.room_noise_std_max)
        out = out + torch.randn_like(out) * sigma

    return out


def augment_v3_sample(
    hcqt: Tensor,
    bp: Tensor,
    targets: Tensor,
    onsets: Tensor,
    offsets: Tensor,
    bins_per_semitone: int,
    config: V3AugmentConfig,
) -> V3Sample:
    """Apply v3 pitch shift, pickup-EQ/gain, nylon/mic augment, and SpecAugment."""
    if float(torch.rand(1).item()) < config.pitch_shift_prob:
        shift = int(torch.randint(1, config.max_pitch_shift_semitones + 1, (1,)).item())
        hcqt, bp, targets, onsets, offsets = shift_pitch_up_semitones_v3(
            hcqt, bp, targets, onsets, offsets, shift, bins_per_semitone
        )

    hcqt, bp = _apply_pickup_eq_and_gain(hcqt, bp, config)
    hcqt = _apply_nylon_and_mic_augment(hcqt, config)
    hcqt = _apply_spec_augment(hcqt, config)
    return hcqt, bp, targets, onsets, offsets


def _pad_v3_window(
    hcqt: np.ndarray,
    bp: np.ndarray,
    targets: np.ndarray,
    onsets: np.ndarray,
    offsets: np.ndarray,
    window_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pad = window_frames - len(hcqt)
    return (
        np.pad(hcqt, ((0, pad), (0, 0), (0, 0))),
        np.pad(bp, ((0, pad), (0, 0))),
        np.pad(targets, ((0, pad), (0, 0)), constant_values=SILENT_CLASS),
        np.pad(onsets, ((0, pad), (0, 0))),
        np.pad(offsets, ((0, pad), (0, 0))),
    )


class V3HcqtWindowDataset(Dataset[V3Sample]):
    """50 Hz windowed dataset wrapping cached HCQT tracks with on-the-fly offset targets."""

    def __init__(
        self,
        tracks: tuple[CachedHcqtTrack, ...],
        window_frames: int = 200,
        hop_frames: int = 120,
        augment: bool = False,
        bins_per_semitone: int = 3,
        augment_config: V3AugmentConfig | None = None,
    ) -> None:
        self._tracks = tracks
        self._offsets = tuple(targets_to_offset_frames(track.targets) for track in tracks)
        self._window_frames = window_frames
        self._augment = augment
        self._bins_per_semitone = bins_per_semitone
        self._augment_config = augment_config or V3AugmentConfig()
        self._windows = _build_hcqt_windows(tracks, window_frames, hop_frames)

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, index: int) -> V3Sample:
        track_idx, start = self._windows[index]
        track = self._tracks[track_idx]
        end = start + self._window_frames

        hcqt = track.hcqt[start:end].astype(np.float32, copy=True)
        bp = track.basic_pitch[start:end].astype(np.float32, copy=True)
        targets = track.targets[start:end].copy()
        onsets = track.onsets[start:end].copy()
        offsets = self._offsets[track_idx][start:end].copy()

        if len(hcqt) < self._window_frames:
            hcqt, bp, targets, onsets, offsets = _pad_v3_window(
                hcqt, bp, targets, onsets, offsets, self._window_frames
            )

        sample = (
            torch.from_numpy(hcqt),
            torch.from_numpy(bp),
            torch.from_numpy(targets),
            torch.from_numpy(onsets),
            torch.from_numpy(offsets),
        )
        if not self._augment:
            return sample
        return augment_v3_sample(
            *sample, self._bins_per_semitone, self._augment_config
        )
