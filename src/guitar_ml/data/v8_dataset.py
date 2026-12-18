"""v8 synchronized dataset fixing all v6 bugs: -1.5 silence fill, synced dual-res aug, Kong targets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from guitar_ml.config import SILENT_CLASS
from guitar_ml.data.basic_pitch import GUITAR_NUM_PITCHES
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack
from guitar_ml.data.logmel import LogMelConfig, shift_logmel_semitones
from guitar_ml.data.targets import targets_to_offset_frames
from guitar_ml.data.v3_dataset import (
    V3AugmentConfig,
    _apply_nylon_and_mic_augment,
    _apply_pickup_eq_and_gain,
    shift_pitch_up_semitones_v3,
)
from guitar_ml.training.v6_losses import shift_pitch_roll_semitones, targets_to_pitch_roll
from guitar_ml.training.v7_losses import build_soft_boundary_targets, targets_to_pitch_onsets

ZSCORE_SILENCE_FILL: float = -1.5


def _pad_arr(arr: np.ndarray, window: int, fill: float = 0.0) -> np.ndarray:
    if len(arr) >= window:
        return arr[:window]
    pad_shape = (window - len(arr),) + arr.shape[1:]
    return np.concatenate([arr, np.full(pad_shape, fill, dtype=arr.dtype)], axis=0)


def _u(lo: float, hi: float) -> float:
    return float(torch.empty(1).uniform_(lo, hi).item())


def _shift_zscore_hcqt_fill(hcqt: Tensor, semitones: int, bins_per_semitone: int = 3) -> Tensor:
    """Fix v6 zero-fill bug: fill bottom vacated z-scored HCQT bins with -1.5 (true silence)."""
    shift_bins = semitones * bins_per_semitone
    out = hcqt.clone()
    if shift_bins > 0:
        out[:, :, : min(shift_bins, out.size(-1))] = ZSCORE_SILENCE_FILL
    return out


def _shift_zscore_logmel_fill(logmel: Tensor, semitones: int, mel_cfg: LogMelConfig) -> Tensor:
    """Shift z-scored Log-Mel upward and replace vacated low bins with -1.5 silence."""
    shifted = shift_logmel_semitones(logmel, semitones, mel_cfg)
    if semitones > 0:
        # Lowest ~semitones*1.2 mel bins are vacated; fill exact zeroed rows with silence floor
        zero_mask = shifted == 0.0
        shifted = torch.where(zero_mask, torch.full_like(shifted, ZSCORE_SILENCE_FILL), shifted)
    return shifted


def _apply_synced_mel_and_spec_aug(
    hcqt: Tensor,
    mel: Tensor,
    cfg: V3AugmentConfig,
) -> tuple[Tensor, Tensor]:
    """Apply synchronized gain/tilt/noise/SpecAugment across HCQT and 20 ms Log-Mel."""
    # Matched gain + subtle spectral tilt + noise on Log-Mel
    gain = _u(-cfg.global_gain_range, cfg.global_gain_range)
    slope = _u(-cfg.spectral_tilt_range * 0.7, cfg.spectral_tilt_range * 0.7)
    mel_tilt = torch.linspace(-slope, slope, mel.size(-1), dtype=mel.dtype).view(1, -1)
    mel = mel + gain + mel_tilt + torch.randn_like(mel) * 0.06

    # Synchronized SpecAugment frequency & time masks on BOTH streams
    h = hcqt.clone()
    m = mel.clone()
    num_frames, _, num_f = h.shape
    num_m = m.shape[1]

    if float(torch.rand(1).item()) < cfg.freq_mask_prob:
        frac_pos = _u(0.0, 0.85)
        frac_w = _u(0.03, 0.11)
        hf0 = int(frac_pos * num_f)
        hf1 = min(num_f, hf0 + max(3, int(frac_w * num_f)))
        mf0 = int(frac_pos * num_m)
        mf1 = min(num_m, mf0 + max(2, int(frac_w * num_m)))
        h[:, :, hf0:hf1] = ZSCORE_SILENCE_FILL
        m[:, mf0:mf1] = ZSCORE_SILENCE_FILL

    if float(torch.rand(1).item()) < cfg.time_mask_prob and num_frames >= 6:
        tw = int(torch.randint(2, 6, (1,)).item())
        t0 = int(torch.randint(0, max(1, num_frames - tw + 1), (1,)).item())
        h[t0 : t0 + tw] = ZSCORE_SILENCE_FILL
        m[t0 : t0 + tw] = ZSCORE_SILENCE_FILL

    return h, m


def _build_per_track_windows(
    tracks: tuple[CachedHcqtTrack, ...],
    hops: tuple[int, ...],
    window: int,
) -> list[tuple[int, int]]:
    windows: list[tuple[int, int]] = []
    for ti, (tr, hop) in enumerate(zip(tracks, hops)):
        n = int(tr.hcqt.shape[0])
        if n <= window:
            windows.append((ti, 0))
            continue
        for s in range(0, n - window + 1, hop):
            windows.append((ti, s))
        if (n - window) % hop != 0:
            windows.append((ti, n - window))
    return windows


class V8HybridDataset(Dataset):
    """Balanced multi-guitar HCQT + Log-Mel + BasicPitch dataset with all v6 bugs fixed."""

    def __init__(
        self,
        tracks: tuple[CachedHcqtTrack, ...],
        track_hops: tuple[int, ...],
        mel_dir: Path,
        teacher_dir: Path,
        window_frames: int = 200,
        random_jitter_frames: int = 100,
        augment: bool = False,
        mel_cfg: LogMelConfig = LogMelConfig(),
        aug_cfg: V3AugmentConfig | None = None,
    ) -> None:
        self._tracks = tracks
        self._window = window_frames
        self._jitter = random_jitter_frames
        self._augment = augment
        self._mel_cfg = mel_cfg
        self._aug_cfg = aug_cfg or V3AugmentConfig(pitch_shift_prob=0.50)
        self._windows = _build_per_track_windows(tracks, track_hops, window_frames)
        self._soft_onsets = tuple(build_soft_boundary_targets(t.onsets.astype(np.float32), radius=1) for t in tracks)
        self._soft_offsets = tuple(
            build_soft_boundary_targets(targets_to_offset_frames(t.targets), radius=1) for t in tracks
        )
        self._mels: list[np.ndarray | None] = [
            np.load(mel_dir / f"{tr.track_id}.npy") if (mel_dir / f"{tr.track_id}.npy").exists() else None
            for tr in tracks
        ]
        self._teacher_onsets: list[np.ndarray | None] = []
        for tr in tracks:
            tf = teacher_dir / f"{tr.track_id}.npz"
            if tf.exists():
                with np.load(tf) as d:
                    self._teacher_onsets.append(d["onset"] if "onset" in d else None)
            else:
                self._teacher_onsets.append(None)

    @property
    def num_teacher_tracks(self) -> int:
        return sum(1 for x in self._teacher_onsets if x is not None)

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, idx: int) -> tuple[Tensor, ...]:
        ti, s = self._windows[idx]
        tr = self._tracks[ti]
        if self._augment and self._jitter > 0 and len(tr.hcqt) > self._window:
            delta = int(torch.randint(-self._jitter, self._jitter + 1, (1,)).item())
            s = max(0, min(len(tr.hcqt) - self._window, s + delta))
        e = s + self._window

        hcqt = torch.from_numpy(_pad_arr(tr.hcqt[s:e].astype(np.float32), self._window, ZSCORE_SILENCE_FILL))
        bp = torch.from_numpy(_pad_arr(tr.basic_pitch[s:e].astype(np.float32), self._window, 0.0))
        targets = torch.from_numpy(_pad_arr(tr.targets[s:e], self._window, SILENT_CLASS).astype(np.int64))
        onsets = torch.from_numpy(_pad_arr(self._soft_onsets[ti][s:e], self._window, 0.0).astype(np.float32))
        offsets = torch.from_numpy(_pad_arr(self._soft_offsets[ti][s:e], self._window, 0.0).astype(np.float32))
        mel_arr = self._mels[ti]
        if mel_arr is not None:
            mel = torch.from_numpy(_pad_arr(mel_arr[s:e].astype(np.float32), self._window, ZSCORE_SILENCE_FILL))
        else:
            mel = torch.full((self._window, self._mel_cfg.n_mels), ZSCORE_SILENCE_FILL, dtype=torch.float32)

        t_arr = self._teacher_onsets[ti]
        if t_arr is not None:
            t_onsets = torch.from_numpy(_pad_arr(t_arr[s:e].astype(np.float32), self._window, 0.0))
            has_t = torch.tensor(1.0, dtype=torch.float32)
        else:
            t_onsets = torch.zeros((self._window, GUITAR_NUM_PITCHES), dtype=torch.float32)
            has_t = torch.tensor(0.0, dtype=torch.float32)

        if self._augment:
            if float(torch.rand(1).item()) < self._aug_cfg.pitch_shift_prob:
                shift = int(torch.randint(1, self._aug_cfg.max_pitch_shift_semitones + 1, (1,)).item())
                hcqt, bp, targets, onsets, offsets = shift_pitch_up_semitones_v3(
                    hcqt, bp, targets, onsets, offsets, shift, bins_per_semitone=3
                )
                hcqt = _shift_zscore_hcqt_fill(hcqt, shift, bins_per_semitone=3)
                mel = _shift_zscore_logmel_fill(mel, shift, self._mel_cfg)
                t_onsets = shift_pitch_roll_semitones(t_onsets, shift)

            hcqt, bp = _apply_pickup_eq_and_gain(hcqt, bp, self._aug_cfg)
            hcqt = _apply_nylon_and_mic_augment(hcqt, self._aug_cfg)
            hcqt, mel = _apply_synced_mel_and_spec_aug(hcqt, mel, self._aug_cfg)

        pitch_roll = targets_to_pitch_roll(targets)
        pitch_onsets = targets_to_pitch_onsets(targets, onsets)
        return hcqt, mel, bp, targets, onsets, offsets, pitch_roll, pitch_onsets, t_onsets, has_t
