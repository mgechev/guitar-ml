"""v6 multi-resolution dataset supporting tabbed + pitch-only tracks, Log-Mel, and YourMT3+ teacher."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS
from guitar_ml.data.basic_pitch import GUITAR_NUM_PITCHES
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack, _build_hcqt_windows
from guitar_ml.data.logmel import LogMelConfig, shift_logmel_semitones
from guitar_ml.data.targets import targets_to_offset_frames
from guitar_ml.data.v3_dataset import (
    V3AugmentConfig,
    _apply_nylon_and_mic_augment,
    _apply_pickup_eq_and_gain,
    _apply_spec_augment,
    shift_pitch_up_semitones_v3,
)
from guitar_ml.training.v6_losses import shift_pitch_roll_semitones, targets_to_pitch_roll


@dataclass(frozen=True)
class PitchOnlyTrack:
    """Cached 50 Hz track with exact MIDI pitch roll but no string/fret tab annotations."""

    track_id: str
    hcqt: np.ndarray  # [T, H, F] float16
    basic_pitch: np.ndarray  # [T, 98] float16
    pitch_targets: np.ndarray  # [T, 49] uint8


def load_cached_gaps_pitch_tracks(
    gaps_pitch_dir: Path,
    cache_dir: Path,
) -> tuple[PitchOnlyTrack, ...]:
    """Load pre-cached pitch-only GAPS nylon tracks from `data/cache_hcqt_50hz`."""
    manifest_path = gaps_pitch_dir / "manifest.json"
    if not manifest_path.exists():
        return ()
    manifest = json.loads(manifest_path.read_text())
    tracks: list[PitchOnlyTrack] = []
    for entry in manifest.get("train", []):
        cache_id = f"gaps_pitch_{entry['id']}"
        npz_path = cache_dir / f"{cache_id}.npz"
        if not npz_path.exists():
            continue
        with np.load(npz_path) as data:
            tracks.append(
                PitchOnlyTrack(
                    track_id=cache_id,
                    hcqt=data["hcqt"],
                    basic_pitch=data["basic_pitch"],
                    pitch_targets=data["pitch_targets"],
                )
            )
    return tuple(tracks)


def _pad_array(arr: np.ndarray, window: int, fill: float = 0.0) -> np.ndarray:
    if len(arr) >= window:
        return arr[:window]
    pad_shape = (window - len(arr),) + arr.shape[1:]
    return np.concatenate([arr, np.full(pad_shape, fill, dtype=arr.dtype)], axis=0)


def _augment_logmel(mel: Tensor, cfg: V3AugmentConfig) -> Tensor:
    """Apply matched gain, noise, and SpecAugment frequency/time masking to [T, 64] Log-Mel."""
    out = mel + float(torch.empty(1).uniform_(-0.30, 0.30).item()) + torch.randn_like(mel) * 0.07
    num_frames, num_mels = out.shape
    if float(torch.rand(1).item()) < cfg.freq_mask_prob:
        width = int(torch.randint(2, 9, (1,)).item())
        pos = int(torch.randint(0, max(1, num_mels - width + 1), (1,)).item())
        out[:, pos : pos + width] = 0.0
    if float(torch.rand(1).item()) < cfg.time_mask_prob and num_frames >= cfg.time_mask_min_width:
        t_width = int(torch.randint(cfg.time_mask_min_width, cfg.time_mask_max_width + 1, (1,)).item())
        t_pos = int(torch.randint(0, max(1, num_frames - t_width + 1), (1,)).item())
        out[t_pos : t_pos + t_width] = 0.0
    return out


def _build_mixed_windows(
    tab_tracks: tuple[CachedHcqtTrack, ...],
    pitch_tracks: tuple[PitchOnlyTrack, ...],
    window: int,
    hop_tab: int,
    hop_pitch: int,
) -> list[tuple[bool, int, int]]:
    """Return list of `(is_tabbed, track_index, start_frame)` windows."""
    windows: list[tuple[bool, int, int]] = [
        (True, ti, s) for ti, s in _build_hcqt_windows(tab_tracks, window, hop_tab)
    ]
    for ti, tr in enumerate(pitch_tracks):
        n_frames = int(tr.hcqt.shape[0])
        if n_frames <= window:
            windows.append((False, ti, 0))
            continue
        for s in range(0, n_frames - window + 1, hop_pitch):
            windows.append((False, ti, s))
        if (n_frames - window) % hop_pitch != 0:
            windows.append((False, ti, n_frames - window))
    return windows


class V6SemiSupervisedDataset(Dataset):
    """Windowed HCQT + Log-Mel + BasicPitch dataset mixing tabbed and pitch-only tracks."""

    def __init__(
        self,
        tab_tracks: tuple[CachedHcqtTrack, ...],
        pitch_tracks: tuple[PitchOnlyTrack, ...],
        mel_dir: Path,
        teacher_dir: Path,
        window_frames: int = 200,
        hop_frames: int = 180,
        pitch_hop_frames: int = 240,
        augment: bool = False,
        dual_res: bool = False,
        mel_config: LogMelConfig = LogMelConfig(),
        augment_config: V3AugmentConfig | None = None,
    ) -> None:
        self._tab_tracks = tab_tracks
        self._pitch_tracks = pitch_tracks
        self._window = window_frames
        self._augment = augment
        self._dual_res = dual_res
        self._mel_cfg = mel_config
        self._aug_cfg = augment_config or V3AugmentConfig(pitch_shift_prob=0.50)
        self._offsets = tuple(targets_to_offset_frames(t.targets) for t in tab_tracks)
        self._windows = _build_mixed_windows(
            tab_tracks, pitch_tracks, window_frames, hop_frames, pitch_hop_frames
        )
        self._tab_mels = self._load_mels([t.track_id for t in tab_tracks], mel_dir)
        self._pitch_mels = self._load_mels([t.track_id for t in pitch_tracks], mel_dir)
        self._teachers = self._load_teachers([t.track_id for t in tab_tracks], teacher_dir)

    def _load_mels(self, track_ids: list[str], mel_dir: Path) -> list[np.ndarray | None]:
        if not self._dual_res:
            return [None] * len(track_ids)
        return [
            np.load(mel_dir / f"{tid}.npy") if (mel_dir / f"{tid}.npy").exists() else None
            for tid in track_ids
        ]

    def _load_teachers(self, track_ids: list[str], teacher_dir: Path) -> list[np.ndarray | None]:
        out: list[np.ndarray | None] = []
        for tid in track_ids:
            tf = teacher_dir / f"{tid}.npz"
            if tf.exists():
                with np.load(tf) as data:
                    out.append(data["pitch"])
            else:
                out.append(None)
        return out

    @property
    def num_teacher_tracks(self) -> int:
        return sum(1 for t in self._teachers if t is not None)

    def __len__(self) -> int:
        return len(self._windows)

    def _load_mel_window(self, mel_arr: np.ndarray | None, start: int, end: int) -> Tensor:
        if not self._dual_res or mel_arr is None:
            return torch.zeros((self._window, self._mel_cfg.n_mels), dtype=torch.float32)
        return torch.from_numpy(_pad_array(mel_arr[start:end].astype(np.float32), self._window))

    def _apply_synchronized_augment(
        self,
        hcqt: Tensor,
        mel: Tensor,
        bp: Tensor,
        targets: Tensor,
        onsets: Tensor,
        offsets: Tensor,
        pitch_roll: Tensor,
        t_pitch: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        cfg = self._aug_cfg
        if float(torch.rand(1).item()) < cfg.pitch_shift_prob:
            shift = int(torch.randint(1, cfg.max_pitch_shift_semitones + 1, (1,)).item())
            hcqt, bp, targets, onsets, offsets = shift_pitch_up_semitones_v3(
                hcqt, bp, targets, onsets, offsets, shift, bins_per_semitone=3
            )
            pitch_roll = shift_pitch_roll_semitones(pitch_roll, shift)
            t_pitch = shift_pitch_roll_semitones(t_pitch, shift)
            if self._dual_res:
                mel = shift_logmel_semitones(mel, shift, self._mel_cfg)

        hcqt, bp = _apply_pickup_eq_and_gain(hcqt, bp, cfg)
        hcqt = _apply_nylon_and_mic_augment(hcqt, cfg)
        hcqt = _apply_spec_augment(hcqt, cfg)
        if self._dual_res:
            mel = _augment_logmel(mel, cfg)
        return hcqt, mel, bp, targets, onsets, offsets, pitch_roll, t_pitch

    def __getitem__(self, idx: int) -> tuple[Tensor, ...]:
        is_tabbed, ti, s = self._windows[idx]
        e = s + self._window

        if is_tabbed:
            tr = self._tab_tracks[ti]
            hcqt = torch.from_numpy(_pad_array(tr.hcqt[s:e].astype(np.float32), self._window))
            bp = torch.from_numpy(_pad_array(tr.basic_pitch[s:e].astype(np.float32), self._window))
            targets = torch.from_numpy(_pad_array(tr.targets[s:e], self._window, SILENT_CLASS).astype(np.int64))
            onsets = torch.from_numpy(_pad_array(tr.onsets[s:e].astype(np.float32), self._window))
            offsets = torch.from_numpy(_pad_array(self._offsets[ti][s:e].astype(np.float32), self._window))
            pitch_roll = targets_to_pitch_roll(targets)
            mel = self._load_mel_window(self._tab_mels[ti], s, e)
            has_tabs = torch.tensor(1.0, dtype=torch.float32)
            t_arr = self._teachers[ti]
            if t_arr is not None:
                t_pitch = torch.from_numpy(_pad_array(t_arr[s:e].astype(np.float32), self._window))
                has_t = torch.tensor(1.0, dtype=torch.float32)
            else:
                t_pitch = torch.zeros((self._window, GUITAR_NUM_PITCHES), dtype=torch.float32)
                has_t = torch.tensor(0.0, dtype=torch.float32)
        else:
            ptr = self._pitch_tracks[ti]
            hcqt = torch.from_numpy(_pad_array(ptr.hcqt[s:e].astype(np.float32), self._window))
            bp = torch.from_numpy(_pad_array(ptr.basic_pitch[s:e].astype(np.float32), self._window))
            targets = torch.full((self._window, NUM_STRINGS), SILENT_CLASS, dtype=torch.int64)
            onsets = torch.zeros((self._window, NUM_STRINGS), dtype=torch.float32)
            offsets = torch.zeros((self._window, NUM_STRINGS), dtype=torch.float32)
            pitch_roll = torch.from_numpy(_pad_array(ptr.pitch_targets[s:e].astype(np.float32), self._window))
            mel = self._load_mel_window(self._pitch_mels[ti], s, e)
            has_tabs = torch.tensor(0.0, dtype=torch.float32)
            t_pitch = torch.zeros((self._window, GUITAR_NUM_PITCHES), dtype=torch.float32)
            has_t = torch.tensor(0.0, dtype=torch.float32)

        if self._augment:
            hcqt, mel, bp, targets, onsets, offsets, pitch_roll, t_pitch = (
                self._apply_synchronized_augment(
                    hcqt, mel, bp, targets, onsets, offsets, pitch_roll, t_pitch
                )
            )

        return hcqt, mel, bp, targets, onsets, offsets, pitch_roll, has_tabs, t_pitch, has_t
