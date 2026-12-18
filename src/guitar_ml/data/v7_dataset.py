"""v7 cached track container and windowed PyTorch Dataset with synchronized PCEN augmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from guitar_ml.config import SILENT_CLASS
from guitar_ml.data.basic_pitch import GUITAR_NUM_PITCHES
from guitar_ml.data.targets import targets_to_offset_frames
from guitar_ml.data.v7_augment import V7AugmentConfig, augment_v7_sample
from guitar_ml.data.v7_features import V7FeatureConfig
from guitar_ml.training.v6_losses import targets_to_pitch_roll
from guitar_ml.training.v7_losses import build_soft_boundary_targets, targets_to_pitch_onsets


@dataclass(frozen=True)
class V7CachedTrack:
    """In-memory float16 v7 streaming PCEN features + ground-truth fret/onset labels."""

    track_id: str
    hspec: np.ndarray  # [T, 6, 144] float16
    logmel: np.ndarray  # [T, 64] float16
    tone: np.ndarray  # [T, 16] float16
    targets: np.ndarray  # [T, 6] int8/int64
    onsets: np.ndarray  # [T, 6] float16/float32


def load_v7_cached_track(track_id: str, cache_dir: Path) -> V7CachedTrack | None:
    """Load one pre-cached v7 `.npz` track if present."""
    path = cache_dir / f"{track_id}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return V7CachedTrack(
            track_id=track_id,
            hspec=data["hspec"],
            logmel=data["logmel"],
            tone=data["tone"],
            targets=data["targets"],
            onsets=data["onsets"],
        )


def _pad_arr(arr: np.ndarray, window: int, fill: float = 0.0) -> np.ndarray:
    if len(arr) >= window:
        return arr[:window]
    pad_shape = (window - len(arr),) + arr.shape[1:]
    return np.concatenate([arr, np.full(pad_shape, fill, dtype=arr.dtype)], axis=0)


def _build_windows(tracks: tuple[V7CachedTrack, ...], window: int, hop: int) -> list[tuple[int, int]]:
    windows: list[tuple[int, int]] = []
    for ti, tr in enumerate(tracks):
        n = int(tr.hspec.shape[0])
        if n <= window:
            windows.append((ti, 0))
            continue
        for s in range(0, n - window + 1, hop):
            windows.append((ti, s))
        if (n - window) % hop != 0:
            windows.append((ti, n - window))
    return windows


class V7WindowDataset(Dataset):
    """Windowed v7 dataset with Kong soft boundary targets, synced PCEN aug, and teacher onsets."""

    def __init__(
        self,
        tracks: tuple[V7CachedTrack, ...],
        teacher_dir: Path,
        window_frames: int = 200,
        hop_frames: int = 160,
        random_jitter_frames: int = 80,
        augment: bool = False,
        aug_cfg: V7AugmentConfig = V7AugmentConfig(),
        feat_cfg: V7FeatureConfig = V7FeatureConfig(),
    ) -> None:
        self._tracks = tracks
        self._window = window_frames
        self._jitter = random_jitter_frames
        self._augment = augment
        self._aug_cfg = aug_cfg
        self._feat_cfg = feat_cfg
        self._windows = _build_windows(tracks, window_frames, hop_frames)
        # Precompute Kong soft onset & offset boundary targets once per track
        self._soft_onsets = tuple(build_soft_boundary_targets(t.onsets.astype(np.float32), radius=1) for t in tracks)
        self._soft_offsets = tuple(
            build_soft_boundary_targets(targets_to_offset_frames(t.targets), radius=1) for t in tracks
        )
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
        if self._augment and self._jitter > 0 and len(tr.hspec) > self._window:
            delta = int(torch.randint(-self._jitter, self._jitter + 1, (1,)).item())
            s = max(0, min(len(tr.hspec) - self._window, s + delta))
        e = s + self._window

        hspec = torch.from_numpy(_pad_arr(tr.hspec[s:e].astype(np.float32), self._window))
        logmel = torch.from_numpy(_pad_arr(tr.logmel[s:e].astype(np.float32), self._window))
        tone = torch.from_numpy(_pad_arr(tr.tone[s:e].astype(np.float32), self._window))
        targets = torch.from_numpy(_pad_arr(tr.targets[s:e], self._window, SILENT_CLASS).astype(np.int64))
        onsets = torch.from_numpy(_pad_arr(self._soft_onsets[ti][s:e], self._window).astype(np.float32))
        offsets = torch.from_numpy(_pad_arr(self._soft_offsets[ti][s:e], self._window).astype(np.float32))
        pitch_roll = targets_to_pitch_roll(targets)
        pitch_onsets = targets_to_pitch_onsets(targets, onsets)

        t_arr = self._teacher_onsets[ti]
        if t_arr is not None:
            t_onsets = torch.from_numpy(_pad_arr(t_arr[s:e].astype(np.float32), self._window))
            has_t = torch.tensor(1.0, dtype=torch.float32)
        else:
            t_onsets = torch.zeros((self._window, GUITAR_NUM_PITCHES), dtype=torch.float32)
            has_t = torch.tensor(0.0, dtype=torch.float32)

        if self._augment:
            hspec, logmel, tone, targets, onsets, offsets, pitch_roll, pitch_onsets, t_onsets = (
                augment_v7_sample(
                    hspec, logmel, targets, onsets, offsets, pitch_roll, pitch_onsets, t_onsets,
                    self._aug_cfg, self._feat_cfg,
                )
            )

        return hspec, logmel, tone, targets, onsets, offsets, pitch_roll, pitch_onsets, t_onsets, has_t
