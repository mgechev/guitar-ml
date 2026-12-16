"""50 Hz HCQT + Basic Pitch caching, fret-consistent pitch shift, and windowed dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from guitar_ml.config import MAX_FRET, SILENT_CLASS
from guitar_ml.data.basic_pitch import BasicPitchExtractor, GUITAR_NUM_PITCHES
from guitar_ml.data.dataset import _load_track_notes
from guitar_ml.data.guitarset import TrackRecord
from guitar_ml.data.hcqt import HcqtConfig, extract_hcqt_from_file
from guitar_ml.data.targets import notes_to_onset_frames, notes_to_tab_frames

MIN_HCQT_FRAMES: int = 40  # Keep short clips >= 0.8s at 50 Hz


@dataclass(frozen=True)
class CachedHcqtTrack:
    """In-memory 50 Hz HCQT, Basic Pitch, frame-target, and onset-target arrays."""

    track_id: str
    hcqt: np.ndarray  # [T, 6, 144] float16
    basic_pitch: np.ndarray  # [T, 98] float16
    targets: np.ndarray  # [T, 6] int64
    onsets: np.ndarray  # [T, 6] float32


def load_or_cache_hcqt_tracks(
    tracks: tuple[TrackRecord, ...],
    cache_dir: Path,
    hcqt_config: HcqtConfig,
    bp_extractor: BasicPitchExtractor,
    description: str = "Preparing 50 Hz HCQT+BP",
) -> tuple[CachedHcqtTrack, ...]:
    """Extract and cache aligned 50 Hz HCQT, Basic Pitch, frame targets, and onset targets."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached: list[CachedHcqtTrack] = []

    for record in tqdm(tracks, desc=description, leave=False):
        cache_file = cache_dir / f"{record.track_id}.npz"
        if cache_file.exists():
            item = _read_hcqt_cache(record.track_id, cache_file)
        else:
            item = _compute_and_cache_hcqt(record, cache_file, hcqt_config, bp_extractor)
        cached.append(item)
    return tuple(cached)


def _read_hcqt_cache(track_id: str, cache_file: Path) -> CachedHcqtTrack:
    with np.load(cache_file) as data:
        return CachedHcqtTrack(
            track_id=track_id,
            hcqt=data["hcqt"],
            basic_pitch=data["basic_pitch"],
            targets=data["targets"],
            onsets=data["onsets"],
        )


def _compute_and_cache_hcqt(
    record: TrackRecord,
    cache_file: Path,
    hcqt_config: HcqtConfig,
    bp_extractor: BasicPitchExtractor,
) -> CachedHcqtTrack:
    hcqt = extract_hcqt_from_file(record.audio_path, hcqt_config)
    bp = bp_extractor.extract_from_file(record.audio_path)
    min_frames = min(len(hcqt), len(bp))
    hcqt = hcqt[:min_frames].astype(np.float16)
    bp = bp[:min_frames].astype(np.float16)

    notes = _load_track_notes(record.annotation_path)
    targets = notes_to_tab_frames(notes, min_frames, hcqt_config.frame_rate_hz)
    onsets = notes_to_onset_frames(notes, min_frames, hcqt_config.frame_rate_hz)

    np.savez_compressed(
        cache_file, hcqt=hcqt, basic_pitch=bp, targets=targets, onsets=onsets
    )
    return CachedHcqtTrack(record.track_id, hcqt, bp, targets, onsets)


def shift_pitch_up_semitones(
    hcqt: torch.Tensor,
    basic_pitch: torch.Tensor,
    targets: torch.Tensor,
    onsets: torch.Tensor,
    semitones: int,
    bins_per_semitone: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply exact fret-consistent upward pitch shift directly in HCQT + BasicPitch space."""
    if semitones <= 0:
        return hcqt, basic_pitch, targets, onsets

    bin_shift = semitones * bins_per_semitone
    shifted_hcqt = torch.zeros_like(hcqt)
    shifted_hcqt[:, :, bin_shift:] = hcqt[:, :, :-bin_shift]

    shifted_bp = torch.zeros_like(basic_pitch)
    n_p = GUITAR_NUM_PITCHES
    shifted_bp[:, semitones:n_p] = basic_pitch[:, : n_p - semitones]
    shifted_bp[:, n_p + semitones :] = basic_pitch[:, n_p : 2 * n_p - semitones]

    active = targets != SILENT_CLASS
    new_frets = targets + semitones
    overflow = active & (new_frets > MAX_FRET)
    shifted_targets = torch.where(active & ~overflow, new_frets, torch.full_like(targets, SILENT_CLASS))
    shifted_onsets = torch.where(overflow, torch.zeros_like(onsets), onsets)
    return shifted_hcqt, shifted_bp, shifted_targets, shifted_onsets


class HcqtWindowDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
):
    """50 Hz windowed dataset with fret-consistent pitch shift and pickup-EQ augmentation."""

    def __init__(
        self,
        tracks: tuple[CachedHcqtTrack, ...],
        window_frames: int = 200,
        hop_frames: int = 80,
        augment: bool = False,
        bins_per_semitone: int = 3,
    ) -> None:
        self._tracks = tracks
        self._window_frames = window_frames
        self._augment = augment
        self._bins_per_semitone = bins_per_semitone
        self._windows = _build_hcqt_windows(tracks, window_frames, hop_frames)

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        track_idx, start = self._windows[index]
        track = self._tracks[track_idx]
        end = start + self._window_frames

        hcqt = track.hcqt[start:end].astype(np.float32, copy=True)
        bp = track.basic_pitch[start:end].astype(np.float32, copy=True)
        targets = track.targets[start:end].copy()
        onsets = track.onsets[start:end].copy()

        if len(hcqt) < self._window_frames:
            hcqt, bp, targets, onsets = _pad_hcqt_window(
                hcqt, bp, targets, onsets, self._window_frames
            )

        hcqt_t = torch.from_numpy(hcqt)
        bp_t = torch.from_numpy(bp)
        tgt_t = torch.from_numpy(targets)
        ons_t = torch.from_numpy(onsets)

        if self._augment:
            hcqt_t, bp_t, tgt_t, ons_t = _augment_hcqt_sample(
                hcqt_t, bp_t, tgt_t, ons_t, self._bins_per_semitone
            )
        return hcqt_t, bp_t, tgt_t, ons_t


def _pad_hcqt_window(
    hcqt: np.ndarray,
    bp: np.ndarray,
    targets: np.ndarray,
    onsets: np.ndarray,
    window_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pad = window_frames - len(hcqt)
    return (
        np.pad(hcqt, ((0, pad), (0, 0), (0, 0))),
        np.pad(bp, ((0, pad), (0, 0))),
        np.pad(targets, ((0, pad), (0, 0)), constant_values=SILENT_CLASS),
        np.pad(onsets, ((0, pad), (0, 0))),
    )


def _augment_hcqt_sample(
    hcqt: torch.Tensor,
    bp: torch.Tensor,
    targets: torch.Tensor,
    onsets: torch.Tensor,
    bins_per_semitone: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if float(torch.rand(1).item()) < 0.50:
        shift = int(torch.randint(1, 4, (1,)).item())
        hcqt, bp, targets, onsets = shift_pitch_up_semitones(
            hcqt, bp, targets, onsets, shift, bins_per_semitone
        )

    num_bins = hcqt.size(-1)
    slope = float(torch.empty(1).uniform_(-0.35, 0.35).item())
    offset = float(torch.empty(1).uniform_(-0.20, 0.20).item())
    tilt = torch.linspace(-slope, slope, num_bins, dtype=hcqt.dtype).view(1, 1, -1)
    hcqt = hcqt + tilt + offset

    if float(torch.rand(1).item()) < 0.30:
        width = int(torch.randint(4, 15, (1,)).item())
        pos = int(torch.randint(0, max(1, num_bins - width), (1,)).item())
        hcqt[:, :, pos : pos + width] = 0.0

    return hcqt, bp, targets, onsets


def _build_hcqt_windows(
    tracks: tuple[CachedHcqtTrack, ...],
    window_frames: int,
    hop_frames: int,
) -> tuple[tuple[int, int], ...]:
    windows: list[tuple[int, int]] = []
    for idx, track in enumerate(tracks):
        n = len(track.hcqt)
        if n < MIN_HCQT_FRAMES:
            continue
        if n < window_frames:
            windows.append((idx, 0))
            continue
        for start in range(0, n - window_frames + 1, hop_frames):
            windows.append((idx, start))
    return tuple(windows)
