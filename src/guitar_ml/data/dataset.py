"""PyTorch dataset, leak-free player splits, and disk feature caching."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from guitar_ml.config import AudioConfig, SILENT_CLASS
from guitar_ml.data.egdb import parse_egdb_midi
from guitar_ml.data.features import extract_cqt_from_file
from guitar_ml.data.guitarset import NoteEvent, TrackRecord, load_jams_file
from guitar_ml.data.idmt import parse_idmt_xml
from guitar_ml.data.targets import notes_to_tab_frames

MIN_PAD_TRACK_FRAMES: int = 25  # Keep short clips >= 1.0s at 25 Hz (e.g. IDMT chords)


@dataclass(frozen=True)
class CachedTrack:
    """In-memory feature and target arrays for one preprocessed track."""

    track_id: str
    player_id: str
    features: np.ndarray  # [T, F]
    targets: np.ndarray  # [T, 6]


def split_tracks_by_player(
    tracks: tuple[TrackRecord, ...],
    val_player_id: str,
) -> tuple[tuple[TrackRecord, ...], tuple[TrackRecord, ...]]:
    """Split tracks into train and validation sets by holding out one guitarist."""
    train_tracks = tuple(t for t in tracks if t.player_id != val_player_id)
    val_tracks = tuple(t for t in tracks if t.player_id == val_player_id)
    if not train_tracks or not val_tracks:
        raise ValueError(
            f"Player split '{val_player_id}' produced empty split "
            f"(train={len(train_tracks)}, val={len(val_tracks)})."
        )
    return train_tracks, val_tracks


def load_or_cache_tracks(
    tracks: tuple[TrackRecord, ...],
    cache_dir: Path,
    audio_config: AudioConfig,
    feature_extractor: Callable[[Path], np.ndarray] | None = None,
    frame_rate_hz: float | None = None,
    description: str = "Preparing audio features",
) -> tuple[CachedTrack, ...]:
    """Extract and cache frame features and tab targets for all tracks."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    extractor = feature_extractor or (lambda p: extract_cqt_from_file(p, audio_config))
    rate_hz = frame_rate_hz if frame_rate_hz is not None else audio_config.frame_rate_hz
    cached: list[CachedTrack] = []

    for record in tqdm(tracks, desc=description, leave=False):
        cache_file = cache_dir / f"{record.track_id}.npz"
        if cache_file.exists():
            features, targets = _read_cache_file(cache_file)
        else:
            features, targets = _compute_and_save_track(record, cache_file, extractor, rate_hz)
        cached.append(
            CachedTrack(
                track_id=record.track_id,
                player_id=record.player_id,
                features=features,
                targets=targets,
            )
        )
    return tuple(cached)


def _read_cache_file(cache_file: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(cache_file) as data:
        return data["features"], data["targets"]


def _load_track_notes(annotation_path: Path) -> tuple[NoteEvent, ...]:
    suffix = annotation_path.suffix.lower()
    if suffix == ".jams":
        return load_jams_file(annotation_path)
    if suffix in (".mid", ".midi"):
        return parse_egdb_midi(annotation_path)
    if suffix == ".xml":
        return parse_idmt_xml(annotation_path)
    raise ValueError(f"Unsupported annotation format: {annotation_path.suffix}")


def _compute_and_save_track(
    record: TrackRecord,
    cache_file: Path,
    feature_extractor: Callable[[Path], np.ndarray],
    frame_rate_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    features = feature_extractor(record.audio_path)
    notes = _load_track_notes(record.annotation_path)
    targets = notes_to_tab_frames(notes, len(features), frame_rate_hz)
    np.savez_compressed(cache_file, features=features, targets=targets)
    return features, targets


def merge_cached_tracks(
    primary_tracks: tuple[CachedTrack, ...],
    secondary_tracks: tuple[CachedTrack, ...],
) -> tuple[CachedTrack, ...]:
    """Align and concatenate feature streams from two synchronized track caches."""
    secondary_by_id = {t.track_id: t for t in secondary_tracks}
    merged: list[CachedTrack] = []
    for primary in primary_tracks:
        secondary = secondary_by_id.get(primary.track_id)
        if secondary is None:
            raise ValueError(f"Missing secondary cached track for '{primary.track_id}'.")
        min_frames = min(len(primary.features), len(secondary.features))
        combined = np.concatenate(
            [primary.features[:min_frames], secondary.features[:min_frames]], axis=-1
        )
        merged.append(
            CachedTrack(
                track_id=primary.track_id,
                player_id=primary.player_id,
                features=combined,
                targets=primary.targets[:min_frames],
            )
        )
    return tuple(merged)


class WindowedTabDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Sliding-window dataset yielding fixed-length (features, tab_targets) tensors."""

    def __init__(
        self,
        tracks: tuple[CachedTrack, ...],
        window_frames: int,
        hop_frames: int,
        cqt_bins_to_augment: int = 0,
    ) -> None:
        self._tracks = tracks
        self._window_frames = window_frames
        self._cqt_bins_to_augment = cqt_bins_to_augment
        self._windows = _build_window_index(tracks, window_frames, hop_frames)

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        track_idx, start_frame = self._windows[index]
        track = self._tracks[track_idx]
        end_frame = start_frame + self._window_frames
        feat_slice = track.features[start_frame:end_frame].copy()
        target_slice = track.targets[start_frame:end_frame].copy()

        if len(feat_slice) < self._window_frames:
            feat_slice, target_slice = _pad_window(
                feat_slice, target_slice, self._window_frames
            )

        features_tensor = torch.from_numpy(feat_slice)
        if self._cqt_bins_to_augment > 0:
            features_tensor = _apply_pickup_eq_augmentation(
                features_tensor, self._cqt_bins_to_augment
            )
        return features_tensor, torch.from_numpy(target_slice)


def _pad_window(
    features: np.ndarray,
    targets: np.ndarray,
    window_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    pad_len = window_frames - len(features)
    padded_feat = np.pad(features, ((0, pad_len), (0, 0)), mode="constant")
    padded_tgt = np.pad(
        targets, ((0, pad_len), (0, 0)), mode="constant", constant_values=SILENT_CLASS
    )
    return padded_feat, padded_tgt


def _apply_pickup_eq_augmentation(features: torch.Tensor, cqt_bins: int) -> torch.Tensor:
    """Apply mild random spectral-tilt EQ and gain jitter to the CQT slice only."""
    augmented = features.clone()
    cqt = augmented[:, :cqt_bins]
    slope = float(torch.empty(1).uniform_(-0.35, 0.35).item())
    offset = float(torch.empty(1).uniform_(-0.20, 0.20).item())
    tilt = torch.linspace(-slope, slope, cqt_bins, dtype=cqt.dtype)
    cqt = cqt + tilt.unsqueeze(0) + offset

    if float(torch.rand(1).item()) < 0.35:
        band_width = int(torch.randint(4, 14, (1,)).item())
        band_start = int(torch.randint(0, max(1, cqt_bins - band_width), (1,)).item())
        cqt[:, band_start : band_start + band_width] = 0.0

    augmented[:, :cqt_bins] = cqt
    return augmented


def _build_window_index(
    tracks: tuple[CachedTrack, ...],
    window_frames: int,
    hop_frames: int,
) -> tuple[tuple[int, int], ...]:
    windows: list[tuple[int, int]] = []
    for track_idx, track in enumerate(tracks):
        total_frames = len(track.features)
        if total_frames < MIN_PAD_TRACK_FRAMES:
            continue
        if total_frames < window_frames:
            windows.append((track_idx, 0))
            continue
        for start in range(0, total_frames - window_frames + 1, hop_frames):
            windows.append((track_idx, start))
    return tuple(windows)
