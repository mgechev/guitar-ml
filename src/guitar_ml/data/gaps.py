"""GAPS (Guitar-Aligned Performance Scores) nylon classical guitar loader and 50 Hz HCQT+BP cache."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from guitar_ml.data.basic_pitch import BasicPitchExtractor
from guitar_ml.data.guitarset import NoteEvent
from guitar_ml.data.hcqt import HcqtConfig, extract_hcqt_from_file
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack, _read_hcqt_cache
from guitar_ml.data.targets import notes_to_onset_frames, notes_to_tab_frames


def load_gaps_notes(label_path: Path) -> tuple[NoteEvent, ...]:
    """Parse aligned GAPS JSON label file into Standard-E NoteEvents."""
    payload = json.loads(label_path.read_text())
    return tuple(
        NoteEvent(
            string_index=int(n["string"]),
            fret=int(n["fret"]),
            midi_pitch=int(n["midi"]),
            onset_sec=float(n["start"]),
            offset_sec=float(n["end"]),
        )
        for n in payload.get("notes", [])
    )


def _align_bp_to_frames(bp_raw: np.ndarray, target_frames: int) -> np.ndarray:
    """Linearly resample [T_bp, 98] Basic Pitch features onto exact 50 Hz HCQT frames."""
    if len(bp_raw) == target_frames:
        return bp_raw.astype(np.float32, copy=False)
    if len(bp_raw) == 0:
        return np.zeros((target_frames, 98), dtype=np.float32)
    src_x = np.arange(len(bp_raw), dtype=np.float32)
    dst_x = np.linspace(0.0, float(len(bp_raw) - 1), target_frames, dtype=np.float32)
    out = np.empty((target_frames, bp_raw.shape[1]), dtype=np.float32)
    for col in range(bp_raw.shape[1]):
        out[:, col] = np.interp(dst_x, src_x, bp_raw[:, col])
    return out


def _compute_and_cache_gaps_track(
    track_id: str,
    audio_path: Path,
    label_path: Path,
    cache_file: Path,
    hcqt_config: HcqtConfig,
    bp_extractor: BasicPitchExtractor,
) -> CachedHcqtTrack:
    hcqt = extract_hcqt_from_file(audio_path, hcqt_config)
    num_frames = hcqt.shape[0]
    bp_raw = bp_extractor.extract_from_file(audio_path)
    bp_aligned = _align_bp_to_frames(bp_raw, num_frames)

    notes = load_gaps_notes(label_path)
    targets = notes_to_tab_frames(notes, num_frames, hcqt_config.frame_rate_hz)
    onsets = notes_to_onset_frames(notes, num_frames, hcqt_config.frame_rate_hz)

    hcqt_f16 = hcqt.astype(np.float16)
    bp_f16 = bp_aligned.astype(np.float16)
    np.savez_compressed(cache_file, hcqt=hcqt_f16, basic_pitch=bp_f16, targets=targets, onsets=onsets)
    return CachedHcqtTrack(
        track_id=f"gaps_{track_id}",
        hcqt=hcqt_f16,
        basic_pitch=bp_f16,
        targets=targets,
        onsets=onsets,
    )


def load_or_cache_gaps_split(
    gaps_dir: Path,
    split: str,
    cache_dir: Path,
    hcqt_config: HcqtConfig,
    bp_extractor: BasicPitchExtractor,
) -> tuple[CachedHcqtTrack, ...]:
    """Load or build 50 Hz HCQT+BP caches for a GAPS nylon split ('train' or 'test')."""
    manifest_path = gaps_dir / "manifest.json"
    if not manifest_path.exists():
        return ()
    manifest = json.loads(manifest_path.read_text())
    entries = manifest.get(split, [])
    cache_dir.mkdir(parents=True, exist_ok=True)

    tracks: list[CachedHcqtTrack] = []
    for entry in tqdm(entries, desc=f"Caching GAPS {split} (50 Hz HCQT+BP)", leave=False):
        tid = entry["id"]
        audio_path = gaps_dir / "audio_25k6" / f"{tid}.wav"
        label_path = gaps_dir / "labels" / f"{tid}.json"
        if not audio_path.exists() or not label_path.exists():
            continue
        cache_file = cache_dir / f"gaps_{tid}.npz"
        if cache_file.exists():
            tracks.append(_read_hcqt_cache(f"gaps_{tid}", cache_file))
        else:
            tracks.append(
                _compute_and_cache_gaps_track(
                    tid, audio_path, label_path, cache_file, hcqt_config, bp_extractor
                )
            )
    return tuple(tracks)
