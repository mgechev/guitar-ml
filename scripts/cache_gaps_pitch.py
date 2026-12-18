"""Cache 50 Hz HCQT, Basic Pitch, 20 ms Log-Mel, and 49-pitch ground truth for GAPS pitch-only tracks."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS
from guitar_ml.data.basic_pitch import (
    BasicPitchExtractor,
    DEFAULT_BASIC_PITCH_ONNX,
    GUITAR_MAX_MIDI,
    GUITAR_MIN_MIDI,
    GUITAR_NUM_PITCHES,
)
from guitar_ml.data.gaps import _align_bp_to_frames
from guitar_ml.data.hcqt import HcqtConfig, extract_hcqt_from_file
from guitar_ml.data.logmel import LogMelConfig, load_or_cache_logmel


def _notes_to_pitch_roll(
    notes: list[dict[str, float | int]],
    num_frames: int,
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert pitch-only MIDI notes into [T, 49] active pitch and onset binary rolls."""
    active = np.zeros((num_frames, GUITAR_NUM_PITCHES), dtype=np.uint8)
    onsets = np.zeros((num_frames, GUITAR_NUM_PITCHES), dtype=np.uint8)
    for note in notes:
        midi = int(note["midi"])
        if not (GUITAR_MIN_MIDI <= midi <= GUITAR_MAX_MIDI):
            continue
        p_idx = midi - GUITAR_MIN_MIDI
        s_frame = max(0, min(num_frames - 1, int(round(float(note["start"]) * fps))))
        e_frame = max(s_frame + 1, min(num_frames, int(round(float(note["end"]) * fps))))
        active[s_frame:e_frame, p_idx] = 1
        onsets[s_frame : min(num_frames, s_frame + 2), p_idx] = 1
    return active, onsets


def _cache_single_track(args: tuple[str, str, str, str]) -> tuple[str, int, bool]:
    """Compute and persist HCQT+BP+pitch_roll (.npz) and Log-Mel (.npy) for one track."""
    tid, gaps_pitch_str, hcqt_dir_str, mel_dir_str = args
    gaps_dir = Path(gaps_pitch_str)
    hcqt_dir = Path(hcqt_dir_str)
    mel_dir = Path(mel_dir_str)

    cache_id = f"gaps_pitch_{tid}"
    npz_path = hcqt_dir / f"{cache_id}.npz"
    mel_path = mel_dir / f"{cache_id}.npy"
    wav_path = gaps_dir / "audio_25k6" / f"{tid}.wav"
    lbl_path = gaps_dir / "labels" / f"{tid}.json"

    if npz_path.exists() and mel_path.exists():
        with np.load(npz_path) as data:
            return cache_id, int(data["hcqt"].shape[0]), True

    hcqt_cfg = HcqtConfig()
    mel_cfg = LogMelConfig()
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=hcqt_cfg.frame_rate_hz)

    hcqt = extract_hcqt_from_file(wav_path, hcqt_cfg)
    num_frames = int(hcqt.shape[0])
    bp_raw = bp_ext.extract_from_file(wav_path)
    bp_aligned = _align_bp_to_frames(bp_raw, num_frames)

    payload = json.loads(lbl_path.read_text())
    pitch_active, pitch_onsets = _notes_to_pitch_roll(
        payload.get("notes", []), num_frames, hcqt_cfg.frame_rate_hz
    )
    targets = np.full((num_frames, NUM_STRINGS), SILENT_CLASS, dtype=np.int64)
    onsets = np.zeros((num_frames, NUM_STRINGS), dtype=np.float32)

    np.savez_compressed(
        npz_path,
        hcqt=hcqt.astype(np.float16),
        basic_pitch=bp_aligned.astype(np.float16),
        targets=targets,
        onsets=onsets,
        pitch_targets=pitch_active,
        pitch_onsets=pitch_onsets,
        has_tabs=np.array(False),
    )
    load_or_cache_logmel(cache_id, wav_path, num_frames, mel_dir, mel_cfg)
    return cache_id, num_frames, False


def main() -> None:
    gaps_pitch_dir = Path("data/gaps_pitch")
    hcqt_dir = Path("data/cache_hcqt_50hz")
    mel_dir = Path("data/cache_logmel_50hz")
    hcqt_dir.mkdir(parents=True, exist_ok=True)
    mel_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((gaps_pitch_dir / "manifest.json").read_text())
    entries = manifest.get("train", [])
    jobs = [(e["id"], str(gaps_pitch_dir), str(hcqt_dir), str(mel_dir)) for e in entries]
    print(f"Caching {len(jobs)} GAPS pitch-only tracks (HCQT + BasicPitch + Log-Mel)...", flush=True)

    t0 = time.perf_counter()
    done, cached, total_frames = 0, 0, 0
    with ProcessPoolExecutor(max_workers=4) as ex:
        for cid, n_frames, was_cached in ex.map(_cache_single_track, jobs):
            done += 1
            cached += int(was_cached)
            total_frames += n_frames
            if done % 15 == 0 or done == len(jobs):
                print(
                    f"  [{done}/{len(jobs)}] {cid} · {total_frames / 50.0 / 60.0:.1f} min "
                    f"· elapsed={time.perf_counter() - t0:.0f}s",
                    flush=True,
                )
    print(f"DONE! Cached {done} tracks ({cached} pre-existing) -> {hcqt_dir} & {mel_dir}", flush=True)


if __name__ == "__main__":
    main()
