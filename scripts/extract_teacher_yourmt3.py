"""Extract offline 50 Hz YourMT3+ teacher pitch + onset soft posteriors for Stage-1 distillation."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
import mt3_infer
from scipy.ndimage import gaussian_filter1d

from guitar_ml.data import discover_guitarset_tracks, split_tracks_by_player
from guitar_ml.data.basic_pitch import GUITAR_MIN_MIDI, GUITAR_NUM_PITCHES
from guitar_ml.data.egdb import discover_egdb_tracks

FPS = 50.0


def _midi_to_soft_pitch_rolls(pm: pretty_midi.PrettyMIDI, num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert YourMT3+ MIDI notes into smooth 50 Hz [T, 49] soft pitch & onset rolls."""
    pitch_roll = np.zeros((num_frames, GUITAR_NUM_PITCHES), dtype=np.float32)
    onset_roll = np.zeros((num_frames, GUITAR_NUM_PITCHES), dtype=np.float32)

    for inst in pm.instruments:
        for note in inst.notes:
            p = note.pitch - GUITAR_MIN_MIDI
            if not (0 <= p < GUITAR_NUM_PITCHES):
                continue
            f0 = max(0, int(round(note.start * FPS)))
            f1 = min(num_frames, max(f0 + 1, int(round(note.end * FPS))))
            if f0 < num_frames:
                pitch_roll[f0:f1, p] = 1.0
                onset_roll[f0, p] = 1.0

    # Light temporal smoothing (sigma=0.8 frames = 16 ms) yields calibrated soft distillation targets
    if num_frames >= 5:
        pitch_roll = np.clip(gaussian_filter1d(pitch_roll, sigma=0.75, axis=0), 0.0, 1.0)
        onset_roll = np.clip(gaussian_filter1d(onset_roll, sigma=0.75, axis=0) * 1.4, 0.0, 1.0)
    return pitch_roll.astype(np.float16), onset_roll.astype(np.float16)


def collect_teacher_jobs(cache_dir: Path) -> list[tuple[str, Path, int]]:
    """Collect (track_id, audio_path, num_frames) for real multi-guitar training tracks."""
    jobs: list[tuple[str, Path, int]] = []

    def add_if_cached(tid: str, audio_path: Path) -> None:
        npz = cache_dir / f"{tid}.npz"
        if not npz.exists() or not audio_path.exists():
            return
        with np.load(npz) as d:
            n_frames = int(d["hcqt"].shape[0])
        jobs.append((tid, audio_path, n_frames))

    # 1. EGDB Clean DI train (199 tracks)
    for rec in discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI"):
        if rec.player_id == "egdb_train":
            add_if_cached(rec.track_id, rec.audio_path)

    # 2. GuitarSet steel acoustic train (300 tracks)
    gs_tr, _ = split_tracks_by_player(discover_guitarset_tracks(Path("data/guitarset")), val_player_id="05")
    for rec in gs_tr:
        add_if_cached(rec.track_id, rec.audio_path)

    # 3. GAPS real mic'd nylon classical train (61 tracks)
    gaps_manifest = Path("data/gaps/manifest.json")
    if gaps_manifest.exists():
        for entry in json.loads(gaps_manifest.read_text()).get("train", []):
            tid = entry["id"]
            add_if_cached(f"gaps_{tid}", Path("data/gaps/audio_25k6") / f"{tid}.wav")

    return jobs


def main() -> None:
    cache_dir = Path("data/cache_hcqt_50hz")
    out_dir = Path("data/cache_teacher_yourmt3")
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = collect_teacher_jobs(cache_dir)
    todo = [j for j in jobs if not (out_dir / f"{j[0]}.npz").exists()]
    print(f"Teacher jobs: total={len(jobs)}, remaining={len(todo)}")
    if not todo:
        print("All YourMT3+ teacher targets already cached!")
        return

    model = mt3_infer.load_model("yourmt3", device="mps")
    t0 = time.perf_counter()

    for idx, (tid, audio_path, num_frames) in enumerate(todo, start=1):
        try:
            wav, sr = sf.read(audio_path, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            mf = model.transcribe(wav, sr=sr)
            buf = io.BytesIO()
            mf.save(file=buf)
            buf.seek(0)
            pm = pretty_midi.PrettyMIDI(buf)
            pitch_f16, onset_f16 = _midi_to_soft_pitch_rolls(pm, num_frames)
            np.savez_compressed(out_dir / f"{tid}.npz", pitch=pitch_f16, onset=onset_f16)
        except Exception as exc:
            print(f"  [skip {tid}] {exc}", flush=True)
        if idx % 25 == 0 or idx == len(todo):
            elapsed = time.perf_counter() - t0
            rate = idx / max(1e-3, elapsed)
            eta = (len(todo) - idx) / max(1e-3, rate)
            print(f"  [{idx}/{len(todo)}] elapsed={elapsed:.0f}s · ETA={eta:.0f}s", flush=True)

    print(f"DONE! Cached YourMT3+ teacher targets in {out_dir}")


if __name__ == "__main__":
    main()
