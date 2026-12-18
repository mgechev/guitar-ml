"""Precompute 50 Hz 20 ms Log-Mel spectrogram caches for all guitar splits + verify TorchLogMel parity."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from guitar_ml.data import discover_guitarset_tracks
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.idmt import discover_idmt_tracks
from guitar_ml.data.logmel import LogMelConfig, TorchLogMel, compute_logmel, load_or_cache_logmel
from scripts.train_v3_transcriber import _discover_egdb_clean_amps, _discover_egset12_tracks


def _worker(args: tuple[str, str, int, str]) -> int:
    tid, wav_str, n_frames, out_str = args
    load_or_cache_logmel(tid, Path(wav_str), n_frames, Path(out_str), LogMelConfig())
    return 1


def main() -> None:
    hcqt_cache = Path("data/cache_hcqt_50hz")
    mel_cache = Path("data/cache_logmel_50hz")
    mel_cache.mkdir(parents=True, exist_ok=True)

    # First verify TorchLogMel ONNX parity against librosa compute_logmel
    wav, sr = sf.read("data/egdb/audio_DI/120.wav", dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    import librosa
    wav_25k6 = librosa.resample(wav, orig_sr=sr, target_sr=25_600)[:51_200].astype(np.float32)
    ref = compute_logmel(wav_25k6)[:100]
    with torch.no_grad():
        tm = TorchLogMel()(torch.from_numpy(wav_25k6).unsqueeze(0), target_frames=100)[0].numpy()
    corr = float(np.corrcoef(ref.ravel(), tm.ravel())[0, 1])
    print(f"TorchLogMel vs librosa corr={corr:.5f} (shape {tm.shape})")

    # Gather every (track_id, audio_path) pair across all 6 datasets
    pairs: list[tuple[str, Path]] = []
    for r in discover_guitarset_tracks(Path("data/guitarset")):
        pairs.append((r.track_id, r.audio_path))
    for r in discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI"):
        pairs.append((r.track_id, r.audio_path))
    for r in _discover_egdb_clean_amps(Path("data/egdb")):
        pairs.append((r.track_id, r.audio_path))
    for r in discover_idmt_tracks(Path("data/idmt_smt_guitar")):
        pairs.append((r.track_id, r.audio_path))
    for r in _discover_egset12_tracks(Path("data/egset12")):
        pairs.append((r.track_id, r.audio_path))
    for ds_dir in (Path("data/gaps"), Path("data/synthtab")):
        mpath = ds_dir / "manifest.json"
        if mpath.exists():
            manifest = json.loads(mpath.read_text())
            for split in ("train", "test"):
                for e in manifest.get(split, []):
                    tid = e["id"]
                    pairs.append((f"gaps_{tid}", ds_dir / "audio_25k6" / f"{tid}.wav"))

    jobs: list[tuple[str, str, int, str]] = []
    for tid, wav_path in pairs:
        if (mel_cache / f"{tid}.npy").exists():
            continue
        npz = hcqt_cache / f"{tid}.npz"
        if not npz.exists() or not wav_path.exists():
            continue
        with np.load(npz) as d:
            n_frames = int(d["hcqt"].shape[0])
        jobs.append((tid, str(wav_path), n_frames, str(mel_cache)))

    print(f"Caching Log-Mel for {len(jobs)} tracks (total pairs={len(pairs)})...")
    if jobs:
        with ProcessPoolExecutor(max_workers=6) as ex:
            done = sum(ex.map(_worker, jobs))
        print(f"Done caching {done} Log-Mel arrays -> {mel_cache}")


if __name__ == "__main__":
    main()
