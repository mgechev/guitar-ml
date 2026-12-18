"""Parallel 50 Hz HCQT + BasicPitch + 20 ms Log-Mel cacher for new GAPS (173+18) and Guitar-TECHS (312)."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from guitar_ml.data.basic_pitch import BasicPitchExtractor, DEFAULT_BASIC_PITCH_ONNX
from guitar_ml.data.dataset import _load_track_notes
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.features import load_mono_audio
from guitar_ml.data.gaps import _align_bp_to_frames, load_gaps_notes
from guitar_ml.data.guitartechs import discover_guitartechs_tracks, parse_guitartechs_midi
from guitar_ml.data.hcqt import HcqtConfig, compute_hcqt, extract_hcqt_from_file
from guitar_ml.data.logmel import LogMelConfig, compute_logmel, load_or_cache_logmel
from guitar_ml.data.physical_ir import apply_physical_chain
from guitar_ml.data.targets import notes_to_onset_frames, notes_to_tab_frames


def _cache_standard_job(job: tuple[str, str, str, str, str, str]) -> tuple[str, int, bool]:
    tid, wav_str, lbl_str, kind, hcqt_dir_str, mel_dir_str = job
    hcqt_file = Path(hcqt_dir_str) / f"{tid}.npz"
    mel_file = Path(mel_dir_str) / f"{tid}.npy"
    if hcqt_file.exists() and mel_file.exists():
        with np.load(hcqt_file) as d:
            return tid, int(d["hcqt"].shape[0]), True

    hcqt_cfg = HcqtConfig()
    mel_cfg = LogMelConfig()
    wav_path = Path(wav_str)
    lbl_path = Path(lbl_str)

    if hcqt_file.exists():
        with np.load(hcqt_file) as d:
            num_frames = int(d["hcqt"].shape[0])
    else:
        bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=hcqt_cfg.frame_rate_hz)
        hcqt = extract_hcqt_from_file(wav_path, hcqt_cfg)
        num_frames = int(hcqt.shape[0])
        bp_raw = bp_ext.extract_from_file(wav_path)
        bp_aligned = _align_bp_to_frames(bp_raw, num_frames)

        if kind == "gaps_json":
            notes = load_gaps_notes(lbl_path)
        elif kind == "guitartechs_mid":
            notes = parse_guitartechs_midi(lbl_path)
        else:
            notes = _load_track_notes(lbl_path)
        targets = notes_to_tab_frames(notes, num_frames, hcqt_cfg.frame_rate_hz)
        onsets = notes_to_onset_frames(notes, num_frames, hcqt_cfg.frame_rate_hz)
        np.savez_compressed(
            hcqt_file,
            hcqt=hcqt.astype(np.float16),
            basic_pitch=bp_aligned.astype(np.float16),
            targets=targets,
            onsets=onsets,
        )

    if not mel_file.exists():
        load_or_cache_logmel(tid, wav_path, num_frames, Path(mel_dir_str), mel_cfg)
    return tid, num_frames, False


def _cache_ir_amp_job(job: tuple[str, str, str, int, str, str]) -> tuple[str, int, bool]:
    tid, wav_str, lbl_str, seed, hcqt_dir_str, mel_dir_str = job
    hcqt_file = Path(hcqt_dir_str) / f"{tid}.npz"
    mel_file = Path(mel_dir_str) / f"{tid}.npy"
    if hcqt_file.exists() and mel_file.exists():
        with np.load(hcqt_file) as d:
            return tid, int(d["hcqt"].shape[0]), True

    hcqt_cfg = HcqtConfig()
    mel_cfg = LogMelConfig()
    wav = load_mono_audio(Path(wav_str), hcqt_cfg.sample_rate)
    aug_wav = apply_physical_chain(wav, mode="amp_room", sr=hcqt_cfg.sample_rate, seed=seed)

    hcqt = compute_hcqt(aug_wav, hcqt_cfg)
    num_frames = int(hcqt.shape[0])
    import librosa
    from guitar_ml.data.basic_pitch import BASIC_PITCH_SR
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=hcqt_cfg.frame_rate_hz)
    wav_22k = librosa.resample(aug_wav, orig_sr=hcqt_cfg.sample_rate, target_sr=BASIC_PITCH_SR).astype(np.float32)
    bp_raw = bp_ext.extract_from_array(wav_22k, duration_sec=len(aug_wav) / hcqt_cfg.sample_rate)
    bp_aligned = _align_bp_to_frames(bp_raw, num_frames)

    notes = _load_track_notes(Path(lbl_str))
    targets = notes_to_tab_frames(notes, num_frames, hcqt_cfg.frame_rate_hz)
    onsets = notes_to_onset_frames(notes, num_frames, hcqt_cfg.frame_rate_hz)
    np.savez_compressed(
        hcqt_file,
        hcqt=hcqt.astype(np.float16),
        basic_pitch=bp_aligned.astype(np.float16),
        targets=targets,
        onsets=onsets,
    )
    mel = compute_logmel(aug_wav, mel_cfg)[:num_frames].astype(np.float16)
    if len(mel) < num_frames:
        mel = np.vstack([mel, np.zeros((num_frames - len(mel), mel_cfg.n_mels), dtype=np.float16)])
    np.save(mel_file, mel)
    return tid, num_frames, False


def main() -> None:
    hcqt_dir = Path("data/cache_hcqt_50hz")
    mel_dir = Path("data/cache_logmel_50hz")
    hcqt_dir.mkdir(parents=True, exist_ok=True)
    mel_dir.mkdir(parents=True, exist_ok=True)

    std_jobs: list[tuple[str, str, str, str, str, str]] = []
    seen: set[str] = set()

    # 1. ALL 173 train + 18 test_full real human-tabbed GAPS nylon tracks
    gaps_m = json.loads(Path("data/gaps/manifest.json").read_text())
    for split in ("train", "test", "test_full"):
        for e in gaps_m.get(split, []):
            gid = e["id"]
            tid = f"gaps_{gid}"
            if tid in seen:
                continue
            seen.add(tid)
            wav = Path("data/gaps/audio_25k6") / f"{gid}.wav"
            lbl = Path("data/gaps/labels") / f"{gid}.json"
            if wav.exists() and lbl.exists():
                std_jobs.append((tid, str(wav), str(lbl), "gaps_json", str(hcqt_dir), str(mel_dir)))

    # 2. Guitar-TECHS DI + Mic'd Amp + Room Exo (chords, scales, music, techniques)
    for r in discover_guitartechs_tracks(Path("data/guitartechs"), perspectives=("di", "amp", "exo")):
        if r.track_id not in seen:
            seen.add(r.track_id)
            std_jobs.append((r.track_id, str(r.audio_path), str(r.midi_path), "guitartechs_mid", str(hcqt_dir), str(mel_dir)))

    todo_std = [
        j for j in std_jobs
        if not ((hcqt_dir / f"{j[0]}.npz").exists() and (mel_dir / f"{j[0]}.npy").exists())
    ]
    print(f"v8 HCQT+BP+LogMel cache: total={len(std_jobs)}, to_compute={len(todo_std)}", flush=True)

    t0 = time.perf_counter()
    if todo_std:
        done, mins = 0, 0.0
        with ProcessPoolExecutor(max_workers=4) as ex:
            for tid, nf, _ in ex.map(_cache_standard_job, todo_std):
                done += 1
                mins += nf / 50.0 / 60.0
                if done % 30 == 0 or done == len(todo_std):
                    print(f"  [std {done}/{len(todo_std)}] {tid} · {mins:.1f} min · {time.perf_counter()-t0:.0f}s", flush=True)

    # 3. Physical 12" Amp-Cab + Room IR on EGDB DI train (199 tracks -> directly targets EGSet12!)
    ir_jobs: list[tuple[str, str, str, int, str, str]] = []
    ir_ids: list[str] = []
    for idx, r in enumerate(discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI")):
        if r.player_id != "egdb_train":
            continue
        tid = f"ir_amp_{r.track_id}"
        ir_ids.append(tid)
        if not ((hcqt_dir / f"{tid}.npz").exists() and (mel_dir / f"{tid}.npy").exists()):
            ir_jobs.append((tid, str(r.audio_path), str(r.annotation_path), 1000 + idx, str(hcqt_dir), str(mel_dir)))

    (hcqt_dir / "ir_amp_manifest.json").write_text(json.dumps({"train": ir_ids}, indent=2))
    print(f"v8 Physical Amp-IR EGDB tracks: to_compute={len(ir_jobs)}/{len(ir_ids)}", flush=True)
    if ir_jobs:
        done, mins = 0, 0.0
        with ProcessPoolExecutor(max_workers=4) as ex:
            for tid, nf, _ in ex.map(_cache_ir_amp_job, ir_jobs):
                done += 1
                mins += nf / 50.0 / 60.0
                if done % 40 == 0 or done == len(ir_jobs):
                    print(f"  [ir {done}/{len(ir_jobs)}] {tid} · {mins:.1f} min · {time.perf_counter()-t0:.0f}s", flush=True)

    print(f"DONE v8 HCQT+BP+LogMel caching in {time.perf_counter()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
