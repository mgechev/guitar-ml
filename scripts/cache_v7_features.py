"""Parallel 50 Hz v7 streaming PCEN feature cacher across all guitar datasets (no BasicPitch)."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from guitar_ml.data import discover_guitarset_tracks
from guitar_ml.data.dataset import _load_track_notes
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.gaps import load_gaps_notes
from guitar_ml.data.guitarset import NoteEvent
from guitar_ml.data.guitartechs import discover_guitartechs_tracks, parse_guitartechs_midi
from guitar_ml.data.idmt import discover_idmt_tracks
from guitar_ml.data.targets import notes_to_onset_frames, notes_to_tab_frames
from guitar_ml.data.v7_features import V7FeatureConfig, extract_v7_features_from_file
from scripts.train_v3_transcriber import _discover_egdb_clean_amps, _discover_egset12_tracks


def _load_notes_by_kind(kind: str, label_path: Path) -> tuple[NoteEvent, ...]:
    if kind == "track":
        return _load_track_notes(label_path)
    if kind == "gaps_json":
        return load_gaps_notes(label_path)
    if kind == "guitartechs_mid":
        return parse_guitartechs_midi(label_path)
    raise ValueError(f"Unknown label kind: {kind}")


def _cache_one(job: tuple[str, str, str, str, str]) -> tuple[str, int, bool]:
    tid, wav_str, lbl_str, kind, out_str = job
    out_file = Path(out_str) / f"{tid}.npz"
    if out_file.exists():
        with np.load(out_file) as d:
            return tid, int(d["hspec"].shape[0]), True

    cfg = V7FeatureConfig()
    hspec, logmel, tone = extract_v7_features_from_file(Path(wav_str), cfg)
    num_frames = int(hspec.shape[0])
    notes = _load_notes_by_kind(kind, Path(lbl_str))
    targets = notes_to_tab_frames(notes, num_frames, cfg.frame_rate_hz).astype(np.int8)
    onsets = notes_to_onset_frames(notes, num_frames, cfg.frame_rate_hz).astype(np.float16)

    np.savez_compressed(
        out_file,
        hspec=hspec.astype(np.float16),
        logmel=logmel.astype(np.float16),
        tone=tone.astype(np.float16),
        targets=targets,
        onsets=onsets,
    )
    return tid, num_frames, False


def _gather_all_jobs(out_dir: Path) -> list[tuple[str, str, str, str, str]]:
    jobs: list[tuple[str, str, str, str, str]] = []
    seen: set[str] = set()

    def add(tid: str, wav: Path, lbl: Path, kind: str) -> None:
        if tid in seen or not wav.exists() or not lbl.exists():
            return
        seen.add(tid)
        jobs.append((tid, str(wav), str(lbl), kind, str(out_dir)))

    for r in discover_guitarset_tracks(Path("data/guitarset")):
        add(r.track_id, r.audio_path, r.annotation_path, "track")
    for r in discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI"):
        add(r.track_id, r.audio_path, r.annotation_path, "track")
    for r in _discover_egdb_clean_amps(Path("data/egdb")):
        add(r.track_id, r.audio_path, r.annotation_path, "track")
    for r in discover_idmt_tracks(Path("data/idmt_smt_guitar")):
        add(r.track_id, r.audio_path, r.annotation_path, "track")
    for r in _discover_egset12_tracks(Path("data/egset12")):
        add(r.track_id, r.audio_path, r.annotation_path, "track")

    for ds_dir in (Path("data/gaps"), Path("data/synthtab")):
        mpath = ds_dir / "manifest.json"
        if not mpath.exists():
            continue
        manifest = json.loads(mpath.read_text())
        for split in ("train", "test", "test_full"):
            for e in manifest.get(split, []):
                tid = e["id"]
                add(f"gaps_{tid}", ds_dir / "audio_25k6" / f"{tid}.wav", ds_dir / "labels" / f"{tid}.json", "gaps_json")

    for r in discover_guitartechs_tracks(Path("data/guitartechs"), perspectives=("di", "amp", "exo")):
        add(r.track_id, r.audio_path, r.midi_path, "guitartechs_mid")

    return jobs


def main() -> None:
    out_dir = Path("data/cache_v7_50hz")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = _gather_all_jobs(out_dir)
    todo = [j for j in jobs if not (out_dir / f"{j[0]}.npz").exists()]
    print(f"v7 PCEN cache: total={len(jobs)} tracks, to_compute={len(todo)}", flush=True)
    if not todo:
        print("All v7 features already cached!", flush=True)
        return

    t0 = time.perf_counter()
    done, total_frames = 0, 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        for tid, nf, _ in ex.map(_cache_one, todo):
            done += 1
            total_frames += nf
            if done % 150 == 0 or done == len(todo):
                print(
                    f"  [{done}/{len(todo)}] {tid} · {total_frames / 50.0 / 60.0:.1f} min "
                    f"· elapsed={time.perf_counter() - t0:.0f}s",
                    flush=True,
                )
    print(f"DONE caching {done} v7 tracks in {time.perf_counter() - t0:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
