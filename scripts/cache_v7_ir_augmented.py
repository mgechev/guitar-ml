"""Generate physically convolved Body/Amp-Cab/Room IR augmented tracks in `data/cache_v7_50hz`."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from guitar_ml.data.dataset import _load_track_notes
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.features import load_mono_audio
from guitar_ml.data.gaps import load_gaps_notes
from guitar_ml.data.physical_ir import apply_physical_chain
from guitar_ml.data.targets import notes_to_onset_frames, notes_to_tab_frames
from guitar_ml.data.v7_features import V7FeatureConfig, compute_v7_features


def _process_ir_job(job: tuple[str, str, str, str, str, int, str]) -> tuple[str, int]:
    tid, wav_str, lbl_str, kind, mode, seed, out_str = job
    out_file = Path(out_str) / f"{tid}.npz"
    if out_file.exists():
        with np.load(out_file) as d:
            return tid, int(d["hspec"].shape[0])

    cfg = V7FeatureConfig()
    wav = load_mono_audio(Path(wav_str), cfg.sample_rate)
    aug_wav = apply_physical_chain(wav, mode=mode, sr=cfg.sample_rate, seed=seed)
    hspec, logmel, tone = compute_v7_features(aug_wav, cfg)
    num_frames = int(hspec.shape[0])

    notes = _load_track_notes(Path(lbl_str)) if kind == "track" else load_gaps_notes(Path(lbl_str))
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
    return tid, num_frames


def main() -> None:
    out_dir = Path("data/cache_v7_50hz")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, str, str, str, str, int, str]] = []
    manifest_ids: list[str] = []

    # 1. EGDB Clean DI train (199) -> physical amp + 12" cab IR + room mic (targets EGSet12!)
    for idx, r in enumerate(discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI")):
        if r.player_id != "egdb_train":
            continue
        tid = f"ir_amp_{r.track_id}"
        manifest_ids.append(tid)
        jobs.append((tid, str(r.audio_path), str(r.annotation_path), "track", "amp_room", 1000 + idx, str(out_dir)))

    # 2. GAPS real nylon train (173) -> alternative room RIR + laptop mic HPF (targets blind rooms!)
    gaps_m = json.loads(Path("data/gaps/manifest.json").read_text())
    for idx, e in enumerate(gaps_m.get("train", [])):
        gid = e["id"]
        wav = Path("data/gaps/audio_25k6") / f"{gid}.wav"
        lbl = Path("data/gaps/labels") / f"{gid}.json"
        if wav.exists() and lbl.exists():
            tid = f"ir_room_gaps_{gid}"
            manifest_ids.append(tid)
            jobs.append((tid, str(wav), str(lbl), "gaps_json", "mic_room", 2000 + idx, str(out_dir)))

    # 3. SynthTab (300) -> realistic wooden body IR or amp/cab IR + room RIR
    synth_m_path = Path("data/synthtab/manifest.json")
    if synth_m_path.exists():
        sm = json.loads(synth_m_path.read_text())
        for idx, e in enumerate(sm.get("train", [])):
            sid = e["id"]
            wav = Path("data/synthtab/audio_25k6") / f"{sid}.wav"
            lbl = Path("data/synthtab/labels") / f"{sid}.json"
            if wav.exists() and lbl.exists():
                mode = "body_room" if ("nylon" in sid or "steel" in sid) else "amp_room"
                tid = f"ir_phys_{sid}"
                manifest_ids.append(tid)
                jobs.append((tid, str(wav), str(lbl), "gaps_json", mode, 3000 + idx, str(out_dir)))

    (out_dir / "ir_manifest.json").write_text(json.dumps({"train": manifest_ids}, indent=2))
    todo = [j for j in jobs if not (out_dir / f"{j[0]}.npz").exists()]
    print(f"Physical IR v7 tracks: total={len(jobs)}, to_compute={len(todo)}", flush=True)
    if not todo:
        return

    t0 = time.perf_counter()
    done, total_frames = 0, 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        for tid, nf in ex.map(_process_ir_job, todo):
            done += 1
            total_frames += nf
            if done % 100 == 0 or done == len(todo):
                print(
                    f"  [{done}/{len(todo)}] {tid} · {total_frames / 50.0 / 60.0:.1f} min "
                    f"· elapsed={time.perf_counter() - t0:.0f}s",
                    flush=True,
                )
    print(f"DONE generating {done} physical IR v7 tracks in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
