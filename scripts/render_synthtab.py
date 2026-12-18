"""Render 300 diverse Standard-E Guitar Pro tracks via FluidSynth across 8 guitar timbres (SynthTab)."""

from __future__ import annotations

import json
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

from guitar_ml.data.alphatex import SymbolicTabTrack, load_alphatex_corpus_from_zip

TARGET_SR = 25_600
CLIP_SEC = 36.0
NUM_CLIPS = 300

SOUNDFONTS = [
    ("gu", Path("data/soundfonts/GeneralUser_GS.sf2")),
    ("ms", Path("data/soundfonts/MuseScore_General.sf3")),
]
# GM clean guitar programs: 24=Nylon, 25=Steel, 26=Jazz Elec, 27=Clean Elec
PROGRAMS = [
    (24, "nylon"),
    (25, "steel"),
    (26, "jazz"),
    (27, "clean"),
]


def _pick_dense_slice(track: SymbolicTabTrack, clip_sec: float) -> list[dict[str, Any]]:
    """Extract the most chord-rich / active ~36s slice from a parsed Guitar Pro track."""
    notes = track.notes
    if not notes:
        return []
    max_t = notes[-1].offset_sec
    best_start = 0.0
    best_score = -1.0
    step = 8.0
    t = 0.0
    while t <= max(0.0, max_t - clip_sec):
        t_end = t + clip_sec
        sl = [n for n in notes if n.onset_sec >= t and n.offset_sec <= t_end]
        if len(sl) >= 40:
            # Reward polyphony + diverse frets (chords and neck positions)
            distinct_frets = len({(n.string_index, n.fret) for n in sl})
            score = len(sl) + 6.0 * distinct_frets
            if score > best_score:
                best_score = score
                best_start = t
        t += step

    t_end = best_start + clip_sec
    out: list[dict[str, Any]] = []
    for n in notes:
        if n.onset_sec >= best_start and n.onset_sec < t_end - 0.15:
            st = max(0.0, n.onset_sec - best_start)
            en = min(clip_sec, max(st + 0.06, n.offset_sec - best_start))
            out.append(
                {
                    "start": round(st, 4),
                    "end": round(en, 4),
                    "string": int(n.string_index),
                    "fret": int(n.fret),
                    "midi": int(n.midi_pitch),
                }
            )
    return out


def _render_one(job: tuple[int, str, list[dict[str, Any]], str, str, int, str, bool]) -> dict[str, Any] | None:
    idx, tid, notes, sf_tag, sf_path, prog, prog_name, use_reverb = job
    out_dir = Path("data/synthtab")
    wav_out = out_dir / "audio_25k6" / f"{tid}.wav"
    lbl_out = out_dir / "labels" / f"{tid}.json"
    if wav_out.exists() and lbl_out.exists():
        meta = json.loads(lbl_out.read_text())
        return {"id": tid, "timbre": f"{sf_tag}_{prog_name}", "duration": meta["duration"], "notes": len(meta["notes"])}

    rng = np.random.default_rng(1000 + idx)
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=prog)
    for n in notes:
        vel = int(np.clip(82 + rng.integers(-16, 18), 45, 115))
        # Subtle human strum micro-timing jitter (±4 ms)
        jitter = float(rng.uniform(-0.004, 0.004))
        st = max(0.0, n["start"] + jitter)
        en = max(st + 0.05, n["end"] + jitter)
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=n["midi"], start=st, end=en))
    pm.instruments.append(inst)

    with tempfile.TemporaryDirectory() as tmp:
        mid_path = Path(tmp) / "in.mid"
        raw_wav = Path(tmp) / "out.wav"
        pm.write(str(mid_path))
        cmd = [
            "fluidsynth", "-ni", "-q",
            "-F", str(raw_wav),
            "-r", str(TARGET_SR),
            "-g", "0.75",
            "-R", "1" if use_reverb else "0",
            "-C", "0",
            sf_path,
            str(mid_path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
        if res.returncode != 0 or not raw_wav.exists():
            return None

        wav, sr = sf.read(raw_wav, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != TARGET_SR:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)

        peak = float(np.max(np.abs(wav)))
        if peak < 1e-4:
            return None
        wav = (wav / peak * float(rng.uniform(0.65, 0.92))).astype(np.float32)
        dur = round(len(wav) / TARGET_SR, 2)
        sf.write(wav_out, wav, TARGET_SR, subtype="PCM_16")
        lbl_out.write_text(
            json.dumps(
                {
                    "id": tid,
                    "split": "train",
                    "timbre": f"{sf_tag}_{prog_name}",
                    "reverb": use_reverb,
                    "duration": dur,
                    "notes": notes,
                }
            )
        )
        return {"id": tid, "timbre": f"{sf_tag}_{prog_name}", "duration": dur, "notes": len(notes)}


def main() -> None:
    out_dir = Path("data/synthtab")
    (out_dir / "audio_25k6").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    print("Parsing clean Standard-E Guitar Pro tracks from data/hf_guitar_tab/data.zip...")
    corpus = load_alphatex_corpus_from_zip(
        Path("data/hf_guitar_tab/data.zip"),
        max_tracks=900,
        min_notes=60,
        prefer_clean=True,
    )
    print(f"Loaded {len(corpus)} candidate Guitar Pro tracks.")

    jobs = []
    for i, tr in enumerate(corpus):
        if len(jobs) >= NUM_CLIPS:
            break
        notes = _pick_dense_slice(tr, CLIP_SEC)
        if len(notes) < 45:
            continue
        sf_tag, sf_path = SOUNDFONTS[len(jobs) % len(SOUNDFONTS)]
        prog, prog_name = PROGRAMS[(len(jobs) // len(SOUNDFONTS)) % len(PROGRAMS)]
        use_reverb = (len(jobs) % 3) != 0
        tid = f"synth_{len(jobs):03d}_{sf_tag}_{prog_name}"
        jobs.append((len(jobs), tid, notes, sf_tag, str(sf_path), prog, prog_name, use_reverb))

    print(f"Rendering {len(jobs)} clips across 8 clean guitar timbres with FluidSynth...")
    kept: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_render_one, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            if r is not None:
                kept.append(r)
                if len(kept) % 50 == 0 or len(kept) == len(jobs):
                    print(f"  rendered {len(kept)}/{len(jobs)} clips...")

    kept.sort(key=lambda x: x["id"])
    (out_dir / "manifest.json").write_text(json.dumps({"train": kept, "test": []}, indent=2))
    mins = sum(r["duration"] for r in kept) / 60.0
    print(f"DONE! Rendered {len(kept)} SynthTab tracks ({mins:.1f} min) -> data/synthtab/")


if __name__ == "__main__":
    main()
