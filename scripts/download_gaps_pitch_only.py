"""Download additional GAPS real mic'd nylon train tracks with aligned MIDI pitches (semi-supervised)."""

from __future__ import annotations

import csv
import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

from guitar_ml.data.basic_pitch import GUITAR_MAX_MIDI, GUITAR_MIN_MIDI

HF_BASE = "https://huggingface.co/datasets/xavriley/GAPS/resolve/main"
TARGET_SR = 25_600
MAX_EXTRA_TRACKS = 100


def fetch_bytes(rel_path: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(f"{HF_BASE}/{rel_path}", headers={"User-Agent": "guitar-ml"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def process_pitch_track(row: dict[str, str], out_dir: Path) -> dict[str, Any] | None:
    tid = row["id"]
    wav_out = out_dir / "audio_25k6" / f"{tid}.wav"
    lbl_out = out_dir / "labels" / f"{tid}.json"
    if wav_out.exists() and lbl_out.exists():
        meta = json.loads(lbl_out.read_text())
        return {"id": tid, "duration": meta["duration"], "notes": len(meta["notes"]), "cached": True}

    try:
        mid_b = fetch_bytes(f"midi/{tid}.mid", timeout=30)
        pm = pretty_midi.PrettyMIDI(io.BytesIO(mid_b))
        if not pm.instruments:
            return None
        notes = [
            {"start": round(float(n.start), 4), "end": round(float(n.end), 4), "midi": int(n.pitch)}
            for n in pm.instruments[0].notes
            if GUITAR_MIN_MIDI <= n.pitch <= GUITAR_MAX_MIDI
        ]
        if len(notes) < 60:
            return None

        wav_b = fetch_bytes(f"audio/{tid}.wav", timeout=120)
        wav, sr = sf.read(io.BytesIO(wav_b), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != TARGET_SR:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)

        t_min = max(0.0, min(n["start"] for n in notes) - 1.0)
        t_max = min(len(wav) / TARGET_SR, max(n["end"] for n in notes) + 1.0)
        if t_max - t_min < 20.0:
            return None
        wav_trim = wav[int(t_min * TARGET_SR) : int(t_max * TARGET_SR)]
        trimmed = [
            {"start": round(n["start"] - t_min, 4), "end": round(n["end"] - t_min, 4), "midi": n["midi"]}
            for n in notes
            if n["start"] >= t_min and n["end"] <= t_max
        ]
        sf.write(wav_out, wav_trim, TARGET_SR, subtype="PCM_16")
        dur = round(len(wav_trim) / TARGET_SR, 2)
        lbl_out.write_text(json.dumps({"id": tid, "split": "train", "has_tabs": False, "duration": dur, "notes": trimmed}))
        return {"id": tid, "duration": dur, "notes": len(trimmed)}
    except Exception:
        return None


def main() -> None:
    out_dir = Path("data/gaps_pitch")
    (out_dir / "audio_25k6").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    # Skip tracks already in tabbed data/gaps/manifest.json
    existing_ids: set[str] = set()
    tab_manifest = Path("data/gaps/manifest.json")
    if tab_manifest.exists():
        m = json.loads(tab_manifest.read_text())
        for sp in ("train", "test"):
            for e in m.get(sp, []):
                existing_ids.add(e["id"])

    csv_text = fetch_bytes("gaps_metadata_with_splits.csv").decode("utf-8", errors="replace")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    pool = []
    for r in rows:
        if r.get("split") != "train" or r["id"] in existing_ids:
            continue
        try:
            fm = float(r.get("f-measure") or 0)
            dur = float(r.get("duration") or 0)
        except ValueError:
            continue
        if fm >= 0.72 and 30.0 <= dur <= 240.0:
            pool.append((fm, dur, r))
    pool.sort(key=lambda x: (-x[0], x[1]))
    selected = [x[2] for x in pool[:MAX_EXTRA_TRACKS]]
    print(f"Downloading {len(selected)} extra real mic'd GAPS nylon pitch-only train tracks...")

    kept: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(process_pitch_track, r, out_dir) for r in selected]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                kept.append(res)
                if len(kept) % 15 == 0 or len(kept) == len(selected):
                    print(f"  [{len(kept)}/{len(selected)}] {res['id']} · {res['duration']:.1f}s · {res['notes']} notes", flush=True)

    kept.sort(key=lambda x: x["id"])
    (out_dir / "manifest.json").write_text(json.dumps({"train": kept}, indent=2))
    mins = sum(r["duration"] for r in kept) / 60.0
    print(f"DONE! Downloaded {len(kept)} extra GAPS nylon pitch tracks ({mins:.1f} min) -> data/gaps_pitch/")


if __name__ == "__main__":
    main()
