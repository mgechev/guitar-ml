"""Download ALL high-alignment Standard-E xavriley/GAPS real mic'd nylon tracks with human tabs."""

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
import soundfile as sf

from guitar_ml.data.gaps_parser import align_gaps_musicxml_to_midi

HF_BASE = "https://huggingface.co/datasets/xavriley/GAPS/resolve/main"
TARGET_SR = 25_600
REUSE_AUDIO_DIR = Path("data/gaps_pitch/audio_25k6")


def fetch_bytes(rel_path: str, timeout: int = 60) -> bytes:
    """Download raw bytes from the Hugging Face GAPS dataset repository."""
    url = f"{HF_BASE}/{rel_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "guitar-ml"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _load_audio_25k6(tid: str) -> np.ndarray:
    """Download & resample audio to 25.6 kHz mono."""
    wav_b = fetch_bytes(f"audio/{tid}.wav", timeout=120)
    wav, sr = sf.read(io.BytesIO(wav_b), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != TARGET_SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)
    return wav


def process_candidate(row: dict[str, str], out_dir: Path) -> dict[str, Any] | None:
    """Validate XML+MIDI Standard-E tab alignment, then persist trimmed 25.6 kHz audio + JSON."""
    tid = row["id"]
    split = row["split"]
    wav_out = out_dir / "audio_25k6" / f"{tid}.wav"
    lbl_out = out_dir / "labels" / f"{tid}.json"
    if wav_out.exists() and lbl_out.exists():
        meta = json.loads(lbl_out.read_text())
        return {
            "id": tid,
            "split": split,
            "notes": len(meta["notes"]),
            "duration": meta["duration"],
            "cached": True,
        }

    try:
        xml_b = fetch_bytes(f"musicxml/{tid}.xml", timeout=25)
        mid_b = fetch_bytes(f"midi/{tid}.mid", timeout=25)
        sp_b = fetch_bytes(f"syncpoints/{tid}.json", timeout=25)
        aligned, std_ratio, match_ratio = align_gaps_musicxml_to_midi(xml_b, mid_b, json.loads(sp_b))
        if std_ratio < 0.96 or match_ratio < 0.85 or len(aligned) < 40:
            return None

        wav = _load_audio_25k6(tid)
        t_min = max(0.0, min(n["start"] for n in aligned) - 1.0)
        t_max = min(len(wav) / TARGET_SR, max(n["end"] for n in aligned) + 1.0)
        if t_max - t_min < 15.0:
            return None

        wav_trim = wav[int(t_min * TARGET_SR) : int(t_max * TARGET_SR)]
        trimmed_notes = [
            {
                "start": round(n["start"] - t_min, 4),
                "end": round(n["end"] - t_min, 4),
                "string": n["string"],
                "fret": n["fret"],
                "midi": n["midi"],
            }
            for n in aligned
            if n["start"] >= t_min and n["end"] <= t_max
        ]

        sf.write(wav_out, wav_trim, TARGET_SR, subtype="PCM_16")
        lbl_payload = {
            "id": tid,
            "split": split,
            "performer": row.get("performer_name", ""),
            "title": row.get("title", ""),
            "duration": round(len(wav_trim) / TARGET_SR, 2),
            "std_ratio": round(std_ratio, 4),
            "match_ratio": round(match_ratio, 4),
            "notes": trimmed_notes,
        }
        lbl_out.write_text(json.dumps(lbl_payload))
        return {
            "id": tid,
            "split": split,
            "notes": len(trimmed_notes),
            "duration": lbl_payload["duration"],
            "match": round(match_ratio, 3),
        }
    except Exception as exc:
        print(f"  [skip {tid}] {exc}", flush=True)
        return None


def _select_pool(rows: list[dict[str, str]], split_name: str) -> list[dict[str, str]]:
    pool: list[tuple[float, float, dict[str, str]]] = []
    for r in rows:
        if r.get("split") != split_name:
            continue
        try:
            fm = float(r.get("f-measure") or 0)
            dur = float(r.get("duration") or 0)
        except ValueError:
            continue
        if fm >= 0.60 and 15.0 <= dur <= 600.0:
            pool.append((fm, dur, r))
    pool.sort(key=lambda x: (-x[0], x[1]))
    return [x[2] for x in pool]


def _run_pool(pool: list[dict[str, str]], out_dir: Path, label: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(process_candidate, r, out_dir) for r in pool]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                results.append(res)
                if not res.get("cached") or len(results) % 25 == 0:
                    print(
                        f"  [{label} {len(results)}] {res['id']} · {res['duration']:.1f}s · "
                        f"{res['notes']} notes (match={res.get('match', 'cached')})",
                        flush=True,
                    )
    results.sort(key=lambda x: x["id"])
    return results


def main() -> None:
    out_dir = Path("data/gaps")
    (out_dir / "audio_25k6").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    # Preserve original 8 test track IDs so benchmark comparisons stay 100% apples-to-apples
    orig_test_ids: list[str] = []
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        old_m = json.loads(manifest_path.read_text())
        orig_test_ids = [e["id"] for e in old_m.get("test", [])]

    csv_text = fetch_bytes("gaps_metadata_with_splits.csv").decode("utf-8", errors="replace")
    rows = list(csv.DictReader(io.StringIO(csv_text)))

    train_pool = _select_pool(rows, "train")
    test_pool = _select_pool(rows, "test")
    print(f"Scanning FULL GAPS corpus: train={len(train_pool)}, test={len(test_pool)}", flush=True)

    kept_test_full = _run_pool(test_pool, out_dir, "test")
    kept_train = _run_pool(train_pool, out_dir, "train")

    by_id = {e["id"]: e for e in kept_test_full}
    kept_test_orig = [by_id[tid] for tid in orig_test_ids if tid in by_id] or kept_test_full

    manifest = {
        "train": kept_train,
        "test": kept_test_orig,
        "test_full": kept_test_full,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    tr_min = sum(r["duration"] for r in kept_train) / 60.0
    te_min = sum(r["duration"] for r in kept_test_orig) / 60.0
    te_full_min = sum(r["duration"] for r in kept_test_full) / 60.0
    print(
        f"\nDONE! Saved FULL Standard-E GAPS Nylon:\n"
        f"  train     = {len(kept_train)} tracks ({tr_min:.1f} min)\n"
        f"  test (8)  = {len(kept_test_orig)} tracks ({te_min:.1f} min)\n"
        f"  test_full = {len(kept_test_full)} tracks ({te_full_min:.1f} min)",
        flush=True,
    )


if __name__ == "__main__":
    main()
