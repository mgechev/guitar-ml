"""Download & cache Drop-D GAPS classical nylon train tracks (+2h real nylon guitar).

Strings 1..5 (A2, D3, G3, B3, E4) are 100% Standard-E. String 0 (D2) notes with midi >= E2
are remapped to Standard-E pitch-equivalent frets (`fret - 2`) so 49-pitch supervision stays
exact while training masks string 0 out of tab/onset/offset losses.
"""

from __future__ import annotations

import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from guitar_ml.data.basic_pitch import BASIC_PITCH_SR, BasicPitchExtractor, DEFAULT_BASIC_PITCH_ONNX
from guitar_ml.data.dataset import NoteEvent
from guitar_ml.data.gaps_parser import DROP_D_OPEN_MIDI, DROP_D_STAFF_TUNINGS, align_gaps_musicxml_to_midi
from guitar_ml.data.hcqt import HcqtConfig, compute_hcqt
from guitar_ml.data.logmel import LogMelConfig, compute_logmel
from guitar_ml.data.targets import notes_to_onset_frames, notes_to_tab_frames
from scripts.download_gaps import TARGET_SR, _load_audio_25k6, _select_pool, fetch_bytes


def _remap_dropd_to_std_e_notes(aligned: list[dict[str, Any]], t_min: float, t_max: float) -> list[dict[str, Any]]:
    """Keep all Standard-E strings (1..5) and Drop-D string-0 notes with pitch >= E2."""
    out: list[dict[str, Any]] = []
    for n in aligned:
        if n["start"] < t_min or n["end"] > t_max:
            continue
        s, f, m = int(n["string"]), int(n["fret"]), int(n["midi"])
        if s == 0:
            if f < 2 or m < 40:
                continue
            f = f - 2
        if 0 <= f <= 19:
            out.append(
                {
                    "start": round(n["start"] - t_min, 4),
                    "end": round(n["end"] - t_min, 4),
                    "string": s,
                    "fret": f,
                    "midi": m,
                }
            )
    return out


def _process_dropd_candidate(row: dict[str, str], out_dir: Path) -> dict[str, Any] | None:
    tid = row["id"]
    wav_out = out_dir / "audio_25k6" / f"{tid}.wav"
    lbl_out = out_dir / "labels" / f"{tid}.json"
    if wav_out.exists() and lbl_out.exists():
        meta = json.loads(lbl_out.read_text())
        return {"id": tid, "notes": len(meta["notes"]), "duration": meta["duration"], "cached": True}

    try:
        xml_b = fetch_bytes(f"musicxml/{tid}.xml", timeout=25)
        mid_b = fetch_bytes(f"midi/{tid}.mid", timeout=25)
        sp_b = fetch_bytes(f"syncpoints/{tid}.json", timeout=25)
        aligned, ratio, match = align_gaps_musicxml_to_midi(
            xml_b, mid_b, json.loads(sp_b), open_midi=DROP_D_OPEN_MIDI, allowed_tunings=DROP_D_STAFF_TUNINGS
        )
        if ratio < 0.96 or match < 0.85 or len(aligned) < 40:
            return None

        wav = _load_audio_25k6(tid)
        t_min = max(0.0, min(n["start"] for n in aligned) - 1.0)
        t_max = min(len(wav) / TARGET_SR, max(n["end"] for n in aligned) + 1.0)
        if t_max - t_min < 15.0:
            return None

        notes = _remap_dropd_to_std_e_notes(aligned, t_min, t_max)
        if len(notes) < 35:
            return None

        wav_trim = wav[int(t_min * TARGET_SR) : int(t_max * TARGET_SR)]
        sf.write(wav_out, wav_trim, TARGET_SR, subtype="PCM_16")
        payload = {
            "id": tid,
            "tuning": "drop_d",
            "duration": round(len(wav_trim) / TARGET_SR, 2),
            "match_ratio": round(match, 4),
            "notes": notes,
        }
        lbl_out.write_text(json.dumps(payload))
        return {"id": tid, "notes": len(notes), "duration": payload["duration"], "match": round(match, 3)}
    except Exception as exc:
        print(f"  [skip {tid}] {exc}", flush=True)
        return None


def _cache_features(entries: list[dict[str, Any]], out_dir: Path) -> list[str]:
    hcqt_dir, mel_dir = Path("data/cache_hcqt_50hz"), Path("data/cache_logmel_50hz")
    hcqt_dir.mkdir(parents=True, exist_ok=True)
    mel_dir.mkdir(parents=True, exist_ok=True)
    hcfg, mcfg = HcqtConfig(), LogMelConfig()
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=50.0)
    cached_ids: list[str] = []

    for i, e in enumerate(entries, 1):
        tid = e["id"]
        cache_id = f"gaps_dropd_{tid}"
        h_out, m_out = hcqt_dir / f"{cache_id}.npz", mel_dir / f"{cache_id}.npy"
        if h_out.exists() and m_out.exists():
            cached_ids.append(cache_id)
            continue

        wav, sr = sf.read(out_dir / "audio_25k6" / f"{tid}.wav", dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        hcqt = compute_hcqt(wav, hcfg).astype(np.float16)
        num_frames = hcqt.shape[0]
        wav_bp = librosa.resample(wav, orig_sr=sr, target_sr=BASIC_PITCH_SR) if sr != BASIC_PITCH_SR else wav
        bp = bp_ext.extract_from_array(wav_bp, duration_sec=len(wav) / sr)[:num_frames].astype(np.float16)
        if bp.shape[0] < num_frames:
            bp = np.pad(bp, ((0, num_frames - bp.shape[0]), (0, 0)))

        raw_notes = json.loads((out_dir / "labels" / f"{tid}.json").read_text())["notes"]
        notes = [
            NoteEvent(
                string_index=int(n["string"]),
                fret=int(n["fret"]),
                midi_pitch=int(n["midi"]),
                onset_sec=float(n["start"]),
                offset_sec=float(n["end"]),
            )
            for n in raw_notes
        ]
        targets = notes_to_tab_frames(notes, num_frames, hcfg.frame_rate_hz).astype(np.uint8)
        onsets = notes_to_onset_frames(notes, num_frames, hcfg.frame_rate_hz).astype(np.uint8)
        np.savez_compressed(h_out, hcqt=hcqt, basic_pitch=bp, targets=targets, onsets=onsets)

        mel = compute_logmel(wav, mcfg)[:num_frames].astype(np.float16)
        if mel.shape[0] < num_frames:
            mel = np.pad(mel, ((0, num_frames - mel.shape[0]), (0, 0)), constant_values=-1.5)
        np.save(m_out, mel)
        cached_ids.append(cache_id)
        if i % 10 == 0 or i == len(entries):
            print(f"  Cached {i}/{len(entries)} Drop-D GAPS tracks", flush=True)
    return cached_ids


def main() -> None:
    out_dir = Path("data/gaps_dropd")
    (out_dir / "audio_25k6").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    std_m = json.loads(Path("data/gaps/manifest.json").read_text())
    have = {e["id"] for k in ("train", "test", "test_full") for e in std_m.get(k, [])}
    csv_text = fetch_bytes("gaps_metadata_with_splits.csv").decode("utf-8", errors="replace")
    pool = [r for r in _select_pool(list(csv.DictReader(io.StringIO(csv_text))), "train") if r["id"] not in have]
    print(f"Scanning {len(pool)} unrecovered GAPS train candidates for Drop-D...", flush=True)

    kept: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_process_dropd_candidate, r, out_dir) for r in pool]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                kept.append(res)
                print(f"  [drop-d {len(kept)}] {res['id']} · {res['duration']:.1f}s · {res['notes']} notes", flush=True)

    kept.sort(key=lambda x: x["id"])
    cached_ids = _cache_features(kept, out_dir)
    manifest = {"train": kept, "cache_ids": cached_ids}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    tot_min = sum(e["duration"] for e in kept) / 60.0
    print(f"\nDONE! Recovered & cached {len(kept)} Drop-D GAPS nylon train tracks ({tot_min:.1f} min)!", flush=True)


if __name__ == "__main__":
    main()
