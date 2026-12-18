"""Storage, resampling, and fretboard diff engine for live acoustic debug captures."""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from guitar_ml.config import MAX_FRET, NUM_STRINGS, STANDARD_TUNING_MIDI

TARGET_CAPTURE_SR: int = 25_600

GUIDED_DRILLS: tuple[dict[str, Any], ...] = (
    {"id": "open_e4", "label": "Open High e (0)", "category": "Open Strings", "frets": [None, None, None, None, None, 0]},
    {"id": "b5_e4", "label": "High e on B-5 (Unison Test)", "category": "Unison Pairs", "frets": [None, None, None, None, 5, None]},
    {"id": "open_b3", "label": "Open B (0)", "category": "Open Strings", "frets": [None, None, None, None, 0, None]},
    {"id": "g4_b3", "label": "B3 on G-4 (Unison Test)", "category": "Unison Pairs", "frets": [None, None, None, 4, None, None]},
    {"id": "open_e2", "label": "Open Low E (0)", "category": "Open Strings", "frets": [0, None, None, None, None, None]},
    {"id": "chord_em", "label": "Em Open (0-2-2-0-0-0)", "category": "Open Chords", "frets": [0, 2, 2, 0, 0, 0]},
    {"id": "chord_am", "label": "Am Open (x-0-2-2-1-0)", "category": "Open Chords", "frets": [None, 0, 2, 2, 1, 0]},
    {"id": "chord_c", "label": "C Major (x-3-2-0-1-0)", "category": "Open Chords", "frets": [None, 3, 2, 0, 1, 0]},
    {"id": "chord_g", "label": "G Major (3-2-0-0-0-3)", "category": "Open Chords", "frets": [3, 2, 0, 0, 0, 3]},
    {"id": "chord_d", "label": "D Major (x-x-0-2-3-2)", "category": "Open Chords", "frets": [None, None, 0, 2, 3, 2]},
    {"id": "chord_f", "label": "F Barre (1-3-3-2-1-1)", "category": "Barre Chords", "frets": [1, 3, 3, 2, 1, 1]},
    {"id": "chord_bm", "label": "Bm Barre (x-2-4-4-3-2)", "category": "Barre Chords", "frets": [None, 2, 4, 4, 3, 2]},
)


@dataclass(frozen=True)
class FretDiffSummary:
    """Structured per-string diff between expected and predicted 6-string voicings."""

    per_string: tuple[dict[str, Any], ...]
    exact_matches: int
    same_pitch_wrong_string: int
    missed: int
    false_positives: int
    string_f1: float
    pitch_f1: float


def compute_fretboard_diff(
    expected: list[int | None],
    predicted: list[int | None],
) -> FretDiffSummary:
    """Compare expected vs predicted 6-string voicings, flagging same-pitch string shifts."""
    exp_midis = {
        STANDARD_TUNING_MIDI[s] + int(f)
        for s, f in enumerate(expected[:NUM_STRINGS])
        if f is not None and 0 <= int(f) <= MAX_FRET
    }
    pred_midis = {
        STANDARD_TUNING_MIDI[s] + int(f)
        for s, f in enumerate(predicted[:NUM_STRINGS])
        if f is not None and 0 <= int(f) <= MAX_FRET
    }

    rows: list[dict[str, Any]] = []
    exact = wrong_str = missed = fp = 0
    for s in range(NUM_STRINGS):
        ef = expected[s] if s < len(expected) else None
        pf = predicted[s] if s < len(predicted) else None
        if ef is None and pf is None:
            status = "silent"
        elif ef == pf:
            status = "match"
            exact += 1
        elif ef is not None and pf is None:
            status = "missed"
            missed += 1
        elif ef is None and pf is not None:
            p_midi = STANDARD_TUNING_MIDI[s] + int(pf)
            if p_midi in exp_midis:
                status = "wrong_string_same_pitch"
                wrong_str += 1
            else:
                status = "false_positive"
                fp += 1
        else:
            p_midi = STANDARD_TUNING_MIDI[s] + int(pf)
            if p_midi in exp_midis:
                status = "wrong_string_same_pitch"
                wrong_str += 1
            else:
                status = "wrong_fret"
                fp += 1
                missed += 1
        rows.append({"string": s, "expected": ef, "predicted": pf, "status": status})

    exp_count = sum(1 for f in expected[:NUM_STRINGS] if f is not None)
    pred_count = sum(1 for f in predicted[:NUM_STRINGS] if f is not None)
    string_f1 = (2.0 * exact / (exp_count + pred_count)) if (exp_count + pred_count) > 0 else 1.0
    pitch_tp = len(exp_midis & pred_midis)
    pitch_f1 = (2.0 * pitch_tp / (len(exp_midis) + len(pred_midis))) if (exp_midis or pred_midis) else 1.0
    return FretDiffSummary(
        per_string=tuple(rows),
        exact_matches=exact,
        same_pitch_wrong_string=wrong_str,
        missed=missed,
        false_positives=fp,
        string_f1=round(string_f1, 4),
        pitch_f1=round(pitch_f1, 4),
    )


def _resample_wav_bytes_to_25k6(raw_wav: bytes) -> tuple[np.ndarray, float]:
    """Decode uploaded WAV bytes and resample to 25.6 kHz mono float32."""
    wav, sr = sf.read(io.BytesIO(raw_wav), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != TARGET_CAPTURE_SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_CAPTURE_SR).astype(np.float32)
    duration = float(len(wav)) / TARGET_CAPTURE_SR
    return wav, duration


def _decode_data_url_bytes(data_url: str) -> bytes | None:
    if not data_url or "," not in data_url:
        return None
    _, b64 = data_url.split(",", 1)
    return base64.b64decode(b64)


class CaptureStore:
    """Manages custom acoustic/webcam debug takes in `data/custom_captures/`."""

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root_dir(self) -> Path:
        return self._root

    def _safe_take_dir(self, take_id: str) -> Path | None:
        if not take_id or "/" in take_id or "\\" in take_id or ".." in take_id:
            return None
        path = (self._root / take_id).resolve()
        if path.parent != self._root.resolve():
            return None
        return path

    def save_take(
        self,
        audio_bytes: bytes,
        payload: dict[str, Any],
        video_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        """Persist resampled 25.6 kHz WAV, optional WebM video, onset JPEGs, and labels.json."""
        stamp = time.strftime("%Y%m%d_%H%M%S")
        guitar = "".join(c for c in str(payload.get("guitar_type", "acoustic")).lower() if c.isalnum() or c == "_")[:24]
        take_id = f"{stamp}_{guitar or 'guitar'}"
        take_dir = self._root / take_id
        suffix = 1
        while take_dir.exists():
            take_id = f"{stamp}_{guitar}_{suffix}"
            take_dir = self._root / take_id
            suffix += 1
        frames_dir = take_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        wav_25k6, duration = _resample_wav_bytes_to_25k6(audio_bytes)
        sf.write(take_dir / "audio_25k6.wav", wav_25k6, TARGET_CAPTURE_SR, subtype="PCM_16")

        has_video = False
        if video_bytes:
            (take_dir / "video.webm").write_bytes(video_bytes)
            has_video = True

        saved_snapshots: list[dict[str, Any]] = []
        for idx, snap in enumerate(payload.get("onset_snapshots", [])):
            img_bytes = _decode_data_url_bytes(str(snap.get("image_data_url", "")))
            if not img_bytes:
                continue
            fname = f"onset_{idx:03d}.jpg"
            (frames_dir / fname).write_bytes(img_bytes)
            saved_snapshots.append(
                {
                    "index": idx,
                    "t": round(float(snap.get("t", 0.0)), 3),
                    "image": f"frames/{fname}",
                    "predicted_frets": snap.get("predicted_frets"),
                    "expected_frets": snap.get("expected_frets"),
                    "symbol": snap.get("symbol", "—"),
                }
            )

        meta = {
            "id": take_id,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "guitar_type": payload.get("guitar_type", "nylon_acoustic"),
            "mic_notes": payload.get("mic_notes", ""),
            "mode": payload.get("mode", "free_play"),
            "drill_id": payload.get("drill_id"),
            "decoder": payload.get("decoder", "v9_ensemble"),
            "duration": round(duration, 2),
            "sample_rate": TARGET_CAPTURE_SR,
            "has_video": has_video,
            "target_frets": payload.get("target_frets"),
            "predicted_notes": payload.get("predicted_notes", []),
            "notes": payload.get("verified_notes", []),
            "verified": bool(payload.get("verified_notes")),
            "onset_snapshots": saved_snapshots,
        }
        (take_dir / "labels.json").write_text(json.dumps(meta, indent=2))
        return meta

    def list_takes(self) -> list[dict[str, Any]]:
        """List saved takes newest-first for the debug history sidebar."""
        items: list[dict[str, Any]] = []
        for lbl in sorted(self._root.glob("*/labels.json"), reverse=True):
            try:
                data = json.loads(lbl.read_text())
                items.append(
                    {
                        "id": data["id"],
                        "created_at": data.get("created_at", ""),
                        "guitar_type": data.get("guitar_type", ""),
                        "mode": data.get("mode", ""),
                        "duration": data.get("duration", 0.0),
                        "has_video": data.get("has_video", False),
                        "verified": data.get("verified", False),
                        "num_snapshots": len(data.get("onset_snapshots", [])),
                        "num_notes": len(data.get("notes", [])),
                    }
                )
            except Exception:
                continue
        return items

    def get_take(self, take_id: str) -> dict[str, Any] | None:
        take_dir = self._safe_take_dir(take_id)
        if take_dir is None or not (take_dir / "labels.json").exists():
            return None
        return json.loads((take_dir / "labels.json").read_text())

    def resolve_take_asset(self, take_id: str, rel_path: str) -> Path | None:
        take_dir = self._safe_take_dir(take_id)
        if take_dir is None:
            return None
        asset = (take_dir / rel_path).resolve()
        if not str(asset).startswith(str(take_dir.resolve())) or not asset.is_file():
            return None
        return asset

    def update_verified_notes(
        self,
        take_id: str,
        verified_notes: list[dict[str, Any]],
        onset_snapshots: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        """Persist human/visual-verified tab labels for an existing saved take."""
        take_dir = self._safe_take_dir(take_id)
        if take_dir is None or not (take_dir / "labels.json").exists():
            return None
        lbl_path = take_dir / "labels.json"
        meta = json.loads(lbl_path.read_text())
        meta["notes"] = verified_notes
        meta["verified"] = len(verified_notes) > 0
        if onset_snapshots is not None:
            meta["onset_snapshots"] = onset_snapshots
        lbl_path.write_text(json.dumps(meta, indent=2))
        return meta
