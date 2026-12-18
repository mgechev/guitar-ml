"""Behavioral tests for the /debug acoustic capture store and fretboard diff engine."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import soundfile as sf

from guitar_ml.live.capture_store import CaptureStore, TARGET_CAPTURE_SR, compute_fretboard_diff


def _make_sine_wav(sr: int = 48_000, duration_sec: float = 0.5) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wav = 0.25 * np.sin(2.0 * np.pi * 329.63 * t)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_fretboard_diff_detects_exact_match_and_same_pitch_wrong_string() -> None:
    # Expected open high e (MIDI 64); model predicted B string 5th fret (also MIDI 64!)
    expected = [None, None, None, None, None, 0]
    predicted = [None, None, None, None, 5, None]

    diff = compute_fretboard_diff(expected, predicted)

    assert diff.exact_matches == 0
    assert diff.same_pitch_wrong_string == 1
    assert diff.missed == 1
    assert diff.pitch_f1 == 1.0
    assert diff.string_f1 == 0.0
    assert diff.per_string[4]["status"] == "wrong_string_same_pitch"
    assert diff.per_string[5]["status"] == "missed"

    exact_diff = compute_fretboard_diff([0, 2, 2, 0, 0, 0], [0, 2, 2, 0, 0, 0])
    assert exact_diff.exact_matches == 6
    assert exact_diff.string_f1 == 1.0
    assert exact_diff.pitch_f1 == 1.0


def test_capture_store_resamples_saves_snapshots_and_guards_paths(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path)
    wav_48k = _make_sine_wav(sr=48_000, duration_sec=0.5)
    fake_jpg = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")

    saved = store.save_take(
        audio_bytes=wav_48k,
        video_bytes=b"fake-webm-bytes",
        payload={
            "guitar_type": "nylon_classical",
            "mode": "free_play",
            "decoder": "v9_ensemble",
            "onset_snapshots": [
                {"t": 0.12, "image_data_url": fake_jpg, "predicted_frets": [None, None, None, None, 5, None], "symbol": "E"}
            ],
        },
    )

    take_id = saved["id"]
    audio_path = store.resolve_take_asset(take_id, "audio_25k6.wav")
    assert audio_path is not None
    info = sf.info(str(audio_path))
    assert info.samplerate == TARGET_CAPTURE_SR
    assert store.resolve_take_asset(take_id, "frames/onset_000.jpg") is not None
    assert store.resolve_take_asset(take_id, "../escape.txt") is None
    assert len(store.list_takes()) == 1

    updated = store.update_verified_notes(
        take_id,
        verified_notes=[{"start": 0.1, "end": 0.45, "string": 5, "fret": 0, "midi": 64}],
    )
    assert updated is not None and updated["verified"] is True
    assert len(updated["notes"]) == 1
