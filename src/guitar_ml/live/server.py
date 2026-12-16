"""FastAPI + WebSocket server for the real-time Guitar Chord & Fretboard Preview UI."""

from __future__ import annotations

import asyncio
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from guitar_ml.live.engine import LiveChordEngine


def list_audio_input_devices() -> list[dict[str, Any]]:
    """Return available CoreAudio / system input devices for live guitar capture."""
    devices: list[dict[str, Any]] = []
    try:
        for idx, dev in enumerate(sd.query_devices()):
            if int(dev.get("max_input_channels", 0)) > 0:
                devices.append(
                    {
                        "id": idx,
                        "name": str(dev["name"]),
                        "channels": int(dev["max_input_channels"]),
                    }
                )
    except Exception:
        return []
    return devices


def create_app(project_root: Path) -> FastAPI:
    """Create the FastAPI application serving the live chord preview UI and APIs."""
    app = FastAPI(title="guitar-ml Live Chord & Fretboard Preview")
    engine = LiveChordEngine(project_root)
    web_dir = project_root / "web"

    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.get("/api/catalog")
    async def get_catalog() -> dict[str, Any]:
        return {
            "tracks": engine.list_demo_tracks(),
            "decoders": engine.available_decoders,
            "certainty_modes": engine.available_certainty_modes,
            "audio_inputs": list_audio_input_devices(),
        }

    @app.get("/api/audio/{track_id}")
    async def get_audio(track_id: str) -> FileResponse:
        audio_path = engine.get_track_audio_path(track_id)
        if audio_path is None or not audio_path.exists():
            raise HTTPException(status_code=404, detail=f"Track not found: {track_id}")
        return FileResponse(audio_path, media_type="audio/wav")

    @app.get("/api/analyze/{track_id}")
    async def analyze_track(
        track_id: str,
        decoder: str = Query(default="decoupled_v4"),
        certainty: str = Query(default="high"),
    ) -> dict[str, Any]:
        audio_path = engine.get_track_audio_path(track_id)
        if audio_path is None or not audio_path.exists():
            raise HTTPException(status_code=404, detail=f"Track not found: {track_id}")
        payload = await asyncio.to_thread(
            engine.analyze_file, audio_path, track_id, decoder, certainty
        )
        return asdict(payload)

    @app.post("/api/upload")
    async def upload_and_analyze(
        file: UploadFile = File(...),
        decoder: str = Query(default="decoupled_v4"),
        certainty: str = Query(default="high"),
    ) -> dict[str, Any]:
        suffix = Path(file.filename or "recording.wav").suffix or ".wav"
        data = await file.read()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            payload = await asyncio.to_thread(
                engine.analyze_file, tmp_path, f"upload_{tmp_path.stem}", decoder, certainty
            )
            return asdict(payload)
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.websocket("/ws/live")
    async def live_stream(ws: WebSocket) -> None:
        await ws.accept()
        device_raw = ws.query_params.get("device")
        device_id = int(device_raw) if device_raw and device_raw.isdigit() else None
        channel = int(ws.query_params.get("channel", "0"))
        decoder = ws.query_params.get("decoder", "decoupled_v4")
        certainty = ws.query_params.get("certainty", "high")

        sr = engine.sample_rate
        ring = np.zeros(sr * 2, dtype=np.float32)

        def audio_callback(indata: np.ndarray, frames: int, _t: Any, _status: Any) -> None:
            ch = min(channel, indata.shape[1] - 1)
            chunk = indata[:, ch].astype(np.float32)
            ring[:-frames] = ring[frames:]
            ring[-frames:] = chunk

        prev_frets: np.ndarray | None = None
        hand_center: float | None = None
        try:
            with sd.InputStream(
                device=device_id,
                samplerate=sr,
                channels=max(1, channel + 1),
                blocksize=1024,
                dtype="float32",
                callback=audio_callback,
            ):
                while True:
                    buf = ring.copy()
                    snap, prev_frets, hand_center = await asyncio.to_thread(
                        engine.analyze_live_buffer, buf, decoder, certainty, prev_frets, hand_center
                    )
                    await ws.send_json(snap)
                    await asyncio.sleep(0.04)
        except (WebSocketDisconnect, asyncio.CancelledError):
            return
        except Exception as exc:
            await ws.send_json({"error": str(exc)})

    return app
