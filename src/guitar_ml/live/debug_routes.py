"""FastAPI router for the /debug acoustic capture, visual onset audit, and tab-diff studio."""

from __future__ import annotations

import asyncio
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from guitar_ml.live.capture_store import GUIDED_DRILLS, CaptureStore, compute_fretboard_diff
from guitar_ml.live.engine import LiveChordEngine


class VerifyTakeRequest(BaseModel):
    """Request body for saving visually audited ground-truth notes on a captured take."""

    verified_notes: list[dict[str, Any]]
    onset_snapshots: list[dict[str, Any]] | None = None


def _extract_onset_clusters(frames: list[dict[str, Any]], min_gap_sec: float = 0.22) -> list[dict[str, Any]]:
    """Group frame timeline into distinct chord/note onset snapshots for visual hand inspection."""
    clusters: list[dict[str, Any]] = []
    last_t = -1.0
    prev_frets: list[int | None] | None = None
    for fr in frames:
        frets = fr.get("frets") or [None] * 6
        if all(f is None for f in frets):
            prev_frets = frets
            continue
        t = float(fr.get("t", 0.0))
        has_onset = any(float(p) >= 0.42 for p in fr.get("onsets", ()))
        changed = frets != prev_frets
        if (has_onset or changed) and (t - last_t >= min_gap_sec):
            clusters.append(
                {
                    "t": round(t, 3),
                    "symbol": fr.get("symbol", "—"),
                    "frets": frets,
                    "notes": fr.get("notes", []),
                    "confidence": fr.get("confidence", 0.0),
                }
            )
            last_t = t
        prev_frets = frets
    return clusters[:40]


def create_debug_router(engine: LiveChordEngine, project_root: Path) -> APIRouter:
    """Create the `/debug` UI and `/api/debug/*` routes for live acoustic capture & visual audit."""
    router = APIRouter()
    store = CaptureStore(project_root / "data/custom_captures")
    web_dir = project_root / "web"

    @router.get("/debug")
    async def debug_page() -> FileResponse:
        return FileResponse(web_dir / "debug.html")

    @router.get("/api/debug/bootstrap")
    async def debug_bootstrap() -> dict[str, Any]:
        return {
            "drills": list(GUIDED_DRILLS),
            "decoders": engine.available_decoders,
            "certainty_modes": engine.available_certainty_modes,
            "takes": store.list_takes(),
            "capture_dir": str(store.root_dir),
        }

    @router.post("/api/debug/analyze_take")
    async def analyze_debug_take(
        audio: UploadFile = File(...),
        decoder: str = Form(default="v9_ensemble"),
        certainty: str = Form(default="balanced"),
        expected_frets_json: str = Form(default=""),
    ) -> dict[str, Any]:
        raw = await audio.read()
        if len(raw) < 1024:
            raise HTTPException(status_code=400, detail="Audio recording is empty or too short.")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)
        try:
            payload = await asyncio.to_thread(engine.analyze_file, tmp_path, f"debug_{tmp_path.stem}", decoder, certainty)
        finally:
            tmp_path.unlink(missing_ok=True)

        data = asdict(payload)
        onsets = _extract_onset_clusters(data["frames"])
        expected_frets = json.loads(expected_frets_json) if expected_frets_json.strip() else None
        if expected_frets is not None:
            for item in onsets:
                item["diff"] = asdict(compute_fretboard_diff(expected_frets, item["frets"]))
        data["onset_clusters"] = onsets
        data["expected_frets"] = expected_frets
        return data

    @router.post("/api/debug/save_take")
    async def save_debug_take(
        audio: UploadFile = File(...),
        payload_json: str = Form(...),
        video: UploadFile | None = File(default=None),
    ) -> dict[str, Any]:
        audio_bytes = await audio.read()
        video_bytes = await video.read() if video is not None else None
        payload = json.loads(payload_json)
        saved = await asyncio.to_thread(store.save_take, audio_bytes, payload, video_bytes)
        return {"take": saved, "takes": store.list_takes()}

    @router.get("/api/debug/takes/{take_id}")
    async def get_debug_take(take_id: str) -> dict[str, Any]:
        take = store.get_take(take_id)
        if take is None:
            raise HTTPException(status_code=404, detail=f"Take not found: {take_id}")
        return take

    @router.post("/api/debug/takes/{take_id}/verify")
    async def verify_debug_take(take_id: str, body: VerifyTakeRequest) -> dict[str, Any]:
        updated = store.update_verified_notes(take_id, body.verified_notes, body.onset_snapshots)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Take not found: {take_id}")
        return {"take": updated, "takes": store.list_takes()}

    @router.get("/api/debug/takes/{take_id}/files/{rel_path:path}")
    async def get_take_file(take_id: str, rel_path: str) -> FileResponse:
        asset = store.resolve_take_asset(take_id, rel_path)
        if asset is None:
            raise HTTPException(status_code=404, detail="Capture asset not found")
        return FileResponse(asset)

    return router
