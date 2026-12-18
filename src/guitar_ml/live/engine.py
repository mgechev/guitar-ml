"""Inference engine powering both synced track playback and live CoreAudio streaming."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data import discover_guitarset_tracks
from guitar_ml.data.basic_pitch import (
    BASIC_PITCH_FEATURE_DIM,
    BASIC_PITCH_SR,
    BasicPitchExtractor,
    DEFAULT_BASIC_PITCH_ONNX,
    GUITAR_MIN_MIDI,
    GUITAR_NUM_PITCHES,
)
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.features import load_mono_audio
from guitar_ml.data.hcqt import HcqtConfig, compute_hcqt, extract_hcqt_from_file
from guitar_ml.data.logmel import LogMelConfig, compute_logmel
from guitar_ml.decoding import (
    CERTAINTY_PRESETS,
    ErgonomicDecodeConfig,
    FretboardTrackerConfig,
    decode_ergonomic_frames,
    identify_chord,
    midi_to_note_name,
    stabilize_for_display,
    track_fretboard_path,
)
from guitar_ml.evaluation import extract_tab_note_events
from guitar_ml.live.ensemble_backend import V9DesktopEnsembleBackend
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.hcqt_transcriber import HcqtConformerTranscriber
from guitar_ml.training.trainer import select_device

DEFAULT_V2_CHECKPOINT = Path("checkpoints/v2_hcqt_conformer.pt")
DEFAULT_V3_CHECKPOINT = Path("checkpoints/v3_factorized_conformer.pt")
DEFAULT_EVENT_XA_CHECKPOINT = Path("checkpoints/v2_event_cross_attention.pt")
WINDOW_FRAMES_50HZ: int = 200
CHORD_DEBOUNCE_FRAMES: int = 4  # 80 ms minimum stability for chord progression timeline


@dataclass(frozen=True)
class DemoTrackEntry:
    """Metadata for a held-out guitar recording available in the preview UI."""

    track_id: str
    label: str
    dataset: str
    audio_path: Path


@dataclass(frozen=True)
class TrackAnalysisPayload:
    """Serialized 50 Hz fretboard + chord timeline for synchronized browser playback."""

    track_id: str
    decoder: str
    fps: float
    duration_sec: float
    inference_ms: float
    frames: list[dict[str, Any]]
    progression: list[dict[str, Any]]
    note_events: list[dict[str, Any]]


def _blend_tracker_confidence_logits(
    frame_logits: np.ndarray,
    frets: np.ndarray,
    blended_pitch: np.ndarray,
) -> np.ndarray:
    """Ensure Stage-1 high-certainty pitches retain calibrated softmax confidence for display."""
    out = frame_logits.copy()
    for t in range(len(frets)):
        for s in range(NUM_STRINGS):
            fret = int(frets[t, s])
            if fret == SILENT_CLASS:
                continue
            p_idx = STANDARD_TUNING_MIDI[s] + fret - GUITAR_MIN_MIDI
            if 0 <= p_idx < GUITAR_NUM_PITCHES:
                p = float(np.clip(blended_pitch[t, p_idx], 0.05, 0.98))
                target_logit = float(np.log(p / (1.0 - p)))
                if out[t, s, fret] - out[t, s, SILENT_CLASS] < target_logit:
                    out[t, s, fret] = out[t, s, SILENT_CLASS] + target_logit
    return out


def _compute_hand_centers(frets: np.ndarray) -> np.ndarray:
    """Compute smoothed per-frame fretted hand centroid for SVG fretboard box display."""
    centers = np.full((len(frets),), np.nan, dtype=np.float32)
    ema: float | None = None
    for t in range(len(frets)):
        fretted = [int(f) for f in frets[t] if 0 < int(f) < SILENT_CLASS]
        if fretted:
            mean_f = float(np.mean(fretted))
            ema = mean_f if ema is None else 0.75 * ema + 0.25 * mean_f
        if ema is not None:
            centers[t] = float(ema)
    return centers


def _serialize_note_events(
    frets: np.ndarray,
    onset_probs: np.ndarray,
    fps: float,
) -> list[dict[str, Any]]:
    events = extract_tab_note_events(frets, onset_probs=onset_probs, fps=fps)
    return [
        {
            "s": ev.string_index,
            "f": ev.fret,
            "t": round(ev.onset_sec, 3),
            "end": round(ev.offset_sec, 3),
            "note": midi_to_note_name(ev.midi_pitch, include_octave=True),
        }
        for ev in events
    ]


def _serialize_frame(
    time_sec: float,
    frets: np.ndarray,
    onset_probs: np.ndarray,
    hand_center: float | None,
    confidences: np.ndarray | None = None,
) -> dict[str, Any]:
    chord = identify_chord(frets.tolist())
    active_confs = (
        [float(confidences[s]) for s in range(NUM_STRINGS) if int(frets[s]) != SILENT_CLASS]
        if confidences is not None
        else []
    )
    mean_conf = round(float(np.mean(active_confs)), 2) if active_confs else 0.0
    return {
        "t": round(time_sec, 3),
        "frets": [None if int(f) == SILENT_CLASS else int(f) for f in frets],
        "onsets": [round(float(p), 2) for p in onset_probs],
        "confidence": mean_conf,
        "symbol": chord.symbol,
        "quality": chord.quality,
        "root": chord.root_name,
        "bass": chord.bass_name,
        "notes": list(chord.note_names),
        "span": list(chord.hand_span) if chord.hand_span is not None else None,
        "hand": round(float(hand_center), 1)
        if hand_center is not None and np.isfinite(hand_center)
        else None,
        "strings": [asdict(s) for s in chord.strings],
    }


def _extract_progression(
    frames: list[dict[str, Any]],
    min_stable_frames: int = CHORD_DEBOUNCE_FRAMES,
) -> list[dict[str, Any]]:
    """Collapse 50 Hz frames into a clean chord progression timeline."""
    events: list[dict[str, Any]] = []
    run_symbol = "—"
    run_start = 0
    run_len = 0

    for idx, frame in enumerate(frames):
        sym = frame["symbol"]
        if sym == run_symbol:
            run_len += 1
            continue
        if run_symbol != "—" and run_len >= min_stable_frames:
            _append_progression_event(events, frames[run_start], run_len)
        run_symbol = sym
        run_start = idx
        run_len = 1

    if run_symbol != "—" and run_len >= min_stable_frames:
        _append_progression_event(events, frames[run_start], run_len)
    return events


def _append_progression_event(
    events: list[dict[str, Any]],
    frame: dict[str, Any],
    run_len: int,
) -> None:
    if events and events[-1]["symbol"] == frame["symbol"]:
        events[-1]["duration"] = round(events[-1]["duration"] + run_len * 0.02, 2)
        return
    events.append(
        {
            "t": frame["t"],
            "symbol": frame["symbol"],
            "quality": frame["quality"],
            "frets": frame["frets"],
            "duration": round(run_len * 0.02, 2),
        }
    )


def _discover_demo_catalog(project_root: Path) -> dict[str, DemoTrackEntry]:
    catalog: dict[str, DemoTrackEntry] = {}

    egdb_root = project_root / "data/egdb"
    if (egdb_root / "audio_DI").exists():
        val_di = [
            r for r in discover_egdb_tracks(egdb_root, audio_subdir="audio_DI")
            if r.player_id == "egdb_val"
        ]
        for rec in val_di[:16]:
            catalog[rec.track_id] = DemoTrackEntry(
                track_id=rec.track_id,
                label=f"EGDB Clean DI #{rec.audio_path.stem}",
                dataset="EGDB Clean DI (Held-Out)",
                audio_path=rec.audio_path,
            )

    egset_root = project_root / "data/egset12"
    if egset_root.exists():
        for wav in sorted(egset_root.glob("*.wav"))[:12]:
            tid = f"egset12_{wav.stem}"
            catalog[tid] = DemoTrackEntry(
                track_id=tid,
                label=f"EGSet12 Telecaster · {wav.stem}",
                dataset="EGSet12 Unseen Electric",
                audio_path=wav,
            )

    gs_root = project_root / "data/guitarset"
    if (gs_root / "audio_hex-pickup_debleeded").exists():
        val_gs = [r for r in discover_guitarset_tracks(gs_root) if r.player_id == "05"]
        comp_gs = [r for r in val_gs if "_comp" in r.track_id][:8]
        for rec in comp_gs:
            catalog[rec.track_id] = DemoTrackEntry(
                track_id=rec.track_id,
                label=f"GuitarSet Chords · {rec.track_id}",
                dataset="GuitarSet Acoustic (p05)",
                audio_path=rec.audio_path,
            )
    return catalog


class LiveChordEngine:
    """Manages v2 HCQT-Conformer (+ optional Event Cross-Attention) inference."""

    def __init__(
        self,
        project_root: Path,
        v2_checkpoint: Path = DEFAULT_V2_CHECKPOINT,
        v3_checkpoint: Path = DEFAULT_V3_CHECKPOINT,
        event_xa_checkpoint: Path = DEFAULT_EVENT_XA_CHECKPOINT,
        ergonomic_config: ErgonomicDecodeConfig | None = None,
    ) -> None:
        self._project_root = project_root
        self._device = select_device()
        self._ergonomic_cfg = ergonomic_config or ErgonomicDecodeConfig()
        self._catalog = _discover_demo_catalog(project_root)
        self._analysis_cache: dict[tuple[str, str], TrackAnalysisPayload] = {}

        ckpt_path = project_root / v2_checkpoint
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self._hcqt_cfg = HcqtConfig(**ckpt["hcqt_config"])
        self._conf_cfg = ConformerConfig(**ckpt["conformer_config"])
        self._model = HcqtConformerTranscriber(
            self._hcqt_cfg, self._conf_cfg, aux_pitch_dim=BASIC_PITCH_FEATURE_DIM
        ).to(self._device)
        self._model.load_state_dict(ckpt["state_dict"])
        self._model.eval()

        self._bp = BasicPitchExtractor(
            DEFAULT_BASIC_PITCH_ONNX, target_fps=self._hcqt_cfg.frame_rate_hz
        )
        self._xa_head = self._try_load_event_xa(project_root / event_xa_checkpoint)
        self._v3_model = self._try_load_v3(project_root / v3_checkpoint)
        self._v9_backend = V9DesktopEnsembleBackend.try_load(project_root, self._device)
        self._mel_cfg = self._v9_backend.mel_config if self._v9_backend is not None else LogMelConfig()

    def _try_load_v3(self, path: Path) -> torch.nn.Module | None:
        if not path.exists():
            return None
        from guitar_ml.models.v3_transcriber import FactorizedOnsetsOffsetsTranscriber

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        h_cfg = HcqtConfig(**ckpt["hcqt_config"])
        c_cfg = ConformerConfig(**ckpt["conformer_config"])
        model = FactorizedOnsetsOffsetsTranscriber(
            h_cfg, c_cfg, aux_pitch_dim=BASIC_PITCH_FEATURE_DIM
        ).to(self._device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model

    def _try_load_event_xa(self, path: Path) -> torch.nn.Module | None:
        if not path.exists():
            return None
        from guitar_ml.models.event_cross_attention import (
            EventCrossAttentionConfig,
            EventCrossAttentionHead,
        )

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = EventCrossAttentionConfig(**ckpt["xa_config"])
        head = EventCrossAttentionHead(cfg).to(self._device)
        head.load_state_dict(ckpt["state_dict"])
        head.eval()
        return head

    @property
    def sample_rate(self) -> int:
        return self._hcqt_cfg.sample_rate

    @property
    def available_decoders(self) -> list[dict[str, str]]:
        decoders: list[dict[str, str]] = []
        if self._v9_backend is not None:
            if self._v9_backend.has_full_ensemble:
                decoders.append(
                    {"id": "v9_ensemble", "label": "v9+v8+v6-C 3-Model Ensemble + Beam Tracker (Best Overall · 45ms MPS)"}
                )
            decoders.append(
                {"id": "v9_axial", "label": "v9 2D Harmonic-Axial + Beam Tracker (Fast · 15ms MPS)"}
            )
        if self._v3_model is not None:
            decoders.append(
                {"id": "decoupled_v4", "label": "v4 Decoupled Pitch + Fretboard Tracker (Best Unseen Electric)"}
            )
            decoders.append(
                {"id": "v3_factorized", "label": "v3 Factorized + Offsets"}
            )
        decoders.append({"id": "ergonomic", "label": "v2 + Ergonomic Viterbi"})
        if self._xa_head is not None:
            decoders.append(
                {"id": "cross_attention", "label": "v2 + Event Cross-Attention"}
            )
        decoders.append({"id": "raw_v2", "label": "Raw v2 HCQT-Conformer"})
        return decoders

    def list_demo_tracks(self) -> list[dict[str, str]]:
        return [
            {"track_id": e.track_id, "label": e.label, "dataset": e.dataset}
            for e in self._catalog.values()
        ]

    def get_track_audio_path(self, track_id: str) -> Path | None:
        entry = self._catalog.get(track_id)
        return entry.audio_path if entry is not None else None

    @torch.no_grad()
    def _infer_v3_logits(
        self, hcqt: np.ndarray, bp: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self._v3_model is not None
        fl_c, ol_c, ofl_c, pl_c = [], [], [], []
        for start in range(0, len(hcqt), WINDOW_FRAMES_50HZ):
            h_t = torch.from_numpy(hcqt[start : start + WINDOW_FRAMES_50HZ]).unsqueeze(0).to(self._device)
            b_t = torch.from_numpy(bp[start : start + WINDOW_FRAMES_50HZ]).unsqueeze(0).to(self._device)
            out = self._v3_model(h_t, b_t)
            fl_c.append(out.frame_logits[0].cpu().numpy())
            ol_c.append(out.onset_logits[0].cpu().numpy())
            ofl_c.append(out.offset_logits[0].cpu().numpy())
            pl_c.append(out.pitch_logits[0].cpu().numpy())
        return (
            np.concatenate(fl_c, 0),
            np.concatenate(ol_c, 0),
            np.concatenate(ofl_c, 0),
            np.concatenate(pl_c, 0),
        )

    @property
    def available_certainty_modes(self) -> list[dict[str, str]]:
        return [
            {"id": "high", "label": "Locked · High Certainty (Default)"},
            {"id": "strict", "label": "Ultra-Steady · Most Certain Only"},
            {"id": "balanced", "label": "Balanced · Responsive"},
            {"id": "raw", "label": "Raw · Unfiltered Frames"},
        ]

    def _run_model_and_decode(
        self,
        hcqt: np.ndarray,
        bp: np.ndarray,
        decoder: str,
        certainty: str = "high",
        prev_frets: np.ndarray | None = None,
        hand_center: float | None = None,
        tail_frames: int | None = None,
        logmel: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run model + decoder + certainty stabilizer -> (frets, onset_probs, centers, confs)."""
        if decoder in ("v9_ensemble", "v9_axial") and self._v9_backend is not None and logmel is not None:
            logits = self._v9_backend.predict_logits(
                hcqt,
                bp,
                logmel,
                causal_chunked=(tail_frames is not None),
                use_ensemble=(decoder == "v9_ensemble"),
            )
            if tail_frames is not None and len(logits.frame_logits) > tail_frames:
                from guitar_ml.live.ensemble_backend import EnsembleLogits

                logits = EnsembleLogits(
                    logits.frame_logits[-tail_frames:],
                    logits.onset_logits[-tail_frames:],
                    logits.offset_logits[-tail_frames:],
                    logits.pitch_logits[-tail_frames:],
                )
            raw_frets = self._v9_backend.decode_beam(logits)
            centers = _compute_hand_centers(raw_frets)
            onset_probs = 1.0 / (1.0 + np.exp(-np.clip(logits.onset_logits, -30.0, 30.0)))
            stab_cfg = CERTAINTY_PRESETS.get(certainty, CERTAINTY_PRESETS["high"])
            stabilized = stabilize_for_display(
                logits.frame_logits,
                raw_frets,
                onset_probs=onset_probs,
                config=stab_cfg,
                initial_locked_frets=prev_frets,
            )
            return stabilized.frets, onset_probs, centers, stabilized.confidences

        if decoder in ("v3_factorized", "decoupled_v4") and self._v3_model is not None:
            fl, ol, ofl, pl = self._infer_v3_logits(hcqt, bp)
            offset_p = 1.0 / (1.0 + np.exp(-np.clip(ofl, -30.0, 30.0)))
            onset_p = 1.0 / (1.0 + np.exp(-np.clip(ol, -30.0, 30.0)))
            adjusted = fl.copy()
            release = (offset_p >= 0.35) & (onset_p < 0.45)
            if np.any(release):
                adjusted[release, :SILENT_CLASS] -= 1.8 * offset_p[release, None]
            active_logits = adjusted
            erg_cfg = ErgonomicDecodeConfig(silent_logit_bias=0.15)
        else:
            fl, ol, xl = self._infer_logits(hcqt, bp)
            pl = None
            active_logits = xl if decoder == "cross_attention" and xl is not None else fl
            erg_cfg = self._ergonomic_cfg

        bp_slice = bp
        if tail_frames is not None and len(active_logits) > tail_frames:
            active_logits = active_logits[-tail_frames:]
            ol = ol[-tail_frames:]
            bp_slice = bp[-tail_frames:]
            if pl is not None:
                pl = pl[-tail_frames:]

        if decoder == "decoupled_v4" and pl is not None:
            v3_pitch_p = 1.0 / (1.0 + np.exp(-np.clip(pl, -30.0, 30.0)))
            bp_notes = bp_slice[:, :GUITAR_NUM_PITCHES].astype(np.float32)
            bp_onsets = bp_slice[:, GUITAR_NUM_PITCHES:].astype(np.float32)
            blended_pitch = 0.60 * bp_notes + 0.40 * v3_pitch_p
            raw_frets = track_fretboard_path(
                blended_pitch,
                active_logits,
                onset_probs=bp_onsets,
                config=FretboardTrackerConfig(),
                causal_only=(tail_frames is not None),
            )
            centers = _compute_hand_centers(raw_frets)
            # Align stabilizer logits with Stage-1 pitch confidence so recovered notes stay visible.
            active_logits = _blend_tracker_confidence_logits(active_logits, raw_frets, blended_pitch)
        elif decoder == "raw_v2":
            raw_frets = np.argmax(active_logits, axis=-1).astype(np.int64)
            centers = np.full((len(raw_frets),), np.nan, dtype=np.float32)
        else:
            res = decode_ergonomic_frames(
                active_logits,
                ol,
                config=erg_cfg,
                initial_prev_frets=prev_frets,
                initial_hand_center=hand_center,
            )
            raw_frets, centers = res.frets, res.hand_centers

        onset_probs = 1.0 / (1.0 + np.exp(-np.clip(ol, -30.0, 30.0)))
        stab_cfg = CERTAINTY_PRESETS.get(certainty, CERTAINTY_PRESETS["high"])
        stabilized = stabilize_for_display(
            active_logits,
            raw_frets,
            onset_probs=onset_probs,
            config=stab_cfg,
            initial_locked_frets=prev_frets,
        )
        return stabilized.frets, onset_probs, centers, stabilized.confidences

    @torch.no_grad()
    def _infer_logits(
        self, hcqt: np.ndarray, bp: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        frame_chunks: list[np.ndarray] = []
        onset_chunks: list[np.ndarray] = []
        xa_chunks: list[np.ndarray] = []

        for start in range(0, len(hcqt), WINDOW_FRAMES_50HZ):
            h_t = torch.from_numpy(hcqt[start : start + WINDOW_FRAMES_50HZ]).unsqueeze(0).to(self._device)
            b_t = torch.from_numpy(bp[start : start + WINDOW_FRAMES_50HZ]).unsqueeze(0).to(self._device)
            encoded = self._model.encode(h_t, b_t)
            out = self._model.decode_head(encoded)
            frame_chunks.append(out.frame_logits[0].cpu().numpy())
            onset_chunks.append(out.onset_logits[0].cpu().numpy())
            if self._xa_head is not None:
                refined = self._xa_head.infer_sequence(encoded, out.frame_logits, out.onset_logits)
                xa_chunks.append(refined[0].cpu().numpy())

        xa_logits = np.concatenate(xa_chunks, axis=0) if xa_chunks else None
        return np.concatenate(frame_chunks, axis=0), np.concatenate(onset_chunks, axis=0), xa_logits

    def analyze_file(
        self,
        audio_path: Path,
        track_id: str,
        decoder: str = "v9_ensemble",
        certainty: str = "high",
    ) -> TrackAnalysisPayload:
        """Analyze a full guitar WAV/FLAC into a 50 Hz synchronized chord timeline."""
        cache_key = (track_id, f"{decoder}:{certainty}")
        if track_id in self._catalog and cache_key in self._analysis_cache:
            return self._analysis_cache[cache_key]

        t0 = time.perf_counter()
        mono = load_mono_audio(audio_path, self._hcqt_cfg.sample_rate)
        hcqt = compute_hcqt(mono, self._hcqt_cfg)
        logmel = compute_logmel(mono, self._mel_cfg)
        bp = self._bp.extract_from_file(audio_path)
        n_frames = min(len(hcqt), len(bp), len(logmel))
        frets, onset_probs, hand_centers, confs = self._run_model_and_decode(
            hcqt[:n_frames], bp[:n_frames], decoder, certainty=certainty, logmel=logmel[:n_frames]
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        fps = self._hcqt_cfg.frame_rate_hz
        frames = [
            _serialize_frame(i / fps, frets[i], onset_probs[i], float(hand_centers[i]), confs[i])
            for i in range(n_frames)
        ]
        info = sf.info(str(audio_path))
        payload = TrackAnalysisPayload(
            track_id=track_id,
            decoder=decoder,
            fps=fps,
            duration_sec=float(info.duration),
            inference_ms=round(elapsed_ms, 1),
            frames=frames,
            progression=_extract_progression(frames),
            note_events=_serialize_note_events(frets, onset_probs, fps),
        )
        if track_id in self._catalog:
            self._analysis_cache[cache_key] = payload
        return payload

    def analyze_live_buffer(
        self,
        mono_25k6: np.ndarray,
        decoder: str = "v9_ensemble",
        certainty: str = "high",
        prev_frets: np.ndarray | None = None,
        hand_center: float | None = None,
    ) -> tuple[dict[str, Any], np.ndarray, float | None]:
        """Run real-time inference on a rolling 2.0 s mono buffer at 25.6 kHz."""
        t0 = time.perf_counter()
        rms = float(np.sqrt(np.mean(np.square(mono_25k6[-4096:])) + 1e-12))
        if rms < 0.004:
            silent = np.full((NUM_STRINGS,), SILENT_CLASS, dtype=np.int64)
            snap = _serialize_frame(0.0, silent, np.zeros(NUM_STRINGS), hand_center)
            snap["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            snap["rms"] = round(rms, 4)
            return snap, silent, hand_center

        hcqt = compute_hcqt(mono_25k6, self._hcqt_cfg)
        logmel = compute_logmel(mono_25k6, self._mel_cfg)
        mono_22k = resample_poly(mono_25k6, up=441, down=512).astype(np.float32)
        bp = self._bp.extract_from_array(mono_22k, duration_sec=len(mono_25k6) / self.sample_rate)
        n_frames = min(len(hcqt), len(bp), len(logmel))
        frets, onset_probs, centers, confs = self._run_model_and_decode(
            hcqt[:n_frames],
            bp[:n_frames],
            decoder,
            certainty=certainty,
            prev_frets=prev_frets,
            hand_center=hand_center,
            tail_frames=16,
            logmel=logmel[:n_frames],
        )
        # Use penultimate frame (20 ms lookahead) for cleanest live stability.
        pick = max(0, len(frets) - 2)
        onset_p = onset_probs[pick]
        next_center = float(centers[pick]) if np.isfinite(centers[pick]) else hand_center
        snap = _serialize_frame(0.0, frets[pick], onset_p, next_center, confs[pick])
        snap["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        snap["rms"] = round(rms, 4)
        return snap, frets[pick], next_center

    def _decode_logits(
        self,
        frame_logits: np.ndarray,
        onset_logits: np.ndarray,
        xa_logits: np.ndarray | None,
        decoder: str,
        prev_frets: np.ndarray | None = None,
        hand_center: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        active_logits = (
            xa_logits if decoder == "cross_attention" and xa_logits is not None else frame_logits
        )
        if decoder == "raw_v2":
            frets = np.argmax(active_logits, axis=-1).astype(np.int64)
            return frets, np.full((len(frets),), np.nan, dtype=np.float32)

        result = decode_ergonomic_frames(
            active_logits,
            onset_logits,
            config=self._ergonomic_cfg,
            initial_prev_frets=prev_frets,
            initial_hand_center=hand_center,
        )
        return result.frets, result.hand_centers
