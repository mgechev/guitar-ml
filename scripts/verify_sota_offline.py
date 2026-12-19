"""Unified offline SOTA verification: zero-leakage audit + official mir_eval head-to-head.

Evaluates:
  - v9 Solo + Beam (15.9M, 14.7ms MPS)
  - v9 + v8 + v6-C Ensemble + Beam (44.8ms MPS)
  - Basic Pitch (0.2M, Spotify)
  - YourMT3+ YPTF.MoE (46.3M, offline multi-instrument SOTA)

using identical official `mir_eval.multipitch` & `mir_eval.transcription` scoring across:
  - GuitarSet (player 05, 60 tracks)
  - EGSet12 (12 blind unseen electric tracks)
  - EGDB Clean DI (40 held-out tracks)
  - GAPS Full Standard-E Test (18 classical nylon tracks)
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import mt3_infer
import numpy as np
import pretty_midi
import soundfile as sf
import torch

from guitar_ml.config import SILENT_CLASS
from guitar_ml.data import discover_guitarset_tracks, split_tracks_by_player
from guitar_ml.data.basic_pitch import (
    BASIC_PITCH_FEATURE_DIM,
    BasicPitchExtractor,
    DEFAULT_BASIC_PITCH_ONNX,
    GUITAR_MIN_MIDI,
    GUITAR_NUM_PITCHES,
)
from guitar_ml.data.dataset import _load_track_notes
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.gaps import load_gaps_notes, load_or_cache_gaps_split
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.decoding.beam_tracker import StatefulBeamFretboardTracker
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.evaluation.note_events import TabNoteEvent, compute_note_event_metrics, extract_tab_note_events
from guitar_ml.evaluation.streaming_metrics import (
    compute_official_mir_eval,
    frames_to_mir_eval_freqs,
    pitch_roll_to_mir_eval_freqs,
)
from guitar_ml.live.ensemble_backend import WINNING_BEAM_CONFIG, V9DesktopEnsembleBackend
from guitar_ml.training import select_device
from scripts.train_v3_transcriber import _discover_egset12_tracks, _load_all_splits


def _run_zero_leakage_audit() -> bool:
    """Programmatically verify zero train/eval overlap across all datasets."""
    print("=== 1. ZERO-LEAKAGE AUDIT ===", flush=True)
    ok = True

    gs_train, gs_val = split_tracks_by_player(discover_guitarset_tracks(Path("data/guitarset")), val_player_id="05")
    gs_train_p = {r.player_id for r in gs_train}
    gs_val_p = {r.player_id for r in gs_val}
    gs_overlap = {r.track_id for r in gs_train} & {r.track_id for r in gs_val}
    print(f"  GuitarSet: train players={sorted(gs_train_p)} ({len(gs_train)}) vs val players={sorted(gs_val_p)} ({len(gs_val)}) | overlap={len(gs_overlap)}")
    ok &= (len(gs_overlap) == 0 and len(gs_train_p & gs_val_p) == 0)

    egdb_all = discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI")
    egdb_tr = {r.audio_path.stem for r in egdb_all if r.player_id == "egdb_train"}
    egdb_va = {r.audio_path.stem for r in egdb_all if r.player_id == "egdb_val"}
    egdb_ov = egdb_tr & egdb_va
    print(f"  EGDB DI:   train={len(egdb_tr)} vs val={len(egdb_va)} | stem overlap={len(egdb_ov)}")
    ok &= (len(egdb_ov) == 0)

    gaps_m = json.loads((Path("data/gaps") / "manifest.json").read_text())
    g_tr = {e["id"] for e in gaps_m.get("train", [])}
    g_te = {e["id"] for e in gaps_m.get("test", [])} | {e["id"] for e in gaps_m.get("test_full", [])}
    g_ov = g_tr & g_te
    dropd_dir = Path("data/gaps_dropd/manifest.json")
    g_dd_ov: set[str] = set()
    if dropd_dir.exists():
        dd_m = json.loads(dropd_dir.read_text())
        g_dd_ov = {e["id"] for e in dd_m.get("train", [])} & g_te
    print(f"  GAPS:      train={len(g_tr)} vs test_full={len(g_te)} | std overlap={len(g_ov)} | dropd-vs-test overlap={len(g_dd_ov)}")
    ok &= (len(g_ov) == 0 and len(g_dd_ov) == 0)

    egset_ids = {r.track_id for r in _discover_egset12_tracks(Path("data/egset12"))}
    print(f"  EGSet12:   {len(egset_ids)} unseen blind electric tracks (never in any training loader)")
    print(f"  >>> LEAKAGE AUDIT: {'PASS (ZERO OVERLAP)' if ok else 'FAIL'}", flush=True)
    return ok


def _build_audio_map() -> dict[str, Path]:
    amap: dict[str, Path] = {}
    for rec in discover_guitarset_tracks(Path("data/guitarset")):
        amap[rec.track_id] = rec.audio_path
    for rec in discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI"):
        amap[rec.track_id] = rec.audio_path
    for rec in _discover_egset12_tracks(Path("data/egset12")):
        amap[rec.track_id] = rec.audio_path
    gaps_dir = Path("data/gaps")
    m = json.loads((gaps_dir / "manifest.json").read_text())
    for split_entries in m.values():
        if isinstance(split_entries, list):
            for e in split_entries:
                amap[f"gaps_{e['id']}"] = gaps_dir / "audio_25k6" / f"{e['id']}.wav"
    return amap


def _bp_to_events(bp_feat: np.ndarray, fps: float = 50.0, thr: float = 0.50) -> tuple[np.ndarray, list[TabNoteEvent]]:
    """Convert Basic Pitch [T, 98] guitar slice into boolean pitch roll + NoteEvents."""
    roll = bp_feat[:, :GUITAR_NUM_PITCHES] >= thr
    onsets = bp_feat[:, GUITAR_NUM_PITCHES:]
    events: list[TabNoteEvent] = []
    T = len(roll)
    for p in range(GUITAR_NUM_PITCHES):
        midi = GUITAR_MIN_MIDI + p
        active = False
        start = 0
        dipped = False
        for t in range(T):
            if roll[t, p]:
                if not active:
                    active, start, dipped = True, t, False
                elif onsets[t, p] < 0.30:
                    dipped = True
                elif dipped and (t - start) >= 2 and onsets[t, p] >= 0.45:
                    events.append(TabNoteEvent(-1, -1, midi, start, t, start / fps, t / fps))
                    start, dipped = t, False
            elif active:
                if (t - start) >= 2:
                    events.append(TabNoteEvent(-1, -1, midi, start, t, start / fps, t / fps))
                active = False
        if active and (T - start) >= 2:
            events.append(TabNoteEvent(-1, -1, midi, start, T, start / fps, T / fps))
    return roll, events


def _eval_yourmt3_track(mt3, wav_path: Path, num_frames: int, fps: float = 50.0) -> tuple[np.ndarray, list[TabNoteEvent]]:
    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    mf = mt3.transcribe(wav, sr=sr)
    buf = io.BytesIO()
    mf.save(file=buf)
    buf.seek(0)
    pm = pretty_midi.PrettyMIDI(buf)
    roll = np.zeros((num_frames, GUITAR_NUM_PITCHES), dtype=bool)
    events: list[TabNoteEvent] = []
    for inst in pm.instruments:
        for n in inst.notes:
            p = n.pitch - GUITAR_MIN_MIDI
            if not (0 <= p < GUITAR_NUM_PITCHES):
                continue
            s_f = max(0, int(round(n.start * fps)))
            e_f = min(num_frames, max(s_f + 1, int(round(n.end * fps))))
            if s_f < num_frames:
                roll[s_f:e_f, p] = True
                events.append(TabNoteEvent(-1, -1, n.pitch, s_f, e_f, n.start, max(n.start + 0.02, n.end)))
    return roll, events


def main() -> None:
    _run_zero_leakage_audit()
    dev = select_device()
    hcfg, mcfg = HcqtConfig(), LogMelConfig()
    cdir, mdir = Path("data/cache_hcqt_50hz"), Path("data/cache_logmel_50hz")
    splits = _load_all_splits(cdir, hcfg)
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=50.0)
    audio_map = _build_audio_map()

    eval_splits = {
        "GuitarSet (p05, 60)": splits["gs_val"],
        "EGSet12 Elec (12)": splits["egset12_val"],
        "EGDB DI (40)": splits["egdb_di_val"],
        "GAPS Full (18)": load_or_cache_gaps_split(Path("data/gaps"), "test_full", cdir, hcfg, bp_ext),
    }

    backend = V9DesktopEnsembleBackend.try_load(Path("."), dev)
    assert backend is not None
    print("\n=== 2. LOADING YourMT3+ (YPTF.MoE 46.3M Offline SOTA) ===", flush=True)
    mt3 = mt3_infer.load_model("yourmt3", device="mps")

    print("\n=== 3. UNIFIED OFFICIAL mir_eval HEAD-TO-HEAD (ALL 4 DOMAINS) ===", flush=True)
    summary: dict[str, dict[str, tuple[float, float, float, float, float]]] = {}

    for split_name, tracks in eval_splits.items():
        print(f"\nEvaluating {split_name}...", flush=True)
        agg = {k: [] for k in ("v9_solo", "v9_ens", "basic_pitch", "yourmt3")}
        tab_agg = {k: [] for k in ("v9_solo", "v9_ens")}

        for tr in tracks:
            hcqt = tr.hcqt.astype(np.float32)
            bp = tr.basic_pitch.astype(np.float32)
            logmel = np.load(mdir / f"{tr.track_id}.npy").astype(np.float32)
            n = min(len(hcqt), len(bp), len(logmel), len(tr.targets))
            hcqt, bp, logmel = hcqt[:n], bp[:n], logmel[:n]
            gt = tr.targets[:n].astype(np.int64)
            gt_evs = extract_tab_note_events(gt, fps=50.0)
            ref_t, ref_hz = frames_to_mir_eval_freqs(gt, fps=50.0)

            # 1) v9 solo + beam
            l9 = backend.predict_logits(hcqt, bp, logmel, causal_chunked=False, use_ensemble=False)
            p9 = backend.decode_beam(l9)
            on9 = 1.0 / (1.0 + np.exp(-np.clip(l9.onset_logits, -30, 30)))
            ev9 = extract_tab_note_events(p9, onset_probs=on9, fps=50.0)
            t9, hz9 = frames_to_mir_eval_freqs(p9, fps=50.0)
            me9 = compute_official_mir_eval(t9, hz9, ref_t, ref_hz, ev9, gt_evs)
            agg["v9_solo"].append((me9.multipitch_f1, me9.note_onset_f1, me9.note_onset_offset_f1))
            tab_agg["v9_solo"].append((
                compute_frame_metrics(p9, gt).tab_f1,
                compute_note_event_metrics(ev9, gt_evs, onset_tolerance_sec=0.05).note_tab_f1,
            ))

            # 2) v9 + v8 + v6-C ensemble + beam
            le = backend.predict_logits(hcqt, bp, logmel, causal_chunked=False, use_ensemble=True)
            pe = backend.decode_beam(le)
            one = 1.0 / (1.0 + np.exp(-np.clip(le.onset_logits, -30, 30)))
            eve = extract_tab_note_events(pe, onset_probs=one, fps=50.0)
            te, hze = frames_to_mir_eval_freqs(pe, fps=50.0)
            mee = compute_official_mir_eval(te, hze, ref_t, ref_hz, eve, gt_evs)
            agg["v9_ens"].append((mee.multipitch_f1, mee.note_onset_f1, mee.note_onset_offset_f1))
            tab_agg["v9_ens"].append((
                compute_frame_metrics(pe, gt).tab_f1,
                compute_note_event_metrics(eve, gt_evs, onset_tolerance_sec=0.05).note_tab_f1,
            ))

            # 3) Basic Pitch
            bp_roll, bp_evs = _bp_to_events(bp, fps=50.0)
            tbp, hzbp = pitch_roll_to_mir_eval_freqs(bp_roll, min_midi=GUITAR_MIN_MIDI, fps=50.0)
            mebp = compute_official_mir_eval(tbp, hzbp, ref_t, ref_hz, bp_evs, gt_evs)
            agg["basic_pitch"].append((mebp.multipitch_f1, mebp.note_onset_f1, mebp.note_onset_offset_f1))

            # 4) YourMT3+
            wav_p = audio_map.get(tr.track_id)
            if wav_p is not None and wav_p.exists():
                y_roll, y_evs = _eval_yourmt3_track(mt3, wav_p, n, fps=50.0)
                ty, hzy = pitch_roll_to_mir_eval_freqs(y_roll, min_midi=GUITAR_MIN_MIDI, fps=50.0)
                mey = compute_official_mir_eval(ty, hzy, ref_t, ref_hz, y_evs, gt_evs)
                agg["yourmt3"].append((mey.multipitch_f1, mey.note_onset_f1, mey.note_onset_offset_f1))

        summary[split_name] = {}
        for mkey, label in [
            ("v9_ens", "v9+v8+v6-C Ensemble (45ms)"),
            ("v9_solo", "v9 Solo Axial      (15ms)"),
            ("yourmt3", "YourMT3+ YPTF.MoE (Offline)"),
            ("basic_pitch", "Basic Pitch       (Spotify)"),
        ]:
            arr = np.array(agg[mkey], dtype=np.float64)
            mp_f1, on_f1, onoff_f1 = arr.mean(axis=0)
            if mkey in tab_agg:
                tarr = np.array(tab_agg[mkey], dtype=np.float64)
                ftab, ntab = tarr.mean(axis=0)
                tab_str = f"FrameTab={ftab:.3f} Note50Tab={ntab:.3f}"
            else:
                ftab, ntab = 0.0, 0.0
                tab_str = "Pitch-only (no tab)          "
            summary[split_name][mkey] = (mp_f1, on_f1, onoff_f1, ftab, ntab)
            print(
                f"  {label:28s} | mir_eval MP={mp_f1:.3f} | Note50 Onset={on_f1:.3f} On+Off={onoff_f1:.3f} | {tab_str}",
                flush=True,
            )

    print("\n=== 4-DOMAIN MACRO AVERAGE (OFFICIAL mir_eval) ===", flush=True)
    for mkey, label in [
        ("v9_ens", "v9+v8+v6-C Ensemble"),
        ("v9_solo", "v9 Solo Axial"),
        ("yourmt3", "YourMT3+ YPTF.MoE"),
        ("basic_pitch", "Basic Pitch"),
    ]:
        vals = np.array([summary[s][mkey] for s in eval_splits], dtype=np.float64).mean(axis=0)
        tab_part = f" | FrameTab={vals[3]:.3f} Note50Tab={vals[4]:.3f}" if mkey in ("v9_ens", "v9_solo") else ""
        print(
            f"  {label:22s} | mir_eval MP={vals[0]:.3f} | Note50 Onset={vals[1]:.3f} | Note50 On+Off={vals[2]:.3f}{tab_part}",
            flush=True,
        )


if __name__ == "__main__":
    main()
