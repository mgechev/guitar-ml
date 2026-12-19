"""Blind real-world head-to-head benchmark on all 8 songs in guitarist.tools (stems + official tabs).

Compares:
  1. Basic Pitch (Spotify)
  2. YourMT3+ (YPTF.MoE+Multi, 46.3M SOTA offline transcription model)
  3. guitar-ml v9 solo + Beam Tracker (15.95M, 14.7 ms MPS)
  4. guitar-ml v9+v8+v6-C Ensemble + Beam Tracker (44.8 ms MPS)

Uses model-agnostic chroma DTW once per song to align the official symbolic tab to the actual
guitar stem (handling intro silence and live tape tempo drift fairly across all 4 models).
"""

from __future__ import annotations

import io
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import librosa
import mt3_infer
import numpy as np
import pretty_midi
import soundfile as sf
import torch

from guitar_ml.config import MAX_FRET, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data.basic_pitch import (
    BASIC_PITCH_SR,
    BasicPitchExtractor,
    DEFAULT_BASIC_PITCH_ONNX,
    GUITAR_MIN_MIDI,
    GUITAR_NUM_PITCHES,
)
from guitar_ml.data.dataset import NoteEvent
from guitar_ml.data.hcqt import HcqtConfig, compute_hcqt
from guitar_ml.data.logmel import LogMelConfig, compute_logmel
from guitar_ml.data.targets import notes_to_tab_frames
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.evaluation.note_events import TabNoteEvent, compute_note_event_metrics, extract_tab_note_events
from guitar_ml.live.ensemble_backend import V9DesktopEnsembleBackend
from guitar_ml.training import select_device

STUDIO_ROOT = Path("/Users/mgechev/Library/Application Support/tools.guitarist.studio")


def _parse_tab_doc_to_symbolic_notes(tab: dict[str, Any]) -> tuple[list[NoteEvent], float]:
    """Convert guitarist.tools tab-library JSON bars into symbolic NoteEvents (merging ties)."""
    default_bpm = float(tab.get("bpm") or 120.0)
    t_bar = 0.0
    notes: list[NoteEvent] = []
    active_by_string: dict[int, NoteEvent] = {}

    for bar in tab.get("bars", []):
        bpm = float(bar.get("bpm") or default_bpm)
        beats = float(bar.get("beats") or 4.0)
        bar_dur = beats * 60.0 / bpm
        steps_per_bar = int(bar.get("stepsPerBar") or len(bar.get("columns", [])) or 16)
        step_dur = bar_dur / max(1, steps_per_bar)

        for col in bar.get("columns", []):
            step_idx = int(col.get("stepInBar", 0))
            t_on = t_bar + step_idx * step_dur
            for n in col.get("notes", []):
                raw_s = int(n.get("stringIndex", -1))
                fret = int(n.get("fret", -1))
                if not (0 <= raw_s < 6 and 0 <= fret <= MAX_FRET):
                    continue
                ml_s = 5 - raw_s  # guitarist.tools: 0=high e .. 5=low E -> guitar-ml: 0=low E .. 5=high e
                midi = int(n.get("midiNote") or (STANDARD_TUNING_MIDI[ml_s] + fret))
                dur_steps = max(1, int(n.get("durationSteps", 1)))
                t_off = t_on + dur_steps * step_dur
                if n.get("tied") and ml_s in active_by_string and active_by_string[ml_s].fret == fret:
                    prev = active_by_string[ml_s]
                    merged = NoteEvent(prev.string_index, prev.fret, prev.midi_pitch, prev.onset_sec, max(prev.offset_sec, t_off))
                    notes[-1 if notes and notes[-1] is prev else notes.index(prev)] = merged
                    active_by_string[ml_s] = merged
                else:
                    ev = NoteEvent(ml_s, fret, midi, t_on, t_off)
                    notes.append(ev)
                    active_by_string[ml_s] = ev
        t_bar += bar_dur
    return notes, t_bar


def _align_tab_to_audio_dtw(
    audio_25k6: np.ndarray,
    sr: int,
    sym_notes: list[NoteEvent],
    sym_dur: float,
) -> tuple[list[NoteEvent], float, float, float]:
    """Align symbolic tab timestamps to audio stem via model-agnostic 10 Hz chroma DTW."""
    fps_dtw = 10.0
    hop_dtw = int(round(sr / fps_dtw))
    # Audio chroma [12, T_a]
    c_aud = librosa.feature.chroma_cqt(y=audio_25k6, sr=sr, hop_length=hop_dtw, fmin=librosa.note_to_hz("E2"))
    # Symbolic tab chroma [12, T_s]
    t_s_len = max(10, int(round(sym_dur * fps_dtw)))
    c_sym = np.zeros((12, t_s_len), dtype=np.float32)
    for n in sym_notes:
        f0 = max(0, int(round(n.onset_sec * fps_dtw)))
        f1 = min(t_s_len, max(f0 + 1, int(round(n.offset_sec * fps_dtw))))
        c_sym[n.midi_pitch % 12, f0:f1] = 1.0
    # Trim leading/trailing silence in symbolic tab so subseq DTW locks tightly onto active guitar
    active_cols = np.where(c_sym.sum(axis=0) > 0)[0]
    s_start, s_end = int(active_cols[0]), int(active_cols[-1]) + 1
    c_sym_trim = c_sym[:, s_start:s_end]
    sym_t0 = s_start / fps_dtw

    # Normalize columns (silence frames get small uniform floor to avoid NaN cosine distance)
    def norm_cols(m: np.ndarray) -> np.ndarray:
        nrm = np.linalg.norm(m, axis=0, keepdims=True)
        return np.where(nrm > 1e-4, m / np.maximum(nrm, 1e-6), 1.0 / np.sqrt(12.0))

    ca_n = norm_cols(c_aud)
    cs_n = norm_cols(c_sym_trim)
    cost = 1.0 - np.clip(cs_n.T @ ca_n, -1.0, 1.0)  # [T_sym_trim, T_aud]
    use_subseq = cost.shape[0] < cost.shape[1]
    _, wp = librosa.sequence.dtw(C=cost, subseq=use_subseq)
    wp = wp[::-1]  # ascending (sym_idx, aud_idx)
    wp = wp[(wp[:, 0] < cost.shape[0]) & (wp[:, 1] < cost.shape[1])]

    # Map each symbolic frame -> median matched audio frame, then smooth monotonicity
    sym_to_aud = np.zeros(len(cs_n.T), dtype=np.float64)
    for si in range(len(sym_to_aud)):
        matched = wp[wp[:, 0] == si, 1]
        sym_to_aud[si] = float(np.median(matched)) / fps_dtw if len(matched) else 0.0
    # Smooth local step jitter with 1.5s moving average while preserving tempo curve
    k = 15
    pad = np.pad(sym_to_aud, (k // 2, k // 2), mode="edge")
    sym_to_aud = np.convolve(pad, np.ones(k) / k, mode="valid")
    sym_times = sym_t0 + np.arange(len(sym_to_aud)) / fps_dtw

    aligned_notes: list[NoteEvent] = []
    for n in sym_notes:
        t0_a = float(np.interp(n.onset_sec, sym_times, sym_to_aud))
        t1_a = float(np.interp(n.offset_sec, sym_times, sym_to_aud))
        if t1_a <= t0_a + 0.03:
            t1_a = t0_a + max(0.05, n.offset_sec - n.onset_sec)
        aligned_notes.append(NoteEvent(n.string_index, n.fret, n.midi_pitch, t0_a, t1_a))

    # Measure mean chroma cosine similarity along the DTW path as an alignment confidence score
    path_sim = float(np.mean(1.0 - cost[wp[:, 0], wp[:, 1]]))
    return aligned_notes, float(sym_to_aud[0]), float(sym_to_aud[-1]), path_sim


def _roll_from_tabs(tabs: np.ndarray) -> np.ndarray:
    roll = np.zeros((len(tabs), GUITAR_NUM_PITCHES), dtype=bool)
    for s in range(NUM_STRINGS):
        base = STANDARD_TUNING_MIDI[s] - GUITAR_MIN_MIDI
        act = tabs[:, s] != SILENT_CLASS
        if np.any(act):
            roll[np.where(act)[0], np.clip(tabs[act, s] + base, 0, GUITAR_NUM_PITCHES - 1)] = True
    return roll


def _mp_f1(pred_roll: np.ndarray, gt_roll: np.ndarray) -> float:
    tp = int((pred_roll & gt_roll).sum())
    fp = int((pred_roll & ~gt_roll).sum())
    fn = int((~pred_roll & gt_roll).sum())
    return 2.0 * tp / max(1, 2 * tp + fp + fn)


def _events_from_pretty_midi(pm: pretty_midi.PrettyMIDI, t_min: float, t_max: float, num_frames: int) -> tuple[list[TabNoteEvent], np.ndarray]:
    evs: list[TabNoteEvent] = []
    roll = np.zeros((num_frames, GUITAR_NUM_PITCHES), dtype=bool)
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            p = n.pitch - GUITAR_MIN_MIDI
            if not (0 <= p < GUITAR_NUM_PITCHES):
                continue
            if n.end < t_min or n.start > t_max:
                continue
            evs.append(TabNoteEvent(0, 0, int(n.pitch), 0, 1, float(n.start), float(n.end)))
            f0 = max(0, int(round(n.start * 50.0)))
            f1 = min(num_frames, max(f0 + 1, int(round(n.end * 50.0))))
            if f0 < num_frames:
                roll[f0:f1, p] = True
    return evs, roll


def _events_from_basic_pitch(bp_feat: np.ndarray, t_min: float, t_max: float) -> tuple[list[TabNoteEvent], np.ndarray]:
    notes_p = bp_feat[:, :GUITAR_NUM_PITCHES]
    roll = notes_p >= 0.45
    evs: list[TabNoteEvent] = []
    for p in range(GUITAR_NUM_PITCHES):
        act = roll[:, p]
        diff = np.diff(np.concatenate([[0], act.astype(int), [0]]))
        starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
        for f0, f1 in zip(starts, ends):
            t0, t1 = f0 / 50.0, f1 / 50.0
            if t1 - t0 >= 0.04 and t_min <= t0 <= t_max:
                evs.append(TabNoteEvent(0, 0, GUITAR_MIN_MIDI + p, int(f0), int(f1), t0, t1))
    return evs, roll


def _print_riff_comparison(title: str, gt_notes: list[NoteEvent], pred_evs: list[TabNoteEvent], mt3_evs: list[TabNoteEvent], t_start: float) -> None:
    t_end = t_start + 5.0
    print(f"\n  --- First 5s Riff Eyeball: {title} ({t_start:.1f}s .. {t_end:.1f}s) ---", flush=True)
    str_names = ("E", "A", "D", "G", "B", "e")
    note_names = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
    fmt_p = lambda m: f"{note_names[m%12]}{m//12-1}"

    gt_win = [n for n in gt_notes if t_start <= n.onset_sec <= t_end][:18]
    pr_win = [e for e in pred_evs if t_start <= e.onset_sec <= t_end][:18]
    mt_win = [e for e in mt3_evs if t_start <= e.onset_sec <= t_end][:18]
    print("    Official Tab :", ", ".join(f"{n.onset_sec:.2f}s {str_names[n.string_index]}{n.fret}({fmt_p(n.midi_pitch)})" for n in gt_win), flush=True)
    print("    v9 Ensemble  :", ", ".join(f"{e.onset_sec:.2f}s {str_names[e.string_index]}{e.fret}({fmt_p(e.midi_pitch)})" for e in pr_win), flush=True)
    print("    YourMT3+     :", ", ".join(f"{e.onset_sec:.2f}s {fmt_p(e.midi_pitch)}" for e in mt_win), flush=True)


def main() -> None:
    dev = select_device()
    hcfg, mcfg = HcqtConfig(), LogMelConfig()
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=50.0)
    backend = V9DesktopEnsembleBackend.try_load(Path("."), dev)
    assert backend is not None, "v9 checkpoint missing!"
    mt3 = mt3_infer.load_model("yourmt3", device="mps")

    con = sqlite3.connect(STUDIO_ROOT / "tracks/jobs.sqlite3")
    jobs = con.execute("SELECT id, song_title, artist, duration_seconds FROM jobs ORDER BY song_title").fetchall()
    lib = json.loads((STUDIO_ROOT / "tab-library.json").read_text())["tabs"]

    summary_rows: list[dict[str, Any]] = []
    print("\n=== REAL-WORLD BLIND BENCHMARK: 8 guitarist.tools Rock/Metal Songs (Separated Guitar Stems vs Official Tabs) ===", flush=True)
    print(f"{'Song':26s} | {'DTW':5s} | {'BP MP/N100':11s} | {'YourMT3+ MP/N50/N100':21s} | {'v9 Solo Tab/MP/N100':20s} | {'v9+v8+v6C Tab/MP/N50/N100/TDR':30s}", flush=True)
    print("-" * 126, flush=True)

    for jid, title, artist, _ in jobs:
        tab = next((t for t in lib if t["title"].lower().replace("&", "and") == title.lower().replace("&", "and") or t["title"].lower() == artist.lower()), None)
        if tab is None:
            continue
        role = tab.get("role", "rhythm")
        stem_dir = STUDIO_ROOT / "tracks" / jid / "stems"
        # Use role-matched stem if available, else combined htdemucs Guitar stem
        stem_path = stem_dir / ("lead_guitar.wav" if role == "lead" else "rhythm_guitar.wav")
        if not stem_path.exists():
            stem_path = next((STUDIO_ROOT / "tracks" / jid).rglob("*(Guitar)*.wav"))

        wav, sr = sf.read(stem_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav_25k6 = librosa.resample(wav, orig_sr=sr, target_sr=hcfg.sample_rate).astype(np.float32) if sr != hcfg.sample_rate else wav
        wav_22k = librosa.resample(wav_25k6, orig_sr=hcfg.sample_rate, target_sr=BASIC_PITCH_SR).astype(np.float32)

        sym_notes, sym_dur = _parse_tab_doc_to_symbolic_notes(tab)
        gt_notes, t_min, t_max, dtw_sim = _align_tab_to_audio_dtw(wav_25k6, hcfg.sample_rate, sym_notes, sym_dur)

        # Features for guitar-ml + BasicPitch
        hcqt = compute_hcqt(wav_25k6, hcfg)
        logmel = compute_logmel(wav_25k6, mcfg)
        bp = bp_ext.extract_from_array(wav_22k, duration_sec=len(wav_25k6) / hcfg.sample_rate)
        nf = min(len(hcqt), len(logmel), len(bp))
        hcqt, logmel, bp = hcqt[:nf], logmel[:nf], bp[:nf]

        # Slice metrics to aligned active song window [f_min : f_max]
        f_min = max(0, int(round(t_min * 50.0)))
        f_max = min(nf, int(round(t_max * 50.0)))
        gt_frames = notes_to_tab_frames(gt_notes, nf, 50.0)
        gt_roll = _roll_from_tabs(gt_frames)[f_min:f_max]
        gt_evs = [TabNoteEvent(n.string_index, n.fret, n.midi_pitch, 0, 1, n.onset_sec, n.offset_sec) for n in gt_notes]

        # 1. Basic Pitch
        bp_evs, bp_roll = _events_from_basic_pitch(bp, t_min, t_max)
        bp_mp = _mp_f1(bp_roll[f_min:f_max], gt_roll)
        bp_n100 = compute_note_event_metrics(bp_evs, gt_evs, onset_tolerance_sec=0.10).note_pitch_f1

        # 2. YourMT3+ (SOTA offline)
        mf = mt3.transcribe(wav, sr=sr)
        buf = io.BytesIO()
        mf.save(file=buf)
        buf.seek(0)
        pm = pretty_midi.PrettyMIDI(buf)
        mt3_evs, mt3_roll = _events_from_pretty_midi(pm, t_min, t_max, nf)
        mt3_mp = _mp_f1(mt3_roll[f_min:f_max], gt_roll)
        mt3_n50 = compute_note_event_metrics(mt3_evs, gt_evs, onset_tolerance_sec=0.05).note_pitch_f1
        mt3_n100 = compute_note_event_metrics(mt3_evs, gt_evs, onset_tolerance_sec=0.10).note_pitch_f1

        # 3. v9 Solo + Beam
        l9 = backend.predict_logits(hcqt, bp, logmel, causal_chunked=False, use_ensemble=False)
        p9 = backend.decode_beam(l9)
        m9 = compute_frame_metrics(p9[f_min:f_max], gt_frames[f_min:f_max])
        on9 = 1.0 / (1.0 + np.exp(-np.clip(l9.onset_logits, -30, 30)))
        e9 = [e for e in extract_tab_note_events(p9, on9, fps=50.0) if t_min <= e.onset_sec <= t_max]
        n9_100 = compute_note_event_metrics(e9, gt_evs, onset_tolerance_sec=0.10)

        # 4. v9+v8+v6-C Ensemble + Beam
        le = backend.predict_logits(hcqt, bp, logmel, causal_chunked=False, use_ensemble=True)
        pe = backend.decode_beam(le)
        me = compute_frame_metrics(pe[f_min:f_max], gt_frames[f_min:f_max])
        one = 1.0 / (1.0 + np.exp(-np.clip(le.onset_logits, -30, 30)))
        ee = [e for e in extract_tab_note_events(pe, one, fps=50.0) if t_min <= e.onset_sec <= t_max]
        ne_50 = compute_note_event_metrics(ee, gt_evs, onset_tolerance_sec=0.05)
        ne_100 = compute_note_event_metrics(ee, gt_evs, onset_tolerance_sec=0.10)

        name = f"{title[:22]} ({role[0].upper()})"
        print(
            f"{name:26s} | {dtw_sim:5.2f} | {bp_mp:.3f}/{bp_n100:.3f} | "
            f"{mt3_mp:.3f} / {mt3_n50:.3f} / {mt3_n100:.3f} | "
            f"{m9.tab_f1:.3f}/{m9.multipitch_f1:.3f}/{n9_100.note_pitch_f1:.3f}  | "
            f"{me.tab_f1:.3f}/{me.multipitch_f1:.3f}/{ne_50.note_pitch_f1:.3f}/{ne_100.note_pitch_f1:.3f}/{me.tdr:.3f}",
            flush=True,
        )
        summary_rows.append(
            {
                "name": name, "dtw": dtw_sim,
                "bp_mp": bp_mp, "bp_n100": bp_n100,
                "mt3_mp": mt3_mp, "mt3_n50": mt3_n50, "mt3_n100": mt3_n100,
                "v9_tab": m9.tab_f1, "v9_mp": m9.multipitch_f1, "v9_ntab100": n9_100.note_tab_f1, "v9_np100": n9_100.note_pitch_f1,
                "ens_tab": me.tab_f1, "ens_mp": me.multipitch_f1, "ens_tdr": me.tdr,
                "ens_ntab50": ne_50.note_tab_f1, "ens_np50": ne_50.note_pitch_f1,
                "ens_ntab100": ne_100.note_tab_f1, "ens_np100": ne_100.note_pitch_f1,
            }
        )
        if title in ("Paranoid", "Breaking The Law", "Judas Priest"):
            _print_riff_comparison(title, gt_notes, ee, mt3_evs, t_min)

    print("-" * 126, flush=True)
    avg = lambda k: float(np.mean([r[k] for r in summary_rows]))
    print(
        f"{'8-SONG AVERAGE':26s} | {avg('dtw'):5.2f} | {avg('bp_mp'):.3f}/{avg('bp_n100'):.3f} | "
        f"{avg('mt3_mp'):.3f} / {avg('mt3_n50'):.3f} / {avg('mt3_n100'):.3f} | "
        f"{avg('v9_tab'):.3f}/{avg('v9_mp'):.3f}/{avg('v9_np100'):.3f}  | "
        f"{avg('ens_tab'):.3f}/{avg('ens_mp'):.3f}/{avg('ens_np50'):.3f}/{avg('ens_np100'):.3f}/{avg('ens_tdr'):.3f}",
        flush=True,
    )
    print(
        f"\nNote Tab F1 (100ms): v9 solo={avg('v9_ntab100'):.3f} | v9+v8+v6-C Ensemble={avg('ens_ntab100'):.3f} (50ms={avg('ens_ntab50'):.3f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
