"""Benchmark v8 + v6-C ensemble + YourMT3+ YPTF.MoE encoder speed & pitch F1 on all 4 splits."""

from __future__ import annotations

import io
import time
from pathlib import Path

import mt3_infer
import numpy as np
import pretty_midi
import soundfile as sf
import torch

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data.basic_pitch import (
    BASIC_PITCH_FEATURE_DIM,
    BasicPitchExtractor,
    DEFAULT_BASIC_PITCH_ONNX,
    GUITAR_MIN_MIDI,
    GUITAR_NUM_PITCHES,
)
from guitar_ml.data.gaps import load_or_cache_gaps_split
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.decoding.ergonomic import ErgonomicDecodeConfig
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.evaluation.note_events import TabNoteEvent, compute_note_event_metrics, extract_tab_note_events
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.v6_multires import DualResGuitarTranscriber
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v8_hybrid import V8HybridSemitoneTranscriber
from guitar_ml.training import select_device
from guitar_ml.training.v3_trainer import V3DecodeConfig, decode_v3_offset_ergonomic
from scripts.train_v3_transcriber import _discover_egset12_tracks, _load_all_splits
from scripts.train_v5_multiguitar import _measure_open_string_shift
from scripts.train_v6_experiments import predict_overlap_track
from scripts.train_v8_hybrid import _aggregate_note_metrics, predict_v8_track


def _benchmark_ensemble(dev: torch.device) -> None:
    hcfg, mcfg = HcqtConfig(), LogMelConfig()
    cdir, mdir = Path("data/cache_hcqt_50hz"), Path("data/cache_logmel_50hz")
    splits = _load_all_splits(cdir, hcfg)
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=50.0)
    gaps_test = load_or_cache_gaps_split(Path("data/gaps"), "test", cdir, hcfg, bp_ext)
    gaps_full = load_or_cache_gaps_split(Path("data/gaps"), "test_full", cdir, hcfg, bp_ext)
    eval_splits = {
        "GAPS Nylon (8)": gaps_test,
        "GAPS Full (18)": gaps_full,
        "EGSet12 Elec (12)": splits["egset12_val"],
        "EGDB DI (40)": splits["egdb_di_val"],
        "GuitarSet (60)": splits["gs_val"],
    }

    ck6 = torch.load("checkpoints/v6c_dualres_semisup.pt", map_location="cpu", weights_only=False)
    m6 = DualResGuitarTranscriber(
        hcfg, ConformerConfig(**ck6["conformer_config"]), BASIC_PITCH_FEATURE_DIM, tuple(ck6["resnet_channels"]), mcfg
    ).to(dev)
    m6.load_state_dict(ck6["state_dict"])
    m6.eval()

    ck8 = torch.load("checkpoints/v8_hybrid_semitone.pt", map_location="cpu", weights_only=False)
    m8 = V8HybridSemitoneTranscriber(hcfg, mcfg, V7ConformerConfig(**ck8["conformer_config"]), BASIC_PITCH_FEATURE_DIM).to(dev)
    m8.load_state_dict(ck8["state_dict"])
    m8.eval()
    print(f"Loaded v6-C (ep={ck6['epoch']}) & v8 (ep={ck8['epoch']})", flush=True)

    with torch.no_grad():
        h1 = torch.randn(1, 100, 6, 144, device=dev)
        b1 = torch.rand(1, 100, 98, device=dev)
        l1 = torch.randn(1, 100, 64, device=dev)
        _ = m6(h1, b1, l1)
        _ = m8(h1, b1, l1, causal_chunked=True)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            _ = m6(h1, b1, l1)
            _ = m8(h1, b1, l1, causal_chunked=True)
        torch.mps.synchronize()
        print(f"Ensemble (v6-C + v8) 2s MPS inference: {(time.perf_counter()-t0)/10*1000:.1f} ms", flush=True)

    raw6 = {n: [predict_overlap_track(m6, tr, mdir, dev, dual_res=True) for tr in trs] for n, trs in eval_splits.items()}
    raw8 = {n: [predict_v8_track(m8, tr, mdir, dev, causal_chunked=False) for tr in trs] for n, trs in eval_splits.items()}

    for w8, bias in [(1.0, 0.0), (0.65, 0.0), (0.60, -0.15), (0.55, 0.0), (0.55, -0.20)]:
        print(f"\n=== Ensemble w_v8={w8:.2f} w_v6c={1-w8:.2f} bias={bias:+.2f} ===", flush=True)
        cfg = V3DecodeConfig(ergonomic_config=ErgonomicDecodeConfig(silent_logit_bias=bias))
        ct, cm, cnt, cnp = [], [], [], []
        for n, trs in eval_splits.items():
            preds, onls, targs = [], [], []
            for (f6, on6, off6, _), (f8, on8, off8, _), tr in zip(raw6[n], raw8[n], trs):
                fl = w8 * f8 + (1.0 - w8) * f6
                on = w8 * on8 + (1.0 - w8) * on6
                off = w8 * off8 + (1.0 - w8) * off6
                preds.append(decode_v3_offset_ergonomic(fl, on, off, cfg))
                onls.append(on)
                targs.append(tr.targets)
            mt = compute_frame_metrics(np.vstack(preds), np.vstack(targs))
            nt, np_ = _aggregate_note_metrics(preds, onls, trs)
            oa, _, _ = _measure_open_string_shift(preds, targs)
            if n != "GAPS Full (18)":
                ct.append(mt.tab_f1)
                cm.append(mt.multipitch_f1)
                cnt.append(nt)
                cnp.append(np_)
            print(
                f"  {n:18s} | Frame: Tab={mt.tab_f1:.3f} MP={mt.multipitch_f1:.3f} TDR={mt.tdr:.3f} "
                f"| Note50: Tab={nt:.3f} Pitch={np_:.3f} | Open={100*oa:4.1f}%",
                flush=True,
            )
        print(
            f"  >>> 4-Split Core Avg: Frame Tab={np.mean(ct):.4f} MP={np.mean(cm):.4f} "
            f"| Note50 Tab={np.mean(cnt):.4f} Pitch={np.mean(cnp):.4f}",
            flush=True,
        )


def _benchmark_yourmt3() -> None:
    print("\n=== Measuring YourMT3+ YPTF.MoE Encoder Speed & Pitch F1 on GAPS(8) + EGSet12(12) ===", flush=True)
    mt3 = mt3_infer.load_model("yourmt3", device="mps")
    # Inspect encoder architecture & latency on a single 2.048s audio chunk (32768 samples @ 16kHz)
    inner = getattr(mt3, "model", mt3)
    print(f"YourMT3 wrapper={type(mt3).__name__}, inner={type(inner).__name__}", flush=True)
    for attr in ("audio_codec", "pre_encoder", "encoder", "decoder"):
        if hasattr(inner, attr):
            obj = getattr(inner, attr)
            n_p = sum(p.numel() for p in obj.parameters()) / 1e6 if hasattr(obj, "parameters") else 0.0
            print(f"  inner.{attr}: {type(obj).__name__} ({n_p:.2f}M params)", flush=True)

    # Time full transcribe on 10s sample AND measure GAPS(8) + EGSet12(12) Note50 Pitch F1 + Frame MP F1!
    import json
    from guitar_ml.data.gaps import load_gaps_notes
    from guitar_ml.data.dataset import _load_track_notes
    from guitar_ml.data.targets import notes_to_tab_frames

    def eval_yourmt3_tracks(label: str, items: list[tuple[Path, list[TabNoteEvent], np.ndarray]]) -> None:
        all_pe, all_ge = [], []
        tp, fp, fn = 0, 0, 0
        t_off = 0.0
        t0 = time.perf_counter()
        total_audio_sec = 0.0
        for wav_p, gt_evs, gt_frames in items:
            wav, sr = sf.read(wav_p, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            total_audio_sec += len(wav) / sr
            mf = mt3.transcribe(wav, sr=sr)
            buf = io.BytesIO()
            mf.save(file=buf)
            buf.seek(0)
            pm = pretty_midi.PrettyMIDI(buf)

            num_frames = len(gt_frames)
            pred_roll = np.zeros((num_frames, GUITAR_NUM_PITCHES), dtype=bool)
            for inst in pm.instruments:
                for n in inst.notes:
                    p = n.pitch - GUITAR_MIN_MIDI
                    if not (0 <= p < GUITAR_NUM_PITCHES):
                        continue
                    all_pe.append(TabNoteEvent(0, 0, int(n.pitch), 0, 1, float(n.start) + t_off, float(n.end) + t_off))
                    f0 = max(0, int(round(n.start * 50.0)))
                    f1 = min(num_frames, max(f0 + 1, int(round(n.end * 50.0))))
                    if f0 < num_frames:
                        pred_roll[f0:f1, p] = True

            gt_roll = np.zeros((num_frames, GUITAR_NUM_PITCHES), dtype=bool)
            for s in range(NUM_STRINGS):
                base = STANDARD_TUNING_MIDI[s] - GUITAR_MIN_MIDI
                fr = gt_frames[:, s]
                act = fr != SILENT_CLASS
                if np.any(act):
                    pi = np.clip(fr[act] + base, 0, GUITAR_NUM_PITCHES - 1)
                    gt_roll[np.where(act)[0], pi] = True

            tp += int((pred_roll & gt_roll).sum())
            fp += int((pred_roll & ~gt_roll).sum())
            fn += int((~pred_roll & gt_roll).sum())

            for ev in gt_evs:
                all_ge.append(TabNoteEvent(ev.string_index, ev.fret, ev.midi_pitch, 0, 1, ev.onset_sec + t_off, ev.offset_sec + t_off))
            t_off += num_frames / 50.0 + 5.0

        dt = time.perf_counter() - t0
        mp_f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        nm = compute_note_event_metrics(all_pe, all_ge, onset_tolerance_sec=0.05)
        print(
            f"  YourMT3+ {label:16s} | Frame MP={mp_f1:.3f} | Note50 Pitch={nm.note_pitch_f1:.3f} "
            f"| speed={total_audio_sec/max(1e-3,dt):.1f}x realtime ({dt:.1f}s for {total_audio_sec:.0f}s)",
            flush=True,
        )

    # GAPS (8)
    gaps_m = json.loads(Path("data/gaps/manifest.json").read_text())
    gaps_items = []
    for e in gaps_m["test"]:
        tid = e["id"]
        wav_p = Path("data/gaps/audio_25k6") / f"{tid}.wav"
        notes = load_gaps_notes(Path("data/gaps/labels") / f"{tid}.json")
        info = sf.info(wav_p)
        nf = int(round(info.duration * 50.0))
        gt_fr = notes_to_tab_frames(notes, nf, 50.0)
        gt_evs = [TabNoteEvent(n.string_index, n.fret, n.midi_pitch, 0, 1, n.onset_sec, n.offset_sec) for n in notes]
        gaps_items.append((wav_p, gt_evs, gt_fr))
    eval_yourmt3_tracks("GAPS Nylon (8)", gaps_items)

    # EGSet12 (12)
    eg_items = []
    for r in _discover_egset12_tracks(Path("data/egset12")):
        notes = _load_track_notes(r.annotation_path)
        info = sf.info(r.audio_path)
        nf = int(round(info.duration * 50.0))
        gt_fr = notes_to_tab_frames(notes, nf, 50.0)
        gt_evs = [TabNoteEvent(n.string_index, n.fret, n.midi_pitch, 0, 1, n.onset_sec, n.offset_sec) for n in notes]
        eg_items.append((r.audio_path, gt_evs, gt_fr))
    eval_yourmt3_tracks("EGSet12 (12)", eg_items)


if __name__ == "__main__":
    dev = select_device()
    _benchmark_ensemble(dev)
    _benchmark_yourmt3()
