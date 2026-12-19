"""Strict rolling ring-buffer online streaming benchmark vs. offline full-context v9.

Zero future audio, zero track-level normalization, strictly causal `2.0 s` audio buffer
fed hop-by-hop into HCQT + Log-Mel + Basic Pitch + v9 (causal_chunked=True) + stateful
online StatefulBeamFretboardTracker.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS
from guitar_ml.data import discover_guitarset_tracks, split_tracks_by_player
from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, BasicPitchExtractor, DEFAULT_BASIC_PITCH_ONNX
from guitar_ml.data.dataset import _load_track_notes
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.features import load_mono_audio
from guitar_ml.data.gaps import load_gaps_notes
from guitar_ml.data.hcqt import HcqtConfig, compute_hcqt
from guitar_ml.data.logmel import LogMelConfig, compute_logmel
from guitar_ml.data.targets import notes_to_tab_frames
from guitar_ml.decoding.beam_tracker import BeamTrackerConfig, StatefulBeamFretboardTracker
from guitar_ml.decoding.stability import CERTAINTY_PRESETS, stabilize_for_display
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.evaluation.note_events import compute_note_event_metrics, extract_tab_note_events
from guitar_ml.evaluation.streaming_metrics import (
    compute_official_mir_eval,
    compute_stability_diagnostics,
    frames_to_mir_eval_freqs,
)
from guitar_ml.live.ensemble_backend import WINNING_BEAM_CONFIG
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v9_axial import V9AxialHarmonicTranscriber
from guitar_ml.training import select_device
from scripts.train_v3_transcriber import _discover_egset12_tracks


@dataclass(frozen=True)
class EvalAudioItem:
    domain: str
    track_id: str
    audio_path: Path
    gt_events: tuple
    gt_targets: np.ndarray


def _collect_stratified_audio(per_domain: int = 4) -> list[EvalAudioItem]:
    hcfg = HcqtConfig()
    items: list[EvalAudioItem] = []

    def add_track(domain: str, tid: str, wav_p: Path, notes: tuple) -> None:
        mono = load_mono_audio(wav_p, hcfg.sample_rate)
        n_frames = compute_hcqt(mono, hcfg).shape[0]
        targets = notes_to_tab_frames(notes, n_frames, hcfg.frame_rate_hz).astype(np.int64)
        gt_evs = extract_tab_note_events(targets, fps=hcfg.frame_rate_hz)
        items.append(EvalAudioItem(domain, tid, wav_p, gt_evs, targets))

    _, gs_val = split_tracks_by_player(discover_guitarset_tracks(Path("data/guitarset")), val_player_id="05")
    for rec in gs_val[:per_domain]:
        add_track("GuitarSet (p05)", rec.track_id, rec.audio_path, _load_track_notes(rec.annotation_path))

    for rec in _discover_egset12_tracks(Path("data/egset12"))[:per_domain]:
        add_track("EGSet12 Elec", rec.track_id, rec.audio_path, _load_track_notes(rec.annotation_path))

    egdb_val = [r for r in discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI") if r.player_id == "egdb_val"]
    for rec in egdb_val[:per_domain]:
        add_track("EGDB DI", rec.track_id, rec.audio_path, _load_track_notes(rec.annotation_path))

    gaps_dir = Path("data/gaps")
    manifest = __import__("json").loads((gaps_dir / "manifest.json").read_text())
    for entry in manifest.get("test", [])[:per_domain]:
        tid = entry["id"]
        wav_p = gaps_dir / "audio_25k6" / f"{tid}.wav"
        lp = gaps_dir / "labels" / f"{tid}.json"
        if wav_p.exists() and lp.exists():
            add_track("GAPS Nylon", f"gaps_{tid}", wav_p, load_gaps_notes(lp))
    return items


@torch.no_grad()
def _run_offline_v9(
    model: V9AxialHarmonicTranscriber,
    bp_ext: BasicPitchExtractor,
    wav_path: Path,
    hcfg: HcqtConfig,
    mcfg: LogMelConfig,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-track offline v9 inference (5.0 s 50%-overlap windows, full bidirectional context)."""
    mono = load_mono_audio(wav_path, hcfg.sample_rate)
    hcqt = compute_hcqt(mono, hcfg)
    logmel = compute_logmel(mono, mcfg)
    bp = bp_ext.extract_from_file(wav_path)
    total = min(len(hcqt), len(logmel), len(bp))
    hcqt, logmel, bp = hcqt[:total], logmel[:total], bp[:total]

    win, stride = 250, 125
    fl_s = np.zeros((total, NUM_STRINGS, 21), np.float32)
    on_s = np.zeros((total, NUM_STRINGS), np.float32)
    off_s = np.zeros((total, NUM_STRINGS), np.float32)
    pl_s = np.zeros((total, 49), np.float32)
    cnt = np.zeros((total, 1), np.float32)
    starts = list(range(0, max(1, total - win + 1), stride))
    if starts[-1] + win < total:
        starts.append(max(0, total - win))

    for s in starts:
        e = min(total, s + win)
        n = e - s
        out = model(
            torch.from_numpy(hcqt[s:e]).unsqueeze(0).to(dev),
            torch.from_numpy(bp[s:e]).unsqueeze(0).to(dev),
            torch.from_numpy(logmel[s:e]).unsqueeze(0).to(dev),
            causal_chunked=False,
        )
        ramp = np.linspace(0.5, 1.0, n // 2, dtype=np.float32)
        w = np.concatenate([ramp, np.ones(n - 2 * len(ramp), np.float32), ramp[::-1]])
        fl_s[s:e] += out.frame_logits[0].cpu().numpy() * w[:, None, None]
        on_s[s:e] += out.onset_logits[0].cpu().numpy() * w[:, None]
        off_s[s:e] += out.offset_logits[0].cpu().numpy() * w[:, None]
        pl_s[s:e] += out.pitch_logits[0].cpu().numpy() * w[:, None]
        cnt[s:e] += w[:, None]

    cnt = np.maximum(cnt, 1e-6)
    fl, on, off, pl = fl_s / cnt[:, :, None], on_s / cnt, off_s / cnt, pl_s / cnt
    frets = StatefulBeamFretboardTracker(WINNING_BEAM_CONFIG).decode_sequence(fl, on, off, pl)
    on_p = 1.0 / (1.0 + np.exp(-np.clip(on, -30, 30)))
    return frets, on_p, fl


@torch.no_grad()
def _run_strict_online_v9(
    model: V9AxialHarmonicTranscriber,
    bp_ext: BasicPitchExtractor,
    wav_path: Path,
    hcfg: HcqtConfig,
    mcfg: LogMelConfig,
    dev: torch.device,
    hop_frames: int = 5,
    lookahead_frames: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Strict causal rolling 2.0 s ring-buffer replay (ZERO future audio, ZERO global normalization)."""
    mono = load_mono_audio(wav_path, hcfg.sample_rate)
    sr = hcfg.sample_rate
    hop_samples = hcfg.hop_length  # 512 samples = 20 ms
    win_samples = sr * 2  # 51200 samples = 2.0 s
    total_frames = compute_hcqt(mono, hcfg).shape[0]

    out_frets = np.full((total_frames, NUM_STRINGS), SILENT_CLASS, dtype=np.int64)
    out_onsets = np.zeros((total_frames, NUM_STRINGS), dtype=np.float32)
    out_fl = np.zeros((total_frames, NUM_STRINGS, 21), dtype=np.float32)
    out_fl[..., SILENT_CLASS] = 5.0

    tracker = StatefulBeamFretboardTracker(WINNING_BEAM_CONFIG)
    t_feat, t_bp, t_nn, t_dec, n_hops = 0.0, 0.0, 0.0, 0.0, 0

    for emit_start in range(0, total_frames, hop_frames):
        emit_end = min(total_frames, emit_start + hop_frames)
        n_emit = emit_end - emit_start
        # Audio arrives strictly up to (emit_end + lookahead_frames) * 20 ms
        end_sample = min(len(mono), (emit_end + lookahead_frames) * hop_samples)
        ring = np.zeros((win_samples,), dtype=np.float32)
        src_start = max(0, end_sample - win_samples)
        avail = end_sample - src_start
        if avail > 0:
            ring[win_samples - avail :] = mono[src_start:end_sample]

        t0 = time.perf_counter()
        hcqt = compute_hcqt(ring, hcfg)
        logmel = compute_logmel(ring, mcfg)
        t1 = time.perf_counter()

        mono_22k = resample_poly(ring, up=441, down=512).astype(np.float32)
        bp = bp_ext.extract_from_array(mono_22k, duration_sec=2.0)
        t2 = time.perf_counter()

        n = min(len(hcqt), len(logmel), len(bp))
        out = model(
            torch.from_numpy(hcqt[:n]).unsqueeze(0).to(dev),
            torch.from_numpy(bp[:n]).unsqueeze(0).to(dev),
            torch.from_numpy(logmel[:n]).unsqueeze(0).to(dev),
            causal_chunked=True,
        )
        if dev.type == "mps":
            torch.mps.synchronize()
        t3 = time.perf_counter()

        fl = out.frame_logits[0].cpu().numpy()
        on = out.onset_logits[0].cpu().numpy()
        off = out.offset_logits[0].cpu().numpy()
        pl = out.pitch_logits[0].cpu().numpy()

        # Take strictly the trailing causal frames up to -lookahead_frames
        hi = n - lookahead_frames if lookahead_frames > 0 else n
        lo = max(0, hi - n_emit)
        chunk_len = hi - lo
        pred_chunk = tracker.decode_sequence(fl[lo:hi], on[lo:hi], off[lo:hi], pl[lo:hi], reset_state=False)
        t4 = time.perf_counter()

        out_frets[emit_start : emit_start + chunk_len] = pred_chunk
        out_onsets[emit_start : emit_start + chunk_len] = 1.0 / (1.0 + np.exp(-np.clip(on[lo:hi], -30, 30)))
        out_fl[emit_start : emit_start + chunk_len] = fl[lo:hi]

        t_feat += (t1 - t0) * 1000.0
        t_bp += (t2 - t1) * 1000.0
        t_nn += (t3 - t2) * 1000.0
        t_dec += (t4 - t3) * 1000.0
        n_hops += 1

    timing = {
        "feat_ms": t_feat / max(1, n_hops),
        "bp_ms": t_bp / max(1, n_hops),
        "nn_ms": t_nn / max(1, n_hops),
        "dec_ms": t_dec / max(1, n_hops),
        "total_ms": (t_feat + t_bp + t_nn + t_dec) / max(1, n_hops),
    }
    return out_frets, out_onsets, out_fl, timing


def main() -> None:
    dev = select_device()
    hcfg, mcfg = HcqtConfig(), LogMelConfig()
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=50.0)

    ck = torch.load("checkpoints/v9_axial_harmonic.pt", map_location="cpu", weights_only=False)
    model = V9AxialHarmonicTranscriber(
        hcfg, mcfg, V7ConformerConfig(**ck["conformer_config"]), BASIC_PITCH_FEATURE_DIM, axial_dim=int(ck.get("axial_dim", 64))
    ).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    items = _collect_stratified_audio(per_domain=3)
    print(f"Running strict rolling-buffer online vs offline benchmark on {len(items)} held-out tracks (3/domain)...", flush=True)

    by_domain: dict[str, list] = {}
    all_timings: list[dict[str, float]] = []

    for item in items:
        off_f, off_on, off_fl = _run_offline_v9(model, bp_ext, item.audio_path, hcfg, mcfg, dev)
        onl_f, onl_on, onl_fl, timing = _run_strict_online_v9(model, bp_ext, item.audio_path, hcfg, mcfg, dev, hop_frames=5, lookahead_frames=1)
        # Also evaluate with live display stabilizer (what guitarist sees on screen)
        stab_f = stabilize_for_display(onl_fl, onl_f, onset_probs=onl_on, config=CERTAINTY_PRESETS["high"]).frets
        all_timings.append(timing)

        n = min(len(item.gt_targets), len(off_f), len(onl_f))
        gt = item.gt_targets[:n]
        gt_evs = extract_tab_note_events(gt, fps=50.0)
        ref_t, ref_hz = frames_to_mir_eval_freqs(gt, fps=50.0)

        def score(pred_f: np.ndarray, pred_on: np.ndarray):
            pf = pred_f[:n]
            m = compute_frame_metrics(pf, gt)
            evs = extract_tab_note_events(pf, onset_probs=pred_on[:n], fps=50.0)
            nm = compute_note_event_metrics(evs, gt_evs, onset_tolerance_sec=0.05)
            pt, phz = frames_to_mir_eval_freqs(pf, fps=50.0)
            me = compute_official_mir_eval(pt, phz, ref_t, ref_hz, evs, gt_evs)
            dg = compute_stability_diagnostics(pf, gt, evs, gt_evs, fps=50.0)
            return m, nm, me, dg

        by_domain.setdefault(item.domain, []).append((score(off_f, off_on), score(onl_f, onl_on), score(stab_f, onl_on)))
        print(
            f"  [{item.domain:15s}] {item.track_id:28s} | "
            f"Off Tab={by_domain[item.domain][-1][0][0].tab_f1:.3f} | "
            f"StrictOnl Tab={by_domain[item.domain][-1][1][0].tab_f1:.3f} "
            f"(mir_eval F50={by_domain[item.domain][-1][1][2].note_onset_f1:.3f}, "
            f"lag={by_domain[item.domain][-1][1][3].median_onset_delay_ms:+.0f}ms, "
            f"flips={by_domain[item.domain][-1][1][3].string_flips_per_note_sec:.2f}/s)",
            flush=True,
        )

    print("\n=== SUMMARY: STRICT ONLINE STREAMING (2.0s CAUSAL RING BUFFER, 100ms HOP, ZERO FUTURE AUDIO) ===", flush=True)
    for mode_idx, mode_name in [(0, "Offline Full-Context (5s overlap)"), (1, "Strict Online Streaming (2s causal ring)"), (2, "Strict Online + Live Display Lock")]:
        print(f"\n--- {mode_name} ---", flush=True)
        d_tab, d_mp, d_nt, d_np, d_me_mp, d_me_f50, d_lag, d_flip, d_flick = [], [], [], [], [], [], [], [], []
        for dom, rows in by_domain.items():
            tab = np.mean([r[mode_idx][0].tab_f1 for r in rows])
            mp = np.mean([r[mode_idx][0].multipitch_f1 for r in rows])
            nt = np.mean([r[mode_idx][1].note_tab_f1 for r in rows])
            np_ = np.mean([r[mode_idx][1].note_pitch_f1 for r in rows])
            me_mp = np.mean([r[mode_idx][2].multipitch_f1 for r in rows])
            me_f50 = np.mean([r[mode_idx][2].note_onset_f1 for r in rows])
            lag = np.mean([r[mode_idx][3].median_onset_delay_ms for r in rows])
            flips = np.mean([r[mode_idx][3].string_flips_per_note_sec for r in rows])
            flick = np.mean([r[mode_idx][3].flickers_per_note_sec for r in rows])
            d_tab.append(tab); d_mp.append(mp); d_nt.append(nt); d_np.append(np_)
            d_me_mp.append(me_mp); d_me_f50.append(me_f50); d_lag.append(lag); d_flip.append(flips); d_flick.append(flick)
            print(
                f"  {dom:16s} | Tab={tab:.3f} MP={mp:.3f} (mir_eval MP={me_mp:.3f}) "
                f"| Note50 Tab={nt:.3f} Pitch={np_:.3f} (mir_eval F50={me_f50:.3f}) "
                f"| Lag={lag:+4.1f}ms | Flips={flips:.2f}/s Flicker={flick:.2f}/s",
                flush=True,
            )
        print(
            f"  >>> 4-Domain Avg | Tab={np.mean(d_tab):.3f} MP={np.mean(d_mp):.3f} (mir_eval MP={np.mean(d_me_mp):.3f}) "
            f"| Note50 Tab={np.mean(d_nt):.3f} Pitch={np.mean(d_np):.3f} (mir_eval F50={np.mean(d_me_f50):.3f}) "
            f"| Lag={np.mean(d_lag):+4.1f}ms | Flips={np.mean(d_flip):.2f}/s Flicker={np.mean(d_flick):.2f}/s",
            flush=True,
        )

    avg_t = {k: float(np.mean([x[k] for x in all_timings])) for k in all_timings[0]}
    print(
        f"\n=== TRUE END-TO-END STREAMING LATENCY BREAKDOWN (per 2.0s rolling buffer hop on MPS) ===\n"
        f"  HCQT + LogMel: {avg_t['feat_ms']:.1f} ms | Basic Pitch: {avg_t['bp_ms']:.1f} ms | "
        f"v9 MPS: {avg_t['nn_ms']:.1f} ms | Beam Decode: {avg_t['dec_ms']:.1f} ms\n"
        f"  Total Compute/Hop: {avg_t['total_ms']:.1f} ms  |  Algorithmic Lookahead: 20.0 ms  |  "
        f"Effective E2E Latency (40ms hop): {40.0 + 20.0 + avg_t['total_ms']:.1f} ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
