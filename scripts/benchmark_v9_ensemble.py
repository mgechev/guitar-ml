"""Benchmark v9 solo + v9+v8+v6-C 3-model desktop-GPU ensemble + Beam Tracker across all 5 splits."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, BasicPitchExtractor, DEFAULT_BASIC_PITCH_ONNX
from guitar_ml.data.gaps import load_or_cache_gaps_split
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.decoding.beam_tracker import BeamTrackerConfig, StatefulBeamFretboardTracker
from guitar_ml.decoding.ergonomic import ErgonomicDecodeConfig
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.v6_multires import DualResGuitarTranscriber
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v8_hybrid import V8HybridSemitoneTranscriber
from guitar_ml.models.v9_axial import V9AxialHarmonicTranscriber
from guitar_ml.training import select_device
from guitar_ml.training.v3_trainer import V3DecodeConfig, decode_v3_offset_ergonomic
from scripts.train_v3_transcriber import _load_all_splits
from scripts.train_v5_multiguitar import _measure_open_string_shift
from scripts.train_v6_experiments import predict_overlap_track
from scripts.train_v8_hybrid import _aggregate_note_metrics, predict_v8_track
from scripts.train_v9_axial import _fuse_pitch_into_frame_logits


def _load_models(dev: torch.device, hcfg: HcqtConfig, mcfg: LogMelConfig):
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

    ck9 = torch.load("checkpoints/v9_axial_harmonic.pt", map_location="cpu", weights_only=False)
    m9 = V9AxialHarmonicTranscriber(
        hcfg, mcfg, V7ConformerConfig(**ck9["conformer_config"]), BASIC_PITCH_FEATURE_DIM, axial_dim=int(ck9.get("axial_dim", 64))
    ).to(dev)
    m9.load_state_dict(ck9["state_dict"])
    m9.eval()
    print(f"Loaded v6-C (ep={ck6['epoch']}), v8 (ep={ck8['epoch']}), v9 (ep={ck9['epoch']})", flush=True)
    return m6, m8, m9


def _benchmark_latency(m6, m8, m9, dev: torch.device) -> None:
    with torch.no_grad():
        h1 = torch.randn(1, 100, 6, 144, device=dev)
        b1 = torch.rand(1, 100, BASIC_PITCH_FEATURE_DIM, device=dev)
        l1 = torch.randn(1, 100, 64, device=dev)
        _ = m6(h1, b1, l1)
        _ = m8(h1, b1, l1, causal_chunked=True)
        _ = m9(h1, b1, l1, causal_chunked=True)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            _ = m6(h1, b1, l1)
            _ = m8(h1, b1, l1, causal_chunked=True)
            _ = m9(h1, b1, l1, causal_chunked=True)
        torch.mps.synchronize()
        print(f"3-Model Ensemble (v9 + v8 + v6-C) 2s MPS inference: {(time.perf_counter()-t0)/10*1000:.1f} ms", flush=True)


def main() -> None:
    dev = select_device()
    hcfg, mcfg = HcqtConfig(), LogMelConfig()
    cdir, mdir = Path("data/cache_hcqt_50hz"), Path("data/cache_logmel_50hz")
    splits = _load_all_splits(cdir, hcfg)
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=50.0)
    eval_splits = {
        "GAPS Nylon (8)": load_or_cache_gaps_split(Path("data/gaps"), "test", cdir, hcfg, bp_ext),
        "GAPS Full (18)": load_or_cache_gaps_split(Path("data/gaps"), "test_full", cdir, hcfg, bp_ext),
        "EGSet12 Elec (12)": splits["egset12_val"],
        "EGDB DI (40)": splits["egdb_di_val"],
        "GuitarSet (60)": splits["gs_val"],
    }
    m6, m8, m9 = _load_models(dev, hcfg, mcfg)
    _benchmark_latency(m6, m8, m9, dev)

    raw6 = {n: [predict_overlap_track(m6, tr, mdir, dev, dual_res=True) for tr in trs] for n, trs in eval_splits.items()}
    raw8 = {n: [predict_v8_track(m8, tr, mdir, dev, causal_chunked=False) for tr in trs] for n, trs in eval_splits.items()}
    raw9 = {n: [predict_v8_track(m9, tr, mdir, dev, causal_chunked=False, window=250, stride=125) for tr in trs] for n, trs in eval_splits.items()}

    configs = [
        ("v9 solo (Beam h=0.40 pw=0.30 b=-0.15)", (1.0, 0.0, 0.0), "beam", BeamTrackerConfig(same_fret_hold_bonus=0.40, pitch_logit_weight=0.30, silent_logit_bias=-0.15, offset_threshold=0.65)),
        ("v9+v8 (0.65/0.35) Beam", (0.65, 0.35, 0.0), "beam", BeamTrackerConfig(same_fret_hold_bonus=0.40, pitch_logit_weight=0.30, silent_logit_bias=-0.15, offset_threshold=0.65)),
        ("v9+v8+v6-C (0.50/0.25/0.25) Ergonomic", (0.50, 0.25, 0.25), "erg", V3DecodeConfig(offset_threshold=0.65, ergonomic_config=ErgonomicDecodeConfig(silent_logit_bias=-0.15))),
        ("v9+v8+v6-C (0.50/0.25/0.25) Beam b=-0.15", (0.50, 0.25, 0.25), "beam", BeamTrackerConfig(same_fret_hold_bonus=0.40, pitch_logit_weight=0.30, silent_logit_bias=-0.15, offset_threshold=0.65)),
        ("v9+v8+v6-C (0.55/0.25/0.20) Beam b=-0.15", (0.55, 0.25, 0.20), "beam", BeamTrackerConfig(same_fret_hold_bonus=0.40, pitch_logit_weight=0.30, silent_logit_bias=-0.15, offset_threshold=0.65)),
        ("v9+v8+v6-C (0.50/0.25/0.25) Beam h=0.50 pw=0.35 b=-0.20", (0.50, 0.25, 0.25), "beam", BeamTrackerConfig(same_fret_hold_bonus=0.50, pitch_logit_weight=0.35, silent_logit_bias=-0.20, offset_threshold=0.70)),
    ]

    for label, (w9, w8, w6), mode, cfg in configs:
        print(f"\n=== {label} ===", flush=True)
        ct, cm, cnt, cnp = [], [], [], []
        for n, trs in eval_splits.items():
            preds, onls, targs = [], [], []
            for (f6, on6, off6, p6), (f8, on8, off8, p8), (f9, on9, off9, p9), tr in zip(raw6[n], raw8[n], raw9[n], trs):
                fl = w9 * f9 + w8 * f8 + w6 * f6
                on = w9 * on9 + w8 * on8 + w6 * on6
                off = w9 * off9 + w8 * off8 + w6 * off6
                pl = w9 * p9 + w8 * p8 + w6 * p6
                if mode == "beam":
                    pred = StatefulBeamFretboardTracker(cfg).decode_sequence(fl, on, off, pl)
                else:
                    pred = decode_v3_offset_ergonomic(_fuse_pitch_into_frame_logits(fl, pl, 0.20), on, off, cfg)
                preds.append(pred)
                onls.append(on)
                targs.append(tr.targets.astype(np.int64))
            m = compute_frame_metrics(np.vstack(preds), np.vstack(targs))
            nt, np_ = _aggregate_note_metrics(preds, onls, trs)
            oa, _, _ = _measure_open_string_shift(preds, targs)
            if n != "GAPS Full (18)":
                ct.append(m.tab_f1)
                cm.append(m.multipitch_f1)
                cnt.append(nt)
                cnp.append(np_)
            print(
                f"  {n:18s} | Frame: Tab={m.tab_f1:.3f} MP={m.multipitch_f1:.3f} TDR={m.tdr:.3f} "
                f"| Note50: Tab={nt:.3f} Pitch={np_:.3f} | Open={100*oa:4.1f}%",
                flush=True,
            )
        print(
            f"  >>> 4-Split Core Avg: Frame Tab={np.mean(ct):.4f} MP={np.mean(cm):.4f} "
            f"| Note50 Tab={np.mean(cnt):.4f} Pitch={np.mean(cnp):.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
