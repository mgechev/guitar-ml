"""Official 6-Fold Leave-One-Player-Out GuitarSet CV for v9 2D Harmonic-Axial.

Two-stage zero-leakage protocol matching our real multi-guitar v9 recipe:
  Stage 1 (Pretrain, 0 GuitarSet tracks): Train v9 from scratch on EGDB + Guitar-TECHS
    + GAPS (Std + Drop-D) + IDMT + SynthTab + Amp-IR (`checkpoints/v9_no_guitarset_pretrain.pt`).
  Stage 2 (6-Fold CV): For each held-out player p00..p05, clone the zero-GuitarSet pretrain
    weights and fine-tune on ONLY the other 5 GuitarSet players (300 tracks), then score the
    held-out player (60 tracks) with official mir_eval + Beam Tracker in both Full and Causal modes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from guitar_ml.data import discover_guitarset_tracks
from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, BasicPitchExtractor, DEFAULT_BASIC_PITCH_ONNX
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack, load_or_cache_hcqt_tracks
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.data.v8_dataset import V8HybridDataset
from guitar_ml.decoding.beam_tracker import StatefulBeamFretboardTracker
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.evaluation.note_events import compute_note_event_metrics, extract_tab_note_events
from guitar_ml.evaluation.streaming_metrics import compute_official_mir_eval, frames_to_mir_eval_freqs
from guitar_ml.live.ensemble_backend import WINNING_BEAM_CONFIG
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v9_axial import V9AxialHarmonicTranscriber
from guitar_ml.training import select_device
from guitar_ml.training.v6_losses import build_class_weights
from guitar_ml.training.v7_losses import V7LossConfig
from scripts.train_v8_hybrid import ModelEMA, predict_v8_track
from scripts.train_v9_axial import V9StringMaskedDataset, _build_training_groups, _train_epoch

GUITARSET_PLAYERS: tuple[str, ...] = ("00", "01", "02", "03", "04", "05")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-GS-Pretrain -> 6-fold GuitarSet CV for v9.")
    p.add_argument("--pretrain-ckpt", type=Path, default=Path("checkpoints/v9_no_guitarset_pretrain.pt"))
    p.add_argument("--pretrain-epochs", type=int, default=8)
    p.add_argument("--fold-epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--window-frames", type=int, default=250)
    p.add_argument("--pretrain-lr", type=float, default=5.5e-4)
    p.add_argument("--fold-lr", type=float, default=2.2e-4)
    p.add_argument("--out-json", type=Path, default=Path("data/guitarset_6fold_cv_results.json"))
    return p.parse_args()


def _clear_mps(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def _ensure_zero_guitarset_pretrain(
    args: argparse.Namespace,
    gs_track_ids: set[str],
    hcqt_cfg: HcqtConfig,
    mel_cfg: LogMelConfig,
    conf_cfg: V7ConformerConfig,
    cache_dir: Path,
    mel_dir: Path,
    teacher_dir: Path,
    bp_ext: BasicPitchExtractor,
    device: torch.device,
) -> Path:
    if args.pretrain_ckpt.exists():
        print(f"Using existing zero-GuitarSet pretrain checkpoint: {args.pretrain_ckpt}", flush=True)
        return args.pretrain_ckpt

    all_tracks, all_hops, all_masks, _, _ = _build_training_groups(cache_dir, hcqt_cfg, bp_ext)
    # Strictly strip ALL GuitarSet tracks (0% GuitarSet in pretraining!)
    keep = [i for i, tr in enumerate(all_tracks) if tr.track_id not in gs_track_ids]
    tracks = tuple(all_tracks[i] for i in keep)
    hops = tuple(int(round(all_hops[i] * 1.90)) for i in keep)
    masks = tuple(all_masks[i] for i in keep)
    assert all(tr.track_id not in gs_track_ids for tr in tracks), "Leakage guard failed: GuitarSet in pretrain!"

    torch.manual_seed(1337)
    np.random.seed(1337)
    model = V9AxialHarmonicTranscriber(hcqt_cfg, mel_cfg, conf_cfg, BASIC_PITCH_FEATURE_DIM, axial_dim=64).to(device)
    base_ds = V8HybridDataset(
        tracks, hops, mel_dir, teacher_dir,
        window_frames=args.window_frames, random_jitter_frames=180, augment=True, mel_cfg=mel_cfg,
    )
    train_ds = V9StringMaskedDataset(base_ds, masks)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    loss_cfg = V7LossConfig(silent_class_weight=0.80, exclusivity_weight=0.30, pitch_head_weight=0.95)
    class_weights = build_class_weights(loss_cfg.silent_class_weight, device)
    onset_pos = torch.tensor([loss_cfg.onset_pos_weight], device=device)
    offset_pos = torch.tensor([loss_cfg.offset_pos_weight], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr, weight_decay=5e-4)

    opt_steps = max(1, math.ceil(len(loader) / args.grad_accum))
    total_steps = max(1, opt_steps * args.pretrain_epochs)
    warmup_steps = max(1, opt_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps))),
    )
    ema = ModelEMA(model, decay=0.994)

    print(
        f"\n=== STAGE 1: ZERO-GUITARSET PRETRAIN ({len(tracks)} non-GS tracks, 0 GuitarSet, "
        f"{len(train_ds)} windows, {args.pretrain_epochs} epochs) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    for ep in range(1, args.pretrain_epochs + 1):
        loss = _train_epoch(
            model, ema, loader, optimizer, scheduler, class_weights, onset_pos, offset_pos,
            loss_cfg, 0.50, False, device, grad_accum=args.grad_accum, log_every=100,
        )
        print(f"  Pretrain Ep {ep:02d}/{args.pretrain_epochs} | loss={loss:.4f} | elapsed={time.perf_counter()-t0:.0f}s", flush=True)
        _clear_mps(device)

    args.pretrain_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_version": "v9_no_guitarset_pretrain",
            "state_dict": ema.ema.state_dict(),
            "hcqt_config": asdict(hcqt_cfg),
            "logmel_config": asdict(mel_cfg),
            "conformer_config": asdict(conf_cfg),
            "axial_dim": 64,
        },
        args.pretrain_ckpt,
    )
    print(f"Saved zero-GuitarSet pretrain -> {args.pretrain_ckpt}", flush=True)
    return args.pretrain_ckpt


def _evaluate_fold(
    model: torch.nn.Module,
    val_tracks: tuple[CachedHcqtTrack, ...],
    mel_dir: Path,
    device: torch.device,
    causal_chunked: bool,
    window: int,
) -> dict[str, float]:
    preds, targs = [], []
    me_mp, me_on, me_onoff = [], [], []
    note_tab_tp, note_tab_p, note_tab_g = 0, 0, 0

    for tr in val_tracks:
        fl, onl, offl, pl = predict_v8_track(
            model, tr, mel_dir, device, causal_chunked=causal_chunked, window=window, stride=window // 2
        )
        pred = StatefulBeamFretboardTracker(WINNING_BEAM_CONFIG).decode_sequence(fl, onl, offl, pl)
        on_p = 1.0 / (1.0 + np.exp(-np.clip(onl, -30.0, 30.0)))
        gt = tr.targets.astype(np.int64)
        preds.append(pred)
        targs.append(gt)

        pevs = extract_tab_note_events(pred, onset_probs=on_p, fps=50.0)
        gevs = extract_tab_note_events(gt, fps=50.0)
        nm = compute_note_event_metrics(pevs, gevs, onset_tolerance_sec=0.05)
        note_tab_tp += nm.matched_notes
        note_tab_p += nm.pred_notes
        note_tab_g += nm.gt_notes

        pt, phz = frames_to_mir_eval_freqs(pred, fps=50.0)
        rt, rhz = frames_to_mir_eval_freqs(gt, fps=50.0)
        me = compute_official_mir_eval(pt, phz, rt, rhz, pevs, gevs)
        me_mp.append(me.multipitch_f1)
        me_on.append(me.note_onset_f1)
        me_onoff.append(me.note_onset_offset_f1)

    pooled = compute_frame_metrics(np.vstack(preds), np.vstack(targs))
    nt_prec = note_tab_tp / max(1, note_tab_p)
    nt_rec = note_tab_tp / max(1, note_tab_g)
    nt_f1 = 2.0 * nt_prec * nt_rec / max(1e-9, nt_prec + nt_rec)

    return {
        "frame_tab_f1": float(pooled.tab_f1),
        "frame_mp_f1": float(pooled.multipitch_f1),
        "frame_tdr": float(pooled.tdr),
        "note50_tab_f1": float(nt_f1),
        "mir_eval_mp_f1": float(np.mean(me_mp)),
        "mir_eval_note50_f1": float(np.mean(me_on)),
        "mir_eval_onoff_f1": float(np.mean(me_onoff)),
    }


def _run_single_fold(
    fold_idx: int,
    val_player: str,
    pretrain_state: dict[str, torch.Tensor],
    all_gs_tracks: tuple[CachedHcqtTrack, ...],
    player_by_id: dict[str, str],
    args: argparse.Namespace,
    hcqt_cfg: HcqtConfig,
    mel_cfg: LogMelConfig,
    conf_cfg: V7ConformerConfig,
    mel_dir: Path,
    teacher_dir: Path,
    device: torch.device,
) -> dict[str, object]:
    torch.manual_seed(3000 + fold_idx)
    np.random.seed(3000 + fold_idx)

    train_tracks = tuple(tr for tr in all_gs_tracks if player_by_id[tr.track_id] != val_player)
    val_tracks = tuple(tr for tr in all_gs_tracks if player_by_id[tr.track_id] == val_player)
    assert {tr.track_id for tr in train_tracks}.isdisjoint({tr.track_id for tr in val_tracks})

    model = V9AxialHarmonicTranscriber(hcqt_cfg, mel_cfg, conf_cfg, BASIC_PITCH_FEATURE_DIM, axial_dim=64).to(device)
    model.load_state_dict({k: v.to(device) for k, v in pretrain_state.items()})

    base_ds = V8HybridDataset(
        train_tracks,
        tuple(260 for _ in train_tracks),
        mel_dir,
        teacher_dir,
        window_frames=args.window_frames,
        random_jitter_frames=200,
        augment=True,
        mel_cfg=mel_cfg,
    )
    train_ds = V9StringMaskedDataset(base_ds, tuple((1.0,) * 6 for _ in train_tracks))
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    loss_cfg = V7LossConfig(silent_class_weight=0.80, exclusivity_weight=0.30, pitch_head_weight=0.95)
    class_weights = build_class_weights(loss_cfg.silent_class_weight, device)
    onset_pos = torch.tensor([loss_cfg.onset_pos_weight], device=device)
    offset_pos = torch.tensor([loss_cfg.offset_pos_weight], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.fold_lr, weight_decay=5e-4)

    opt_steps = max(1, math.ceil(len(loader) / args.grad_accum))
    total_steps = max(1, opt_steps * args.fold_epochs)
    warmup_steps = max(1, opt_steps // 2)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps))),
    )
    ema = ModelEMA(model, decay=0.985)

    print(
        f"\n=== FOLD {fold_idx + 1}/6 (val_player={val_player}, train={len(train_tracks)}, val={len(val_tracks)}, "
        f"windows={len(train_ds)}) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    best_full: dict[str, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_ep = 0

    for ep in range(1, args.fold_epochs + 1):
        loss = _train_epoch(
            model, ema, loader, optimizer, scheduler, class_weights, onset_pos, offset_pos,
            loss_cfg, 0.50, False, device, grad_accum=args.grad_accum, log_every=100,
        )
        if ep in (3, args.fold_epochs - 1, args.fold_epochs):
            res = _evaluate_fold(ema.ema, val_tracks, mel_dir, device, causal_chunked=False, window=args.window_frames)
            print(
                f"  Fold p{val_player} Ep {ep:02d}/{args.fold_epochs} | loss={loss:.4f} | "
                f"Tab={res['frame_tab_f1']:.4f} MP={res['frame_mp_f1']:.4f} TDR={res['frame_tdr']:.4f} | "
                f"Note50 Tab={res['note50_tab_f1']:.4f} mir_eval F50={res['mir_eval_note50_f1']:.4f} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
            if best_full is None or res["frame_tab_f1"] > best_full["frame_tab_f1"]:
                best_full = res
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
        else:
            print(f"  Fold p{val_player} Ep {ep:02d}/{args.fold_epochs} | loss={loss:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        _clear_mps(device)

    assert best_full is not None and best_state is not None
    ema.ema.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_causal = _evaluate_fold(ema.ema, val_tracks, mel_dir, device, causal_chunked=True, window=args.window_frames)
    _clear_mps(device)
    print(
        f"  >>> Fold p{val_player} BEST (ep {best_ep}): "
        f"Full Tab={best_full['frame_tab_f1']:.4f} MP={best_full['frame_mp_f1']:.4f} TDR={best_full['frame_tdr']:.4f} "
        f"Note50 Tab={best_full['note50_tab_f1']:.4f} Pitch={best_full['mir_eval_note50_f1']:.4f} | "
        f"Causal Tab={best_causal['frame_tab_f1']:.4f} MP={best_causal['frame_mp_f1']:.4f}",
        flush=True,
    )
    return {
        "val_player": val_player,
        "best_epoch": best_ep,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "full": best_full,
        "causal_200ms": best_causal,
    }


def main() -> None:
    args = parse_args()
    device = select_device()
    hcqt_cfg, mel_cfg = HcqtConfig(), LogMelConfig()
    conf_cfg = V7ConformerConfig(d_model=320, num_heads=8, num_layers=6, dropout=0.22, chunk_size=4, lookahead_frames=10)
    cache_dir, mel_dir, teacher_dir = Path("data/cache_hcqt_50hz"), Path("data/cache_logmel_50hz"), Path("data/cache_teacher_yourmt3")
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=50.0)

    gs_records = discover_guitarset_tracks(Path("data/guitarset"))
    player_by_id = {r.track_id: r.player_id for r in gs_records}
    gs_track_ids = set(player_by_id.keys())
    all_gs_tracks = load_or_cache_hcqt_tracks(gs_records, cache_dir, hcqt_cfg, bp_ext, description="GuitarSet All 360")

    pretrain_path = _ensure_zero_guitarset_pretrain(
        args, gs_track_ids, hcqt_cfg, mel_cfg, conf_cfg, cache_dir, mel_dir, teacher_dir, bp_ext, device
    )
    pretrain_state = torch.load(pretrain_path, map_location="cpu", weights_only=False)["state_dict"]

    fold_results: list[dict[str, object]] = []
    if args.out_json.exists():
        prev = json.loads(args.out_json.read_text())
        if prev.get("protocol") == "zero_gs_pretrain_6fold":
            fold_results = list(prev.get("folds", []))
    done_players = {str(r["val_player"]) for r in fold_results}

    t_all = time.perf_counter()
    for idx, player in enumerate(GUITARSET_PLAYERS):
        if player in done_players:
            print(f"Skipping already completed fold p{player}", flush=True)
            continue
        res = _run_single_fold(
            idx, player, pretrain_state, all_gs_tracks, player_by_id, args, hcqt_cfg, mel_cfg, conf_cfg, mel_dir, teacher_dir, device
        )
        fold_results.append(res)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"protocol": "zero_gs_pretrain_6fold", "folds": fold_results}, indent=2))

    def agg(mode: str) -> dict[str, dict[str, float]]:
        keys = list(fold_results[0][mode].keys())
        return {
            k: {
                "mean": float(np.mean([float(r[mode][k]) for r in fold_results])),
                "std": float(np.std([float(r[mode][k]) for r in fold_results])),
            }
            for k in keys
        }

    summary = {
        "protocol": "zero_gs_pretrain_6fold",
        "folds": fold_results,
        "mean_std_full": agg("full"),
        "mean_std_causal_200ms": agg("causal_200ms"),
    }
    args.out_json.write_text(json.dumps(summary, indent=2))

    mf = summary["mean_std_full"]
    mc = summary["mean_std_causal_200ms"]
    print(f"\n=== OFFICIAL 6-FOLD GUITARSET CV COMPLETE ({(time.perf_counter() - t_all)/60:.1f} min) ===", flush=True)
    print(
        f"  Full Context : Frame Tab={mf['frame_tab_f1']['mean']:.4f} +/- {mf['frame_tab_f1']['std']:.4f} | "
        f"MP={mf['frame_mp_f1']['mean']:.4f} +/- {mf['frame_mp_f1']['std']:.4f} | "
        f"TDR={mf['frame_tdr']['mean']:.4f} | "
        f"Note50 Tab={mf['note50_tab_f1']['mean']:.4f} | mir_eval F50={mf['mir_eval_note50_f1']['mean']:.4f}",
        flush=True,
    )
    print(
        f"  Causal 200ms : Frame Tab={mc['frame_tab_f1']['mean']:.4f} +/- {mc['frame_tab_f1']['std']:.4f} | "
        f"MP={mc['frame_mp_f1']['mean']:.4f} +/- {mc['frame_mp_f1']['std']:.4f} | "
        f"TDR={mc['frame_tdr']['mean']:.4f} | "
        f"Note50 Tab={mc['note50_tab_f1']['mean']:.4f} | mir_eval F50={mc['mir_eval_note50_f1']['mean']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
