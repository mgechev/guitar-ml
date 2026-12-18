"""v8 Hybrid Semitone-Axial Trainer: Log-HCQT + 20ms Log-Mel + BasicPitch + 48-Semitone RoPE Conformer."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from guitar_ml.config import NUM_STRINGS
from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, BasicPitchExtractor, DEFAULT_BASIC_PITCH_ONNX, GUITAR_NUM_PITCHES
from guitar_ml.data.gaps import load_or_cache_gaps_split
from guitar_ml.data.guitartechs import discover_guitartechs_tracks
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack, _read_hcqt_cache
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.data.v8_dataset import V8HybridDataset
from guitar_ml.decoding.ergonomic import ErgonomicDecodeConfig
from guitar_ml.evaluation.metrics import compute_frame_metrics
from guitar_ml.evaluation.note_events import compute_note_event_metrics, extract_tab_note_events
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v8_hybrid import V8HybridSemitoneTranscriber
from guitar_ml.training import select_device
from guitar_ml.training.v3_trainer import V3DecodeConfig, decode_v3_offset_ergonomic
from guitar_ml.training.v6_losses import build_class_weights
from guitar_ml.training.v7_losses import V7LossConfig, compute_v7_total_loss
from scripts.train_v3_transcriber import _load_all_splits
from scripts.train_v5_multiguitar import _measure_open_string_shift, _sigmoid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train v8 Hybrid Semitone-Axial RoPE Conformer.")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=40)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--wd", type=float, default=2e-4)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--dual-mode-causal-prob", type=float, default=0.50, help="Fraction of steps using 200ms lookahead.")
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/v8_hybrid_semitone.pt"))
    p.add_argument("--warm-start", type=Path, default=None)
    return p.parse_args()


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ep, p in zip(self.ema.parameters(), model.parameters()):
            ep.mul_(self.decay).add_(p, alpha=1.0 - self.decay)
        for eb, b in zip(self.ema.buffers(), model.buffers()):
            eb.copy_(b)


def _load_cached_ids(ids: list[str], cache_dir: Path) -> tuple[CachedHcqtTrack, ...]:
    out: list[CachedHcqtTrack] = []
    for tid in ids:
        f = cache_dir / f"{tid}.npz"
        if f.exists():
            out.append(_read_hcqt_cache(tid, f))
    return tuple(out)


@torch.no_grad()
def predict_v8_track(
    model: nn.Module,
    track: CachedHcqtTrack,
    mel_dir: Path,
    device: torch.device,
    causal_chunked: bool = False,
    window: int = 200,
    stride: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """50%-overlap inference supporting both full-context and 200ms near-real-time causal mode."""
    model.eval()
    total = track.hcqt.shape[0]
    mel_path = mel_dir / f"{track.track_id}.npy"
    mel_arr = np.load(mel_path) if mel_path.exists() else None

    f_sum = np.zeros((total, NUM_STRINGS, 21), dtype=np.float32)
    on_sum = np.zeros((total, NUM_STRINGS), dtype=np.float32)
    off_sum = np.zeros((total, NUM_STRINGS), dtype=np.float32)
    p_sum = np.zeros((total, GUITAR_NUM_PITCHES), dtype=np.float32)
    counts = np.zeros((total, 1), dtype=np.float32)

    starts = list(range(0, max(1, total - window + 1), stride))
    if starts[-1] + window < total:
        starts.append(max(0, total - window))

    for s in starts:
        e = min(total, s + window)
        length = e - s
        hcqt = torch.from_numpy(track.hcqt[s:e].astype(np.float32)).unsqueeze(0).to(device)
        bp = torch.from_numpy(track.basic_pitch[s:e].astype(np.float32)).unsqueeze(0).to(device)
        if mel_arr is not None:
            mel_np = mel_arr[s:e].astype(np.float32)
            if len(mel_np) < length:
                mel_np = np.vstack([mel_np, np.full((length - len(mel_np), 64), -1.5, dtype=np.float32)])
            mel = torch.from_numpy(mel_np).unsqueeze(0).to(device)
        else:
            mel = torch.full((1, length, 64), -1.5, device=device)

        out = model(hcqt, bp, mel, causal_chunked=causal_chunked)
        ramp = np.linspace(0.5, 1.0, length // 2, dtype=np.float32)
        w = np.concatenate([ramp, np.ones(length - 2 * len(ramp), dtype=np.float32), ramp[::-1]])
        f_sum[s:e] += out.frame_logits[0].cpu().numpy() * w[:, None, None]
        on_sum[s:e] += out.onset_logits[0].cpu().numpy() * w[:, None]
        off_sum[s:e] += out.offset_logits[0].cpu().numpy() * w[:, None]
        p_sum[s:e] += out.pitch_logits[0].cpu().numpy() * w[:, None]
        counts[s:e] += w[:, None]

    counts = np.maximum(counts, 1e-6)
    return f_sum / counts[:, :, None], on_sum / counts, off_sum / counts, p_sum / counts


def _aggregate_note_metrics(
    preds: list[np.ndarray],
    onset_logits: list[np.ndarray],
    tracks: tuple[CachedHcqtTrack, ...],
) -> tuple[float, float]:
    all_pe, all_ge = [], []
    t_off = 0.0
    for pr, onl, tr in zip(preds, onset_logits, tracks):
        pe = extract_tab_note_events(pr, _sigmoid(onl), fps=50.0)
        ge = extract_tab_note_events(tr.targets.astype(np.int64), tr.onsets.astype(np.float32), fps=50.0)
        for ev in pe:
            all_pe.append(type(ev)(ev.string_index, ev.fret, ev.midi_pitch, ev.onset_frame, ev.offset_frame, ev.onset_sec + t_off, ev.offset_sec + t_off))
        for ev in ge:
            all_ge.append(type(ev)(ev.string_index, ev.fret, ev.midi_pitch, ev.onset_frame, ev.offset_frame, ev.onset_sec + t_off, ev.offset_sec + t_off))
        t_off += len(tr.targets) / 50.0 + 5.0
    nm = compute_note_event_metrics(all_pe, all_ge, onset_tolerance_sec=0.05)
    return nm.note_tab_f1, nm.note_pitch_f1


def evaluate_v8_splits(
    model: nn.Module,
    eval_splits: dict[str, tuple[CachedHcqtTrack, ...]],
    mel_dir: Path,
    device: torch.device,
    label: str,
    causal_chunked: bool = False,
) -> tuple[float, float]:
    mode_tag = "Causal 200ms" if causal_chunked else "Full Context"
    print(f"\n--- {label} ({mode_tag}) ---", flush=True)
    erg_cfg = V3DecodeConfig(ergonomic_config=ErgonomicDecodeConfig(silent_logit_bias=0.0))
    core_names = ("GAPS Nylon (8)", "EGSet12 Elec (12)", "EGDB DI (40)", "GuitarSet (60)")
    core_tabs, core_mps, core_ntabs, core_npitch = [], [], [], []

    for name, tracks in eval_splits.items():
        if not tracks:
            continue
        preds, onls, targs = [], [], []
        for tr in tracks:
            fl, onl, offl, _ = predict_v8_track(model, tr, mel_dir, device, causal_chunked=causal_chunked)
            preds.append(decode_v3_offset_ergonomic(fl, onl, offl, erg_cfg))
            onls.append(onl)
            targs.append(tr.targets.astype(np.int64))
        m = compute_frame_metrics(np.vstack(preds), np.vstack(targs))
        ntab, npitch = _aggregate_note_metrics(preds, onls, tracks)
        open_acc, _, _ = _measure_open_string_shift(preds, targs)
        if name in core_names:
            core_tabs.append(m.tab_f1)
            core_mps.append(m.multipitch_f1)
            core_ntabs.append(ntab)
            core_npitch.append(npitch)
        print(
            f"  {name:20s} | Frame: Tab={m.tab_f1:.3f} MP={m.multipitch_f1:.3f} TDR={m.tdr:.3f} "
            f"| Note50: Tab={ntab:.3f} Pitch={npitch:.3f} | Open={100 * open_acc:4.1f}%",
            flush=True,
        )

    avg_tab, avg_mp = float(np.mean(core_tabs)), float(np.mean(core_mps))
    avg_ntab, avg_npitch = float(np.mean(core_ntabs)), float(np.mean(core_npitch))
    print(
        f"  >>> 4-Split Core Avg ({mode_tag}): Frame Tab={avg_tab:.4f} MP={avg_mp:.4f} | "
        f"Note50 Tab={avg_ntab:.4f} Pitch={avg_npitch:.4f}",
        flush=True,
    )
    return avg_tab, avg_mp


def _train_epoch(
    model: nn.Module,
    ema: ModelEMA,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    class_weights: Tensor,
    onset_pos: Tensor,
    offset_pos: Tensor,
    loss_cfg: V7LossConfig,
    causal_prob: float,
    device: torch.device,
) -> float:
    model.train()
    tot_loss, nb = 0.0, 0
    for batch in loader:
        hcqt, mel, bp, targets, onsets, offsets, pr, po, t_on, has_t = (x.to(device) for x in batch)
        use_causal = bool(torch.rand(1).item() < causal_prob)
        optimizer.zero_grad(set_to_none=True)
        out = model(hcqt, bp, mel, causal_chunked=use_causal)
        loss = compute_v7_total_loss(
            out, targets, onsets, offsets, pr, po, class_weights, onset_pos, offset_pos, loss_cfg, t_on, has_t
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        ema.update(model)
        tot_loss += float(loss.item())
        nb += 1
    return tot_loss / max(1, nb)


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    device = select_device()
    hcqt_cfg, mel_cfg = HcqtConfig(), LogMelConfig()
    cache_dir, mel_dir, teacher_dir = Path("data/cache_hcqt_50hz"), Path("data/cache_logmel_50hz"), Path("data/cache_teacher_yourmt3")

    splits = _load_all_splits(cache_dir, hcqt_cfg)
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=50.0)
    gaps_train = load_or_cache_gaps_split(Path("data/gaps"), "train", cache_dir, hcqt_cfg, bp_ext)
    gaps_test = load_or_cache_gaps_split(Path("data/gaps"), "test", cache_dir, hcqt_cfg, bp_ext)
    gaps_test_full = load_or_cache_gaps_split(Path("data/gaps"), "test_full", cache_dir, hcqt_cfg, bp_ext)
    synth_train = load_or_cache_gaps_split(Path("data/synthtab"), "train", cache_dir, hcqt_cfg, bp_ext)

    gtechs_ids = [r.track_id for r in discover_guitartechs_tracks(Path("data/guitartechs"), perspectives=("di", "amp", "exo"))]
    gtechs_train = _load_cached_ids(gtechs_ids, cache_dir)
    ir_manifest = cache_dir / "ir_amp_manifest.json"
    ir_amp_train = _load_cached_ids(json.loads(ir_manifest.read_text()).get("train", []), cache_dir) if ir_manifest.exists() else ()

    eval_splits = {
        "GAPS Nylon (8)": gaps_test,
        "GAPS Nylon Full (18)": gaps_test_full,
        "EGSet12 Elec (12)": splits["egset12_val"],
        "EGDB DI (40)": splits["egdb_di_val"],
        "GuitarSet (60)": splits["gs_val"],
    }

    # Carefully balanced per-dataset hops so all 4 guitar domains have equal representation!
    groups: list[tuple[tuple[CachedHcqtTrack, ...], int]] = [
        (splits["egdb_di_train"], 140),
        (splits["egdb_amp_train"], 200),
        (ir_amp_train, 180),
        (splits["idmt_train"], 220),
        (splits["gs_train"], 140),
        (gaps_train, 340),       # 173 long tracks (523 min) -> ~4,600 windows!
        (gtechs_train, 750),     # 312 very long tracks (930 min) -> ~3,700 windows!
        (synth_train, 320),      # 300 tracks (188 min) -> ~1,800 windows!
    ]
    train_tracks = tuple(tr for grp, _ in groups for tr in grp)
    train_hops = tuple(hop for grp, hop in groups for _ in grp)

    conf_cfg = V7ConformerConfig(
        d_model=288, num_heads=8, num_layers=6, dropout=0.18, chunk_size=4, lookahead_frames=10
    )
    model = V8HybridSemitoneTranscriber(hcqt_cfg, mel_cfg, conf_cfg, BASIC_PITCH_FEATURE_DIM).to(device)
    if args.warm_start is not None and args.warm_start.exists():
        ck = torch.load(args.warm_start, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
        print(f"Warm-started from {args.warm_start} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    train_ds = V8HybridDataset(
        train_tracks, train_hops, mel_dir, teacher_dir,
        window_frames=200, random_jitter_frames=110, augment=True, mel_cfg=mel_cfg,
    )
    print(
        f"v8 Hybrid Semitone-Axial: params={params_m:.2f}M | tracks={len(train_tracks)} "
        f"(GAPS={len(gaps_train)}, Guitar-TECHS={len(gtechs_train)}, AmpIR={len(ir_amp_train)}, "
        f"GS={len(splits['gs_train'])}, EGDB={len(splits['egdb_di_train'])+len(splits['egdb_amp_train'])}) | "
        f"teacher_onsets={train_ds.num_teacher_tracks} | windows={len(train_ds)}",
        flush=True,
    )
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    loss_cfg = V7LossConfig()
    class_weights = build_class_weights(loss_cfg.silent_class_weight, device)
    onset_pos = torch.tensor([loss_cfg.onset_pos_weight], device=device)
    offset_pos = torch.tensor([loss_cfg.offset_pos_weight], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    total_steps = max(1, len(loader) * args.epochs)
    warmup_steps = max(1, int(len(loader) * args.warmup_epochs))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=0.996)

    best_tab = -1.0
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        avg_loss = _train_epoch(
            model, ema, loader, optimizer, scheduler, class_weights, onset_pos, offset_pos,
            loss_cfg, args.dual_mode_causal_prob, device,
        )
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {ep:02d}/{args.epochs} | train_loss={avg_loss:.4f} | lr={cur_lr:.2e} | elapsed={time.perf_counter()-t0:.0f}s", flush=True)
        full_tab, full_mp = evaluate_v8_splits(ema.ema, eval_splits, mel_dir, device, f"v8 Epoch {ep:02d} (EMA)", causal_chunked=False)
        if ep % 2 == 0 or ep == args.epochs:
            evaluate_v8_splits(ema.ema, eval_splits, mel_dir, device, f"v8 Epoch {ep:02d} (EMA)", causal_chunked=True)
        if full_tab > best_tab:
            best_tab = full_tab
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_version": "v8_hybrid_semitone_rope",
                    "state_dict": ema.ema.state_dict(),
                    "epoch": ep,
                    "hcqt_config": asdict(hcqt_cfg),
                    "logmel_config": asdict(mel_cfg),
                    "conformer_config": asdict(conf_cfg),
                    "best_avg_tab_f1": best_tab,
                    "best_avg_mp_f1": full_mp,
                },
                args.checkpoint,
            )
            print(f"  *** Saved new best v8 checkpoint (Tab={best_tab:.4f}, MP={full_mp:.4f}) -> {args.checkpoint} ***", flush=True)


if __name__ == "__main__":
    main()
