"""Train and A/B-benchmark the causal Event-Level Cross-Attention Head atop frozen v2."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from guitar_ml.config import TrainConfig
from guitar_ml.data import TrackRecord, discover_guitarset_tracks, split_tracks_by_player
from guitar_ml.data.basic_pitch import (
    BASIC_PITCH_FEATURE_DIM,
    BasicPitchExtractor,
    DEFAULT_BASIC_PITCH_ONNX,
)
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.hcqt_dataset import (
    CachedHcqtTrack,
    HcqtWindowDataset,
    load_or_cache_hcqt_tracks,
)
from guitar_ml.data.idmt import discover_idmt_tracks
from guitar_ml.decoding import ErgonomicDecodeConfig, decode_ergonomic_frames
from guitar_ml.evaluation.metrics import EvaluationMetrics, compute_frame_metrics
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.event_cross_attention import (
    EventCrossAttentionConfig,
    EventCrossAttentionHead,
)
from guitar_ml.models.hcqt_transcriber import HcqtConformerTranscriber
from guitar_ml.training.trainer import (
    build_frame_loss,
    compute_batch_frame_loss,
    compute_multipitch_bce_loss,
    select_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Event-Level Cross-Attention head on v2.")
    parser.add_argument("--v2-checkpoint", type=Path, default=Path("checkpoints/v2_hcqt_conformer.pt"))
    parser.add_argument("--out-checkpoint", type=Path, default=Path("checkpoints/v2_event_cross_attention.pt"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache_hcqt_50hz"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6e-4)
    return parser.parse_args()


def _load_frozen_v2(
    ckpt_path: Path, device: torch.device
) -> tuple[HcqtConformerTranscriber, HcqtConfig, ConformerConfig]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    hcqt_cfg = HcqtConfig(**ckpt["hcqt_config"])
    conf_cfg = ConformerConfig(**ckpt["conformer_config"])
    model = HcqtConformerTranscriber(
        hcqt_cfg, conf_cfg, aux_pitch_dim=BASIC_PITCH_FEATURE_DIM
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, hcqt_cfg, conf_cfg


@torch.no_grad()
def _collect_track_predictions(
    v2_model: HcqtConformerTranscriber,
    xa_head: EventCrossAttentionHead,
    tracks: tuple[CachedHcqtTrack, ...],
    window_frames: int,
    device: torch.device,
) -> tuple[EvaluationMetrics, EvaluationMetrics, EvaluationMetrics, EvaluationMetrics]:
    """Compare Raw v2, v2+Ergonomic, v2+EventXA, and v2+EventXA+Ergonomic on full tracks."""
    xa_head.eval()
    erg_cfg = ErgonomicDecodeConfig()
    raw_p, erg_p, xa_p, xa_erg_p, tgts = [], [], [], [], []

    for tr in tracks:
        fl_c, ol_c, xa_c = [], [], []
        for s in range(0, len(tr.hcqt), window_frames):
            h = torch.from_numpy(tr.hcqt[s : s + window_frames].astype(np.float32)).unsqueeze(0).to(device)
            b = torch.from_numpy(tr.basic_pitch[s : s + window_frames].astype(np.float32)).unsqueeze(0).to(device)
            enc = v2_model.encode(h, b)
            out = v2_model.decode_head(enc)
            xa_logits = xa_head.infer_sequence(enc, out.frame_logits, out.onset_logits)
            fl_c.append(out.frame_logits[0].cpu().numpy())
            ol_c.append(out.onset_logits[0].cpu().numpy())
            xa_c.append(xa_logits[0].cpu().numpy())

        fl = np.concatenate(fl_c, axis=0)
        ol = np.concatenate(ol_c, axis=0)
        xl = np.concatenate(xa_c, axis=0)
        raw_p.append(np.argmax(fl, axis=-1))
        erg_p.append(decode_ergonomic_frames(fl, ol, erg_cfg).frets)
        xa_p.append(np.argmax(xl, axis=-1))
        xa_erg_p.append(decode_ergonomic_frames(xl, ol, erg_cfg).frets)
        tgts.append(tr.targets)

    y_true = np.concatenate(tgts, axis=0)
    return (
        compute_frame_metrics(np.concatenate(raw_p, 0), y_true),
        compute_frame_metrics(np.concatenate(erg_p, 0), y_true),
        compute_frame_metrics(np.concatenate(xa_p, 0), y_true),
        compute_frame_metrics(np.concatenate(xa_erg_p, 0), y_true),
    )


def _train_epoch(
    v2_model: HcqtConformerTranscriber,
    xa_head: EventCrossAttentionHead,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.CrossEntropyLoss,
    device: torch.device,
) -> float:
    xa_head.train()
    total_loss = 0.0
    batches = 0
    for hcqt, bp, targets, _ in loader:
        hcqt, bp, targets = hcqt.to(device), bp.to(device), targets.to(device)
        with torch.no_grad():
            enc = v2_model.encode(hcqt, bp)
            base_out = v2_model.decode_head(enc)

        optimizer.zero_grad(set_to_none=True)
        refined = xa_head.forward_teacher_forced(
            enc, base_out.frame_logits, base_out.onset_logits, targets
        )
        loss = compute_batch_frame_loss(refined, targets, criterion) + compute_multipitch_bce_loss(
            refined, targets
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(xa_head.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += float(loss.item())
        batches += 1
    return total_loss / max(1, batches)


def _discover_egdb_amps(egdb_root: Path) -> tuple[TrackRecord, ...]:
    extra: list[TrackRecord] = []
    for subdir in ("audio_Ftwin", "audio_JCjazz"):
        if (egdb_root / subdir).exists():
            recs = discover_egdb_tracks(egdb_root, audio_subdir=subdir)
            extra.extend(r for r in recs if r.player_id == "egdb_train")
    return tuple(extra)


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    device = select_device()

    v2_model, hcqt_cfg, conf_cfg = _load_frozen_v2(args.v2_checkpoint, device)
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=hcqt_cfg.frame_rate_hz)

    gs_train_r, gs_val_r = split_tracks_by_player(discover_guitarset_tracks(Path("data/guitarset")), "05")
    egdb_di = discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI")
    egdb_train_r = tuple(r for r in egdb_di if r.player_id == "egdb_train")
    egdb_val_r = tuple(r for r in egdb_di if r.player_id == "egdb_val")
    egdb_amps_r = _discover_egdb_amps(Path("data/egdb"))
    idmt_r = discover_idmt_tracks(Path("data/idmt_smt_guitar"))
    egset_r = tuple(
        TrackRecord(f"egset12_{w.stem}", "egset12", w, w.with_suffix(".jams"))
        for w in sorted(Path("data/egset12").glob("*.wav"))
        if w.with_suffix(".jams").exists()
    )

    gs_train = load_or_cache_hcqt_tracks(gs_train_r, args.cache_dir, hcqt_cfg, bp_ext)
    gs_val = load_or_cache_hcqt_tracks(gs_val_r, args.cache_dir, hcqt_cfg, bp_ext)
    egdb_train = load_or_cache_hcqt_tracks(egdb_train_r, args.cache_dir, hcqt_cfg, bp_ext)
    egdb_val = load_or_cache_hcqt_tracks(egdb_val_r, args.cache_dir, hcqt_cfg, bp_ext)
    egdb_amps = load_or_cache_hcqt_tracks(egdb_amps_r, args.cache_dir, hcqt_cfg, bp_ext)
    idmt_train = load_or_cache_hcqt_tracks(idmt_r, args.cache_dir, hcqt_cfg, bp_ext)
    egset_val = load_or_cache_hcqt_tracks(egset_r, args.cache_dir, hcqt_cfg, bp_ext)

    train_ds = HcqtWindowDataset(
        gs_train + (egdb_train * 2) + egdb_amps + idmt_train,
        window_frames=200,
        hop_frames=160,
        augment=False,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    xa_cfg = EventCrossAttentionConfig(d_model=conf_cfg.d_model, num_heads=conf_cfg.num_heads)
    xa_head = EventCrossAttentionHead(xa_cfg).to(device)
    params = sum(p.numel() for p in xa_head.parameters())
    print(f"EventCrossAttentionHead: {params:,} params | {len(train_ds)} windows | device={device}", flush=True)

    train_cfg = TrainConfig(epochs=args.epochs, learning_rate=args.lr)
    criterion = build_frame_loss(train_cfg.silent_class_weight, device)
    optimizer = torch.optim.AdamW(xa_head.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_tab_f1 = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss = _train_epoch(v2_model, xa_head, train_loader, optimizer, criterion, device)
        scheduler.step()
        _, _, xa_m, xa_erg_m = _collect_track_predictions(v2_model, xa_head, egdb_val, 200, device)
        dt = time.perf_counter() - t0
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({dt:.0f}s) | loss={train_loss:.4f} | "
            f"EGDB DI EventXA: MP={xa_m.multipitch_f1:.3f} Tab={xa_m.tab_f1:.3f} TDR={xa_m.tdr:.3f} | "
            f"+Erg: MP={xa_erg_m.multipitch_f1:.3f} Tab={xa_erg_m.tab_f1:.3f} TDR={xa_erg_m.tdr:.3f}",
            flush=True,
        )
        if xa_m.tab_f1 > best_tab_f1:
            best_tab_f1 = xa_m.tab_f1
            torch.save(
                {"state_dict": xa_head.state_dict(), "xa_config": asdict(xa_cfg), "epoch": epoch},
                args.out_checkpoint,
            )

    best_ckpt = torch.load(args.out_checkpoint, map_location="cpu", weights_only=True)
    xa_head.load_state_dict(best_ckpt["state_dict"])
    print("\n=== FINAL HEAD-TO-HEAD A/B BENCHMARK (ALL 3 DATASETS) ===", flush=True)
    for name, tracks in [("EGDB Clean DI", egdb_val), ("EGSet12 Electric", egset_val), ("GuitarSet Acoustic", gs_val)]:
        m_raw, m_erg, m_xa, m_xa_erg = _collect_track_predictions(v2_model, xa_head, tracks, 200, device)
        print(f"\n[{name}]", flush=True)
        print(f"  Raw v2           : MP={m_raw.multipitch_f1:.3f} | Tab={m_raw.tab_f1:.3f} | TDR={m_raw.tdr:.3f}", flush=True)
        print(f"  v2 + Ergonomic   : MP={m_erg.multipitch_f1:.3f} | Tab={m_erg.tab_f1:.3f} | TDR={m_erg.tdr:.3f}", flush=True)
        print(f"  v2 + EventXA     : MP={m_xa.multipitch_f1:.3f} | Tab={m_xa.tab_f1:.3f} | TDR={m_xa.tdr:.3f}", flush=True)
        print(f"  v2 + EventXA+Erg : MP={m_xa_erg.multipitch_f1:.3f} | Tab={m_xa_erg.tab_f1:.3f} | TDR={m_xa_erg.tdr:.3f}", flush=True)


if __name__ == "__main__":
    main()
