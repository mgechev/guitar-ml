"""v3 multi-task training, differential LR scheduling, and offset-aware evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI, TrainConfig
from guitar_ml.data.basic_pitch import GUITAR_MIN_MIDI, GUITAR_NUM_PITCHES
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack
from guitar_ml.data.v3_dataset import V3Sample
from guitar_ml.decoding.ergonomic import ErgonomicDecodeConfig, decode_ergonomic_frames
from guitar_ml.evaluation.metrics import EvaluationMetrics, compute_frame_metrics
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.v3_transcriber import FactorizedOnsetsOffsetsTranscriber
from guitar_ml.training.trainer import (
    build_frame_loss,
    compute_batch_frame_loss,
    compute_multipitch_bce_loss,
    select_device,
)

DEFAULT_BACKBONE_LR_SCALE: float = 0.25
GRAD_CLIP_NORM: float = 1.0


@dataclass(frozen=True)
class V3LossConfig:
    """Multi-task loss weights for v3 factorized pitch, onset, offset, and fret training."""

    silent_class_weight: float = 0.60
    multipitch_weight: float = 1.0
    pitch_head_weight: float = 0.8
    onset_weight: float = 0.5
    offset_weight: float = 0.5
    onset_pos_weight: float = 8.0
    offset_pos_weight: float = 8.0


@dataclass(frozen=True)
class V3DecodeConfig:
    """Parameters for offset-aware ergonomic decoding on v3 logits."""

    offset_threshold: float = 0.35
    offset_penalty: float = 1.8
    onset_guard_threshold: float = 0.45
    ergonomic_config: ErgonomicDecodeConfig = ErgonomicDecodeConfig(silent_logit_bias=0.15)


@dataclass(frozen=True)
class V3EpochReport:
    """Per-epoch training loss and validation metrics for v3."""

    epoch: int
    train_loss: float
    val_loss: float
    metrics: EvaluationMetrics


def compute_pitch_head_bce_loss(pitch_logits: Tensor, targets: Tensor) -> Tensor:
    """Compute direct 49-pitch BCE-with-logits supervision from [B, T, 6] fret targets."""
    batch_size, num_frames = targets.shape[:2]
    target_pitch = torch.zeros(
        (batch_size, num_frames, GUITAR_NUM_PITCHES), dtype=torch.float32, device=pitch_logits.device
    )
    for string_idx in range(NUM_STRINGS):
        base_offset = STANDARD_TUNING_MIDI[string_idx] - GUITAR_MIN_MIDI
        frets = targets[:, :, string_idx]
        active = frets != SILENT_CLASS
        if not torch.any(active):
            continue
        pitch_idx = (frets[active] + base_offset).clamp(0, GUITAR_NUM_PITCHES - 1)
        b_idx, t_idx = torch.where(active)
        target_pitch[b_idx, t_idx, pitch_idx] = 1.0
    return nn.functional.binary_cross_entropy_with_logits(pitch_logits, target_pitch)


def _sigmoid_np(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float32, copy=False), -30.0, 30.0)))


def decode_v3_offset_ergonomic(
    frame_logits: np.ndarray,
    onset_logits: np.ndarray,
    offset_logits: np.ndarray,
    config: V3DecodeConfig | None = None,
) -> np.ndarray:
    """Decode v3 logits using offset-gated active-fret suppression + ergonomic Viterbi."""
    cfg = config or V3DecodeConfig()
    if len(frame_logits) == 0:
        return np.empty((0, NUM_STRINGS), dtype=np.int64)
    offset_probs = _sigmoid_np(offset_logits)
    onset_probs = _sigmoid_np(onset_logits)
    adjusted = np.array(frame_logits, dtype=np.float32, copy=True)
    release_mask = (offset_probs >= cfg.offset_threshold) & (onset_probs < cfg.onset_guard_threshold)
    if np.any(release_mask):
        adjusted[release_mask, :SILENT_CLASS] -= cfg.offset_penalty * offset_probs[release_mask, None]
    return decode_ergonomic_frames(adjusted, onset_logits, config=cfg.ergonomic_config).frets


def _build_v3_optimizer(
    model: FactorizedOnsetsOffsetsTranscriber,
    train_config: TrainConfig,
    warm_started: bool,
    backbone_lr_scale: float = DEFAULT_BACKBONE_LR_SCALE,
) -> torch.optim.AdamW:
    if not warm_started:
        return torch.optim.AdamW(
            model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay
        )
    return torch.optim.AdamW(
        [
            {"params": model.backbone_parameters(), "lr": train_config.learning_rate * backbone_lr_scale},
            {"params": model.head_parameters(), "lr": train_config.learning_rate},
        ],
        weight_decay=train_config.weight_decay,
    )


def _train_v3_epoch(
    model: FactorizedOnsetsOffsetsTranscriber,
    loader: DataLoader[V3Sample],
    optimizer: torch.optim.Optimizer,
    frame_criterion: nn.CrossEntropyLoss,
    onset_criterion: nn.BCEWithLogitsLoss,
    offset_criterion: nn.BCEWithLogitsLoss,
    loss_cfg: V3LossConfig,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0
    for hcqt, bp, targets, onsets, offsets in loader:
        hcqt, bp = hcqt.to(device), bp.to(device)
        targets, onsets, offsets = targets.to(device), onsets.to(device), offsets.to(device)
        optimizer.zero_grad(set_to_none=True)
        out = model(hcqt, bp)
        loss = (
            compute_batch_frame_loss(out.frame_logits, targets, frame_criterion)
            + loss_cfg.multipitch_weight * compute_multipitch_bce_loss(out.frame_logits, targets)
            + loss_cfg.pitch_head_weight * compute_pitch_head_bce_loss(out.pitch_logits, targets)
            + loss_cfg.onset_weight * onset_criterion(out.onset_logits, onsets)
            + loss_cfg.offset_weight * offset_criterion(out.offset_logits, offsets)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
        optimizer.step()
        total_loss += float(loss.item())
        num_batches += 1
    return total_loss / max(1, num_batches)


@torch.no_grad()
def _evaluate_v3_loader(
    model: FactorizedOnsetsOffsetsTranscriber,
    loader: DataLoader[V3Sample],
    frame_criterion: nn.CrossEntropyLoss,
    device: torch.device,
) -> tuple[float, EvaluationMetrics]:
    model.eval()
    total_loss, num_batches = 0.0, 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    for hcqt, bp, targets, _, _ in loader:
        hcqt, bp, targets = hcqt.to(device), bp.to(device), targets.to(device)
        out = model(hcqt, bp)
        total_loss += float(compute_batch_frame_loss(out.frame_logits, targets, frame_criterion).item())
        all_preds.append(torch.argmax(out.frame_logits, dim=-1).cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        num_batches += 1
    metrics = compute_frame_metrics(np.concatenate(all_preds, axis=0), np.concatenate(all_targets, axis=0))
    return total_loss / max(1, num_batches), metrics


@torch.no_grad()
def _predict_track_logits(
    model: FactorizedOnsetsOffsetsTranscriber,
    track: CachedHcqtTrack,
    window_frames: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame_chunks, onset_chunks, offset_chunks = [], [], []
    for start in range(0, len(track.hcqt), window_frames):
        end = start + window_frames
        h_t = torch.from_numpy(track.hcqt[start:end].astype(np.float32)).unsqueeze(0).to(device)
        bp_t = torch.from_numpy(track.basic_pitch[start:end].astype(np.float32)).unsqueeze(0).to(device)
        out = model(h_t, bp_t)
        frame_chunks.append(out.frame_logits[0].cpu().numpy())
        onset_chunks.append(out.onset_logits[0].cpu().numpy())
        offset_chunks.append(out.offset_logits[0].cpu().numpy())
    return (
        np.concatenate(frame_chunks, axis=0),
        np.concatenate(onset_chunks, axis=0),
        np.concatenate(offset_chunks, axis=0),
    )


@torch.no_grad()
def evaluate_v3_tracks(
    model: FactorizedOnsetsOffsetsTranscriber,
    tracks: tuple[CachedHcqtTrack, ...],
    window_frames: int,
    device: torch.device,
    decode_config: V3DecodeConfig | None = None,
) -> tuple[EvaluationMetrics, EvaluationMetrics]:
    """Evaluate v3 on full tracks returning (raw_argmax_metrics, offset_ergonomic_metrics)."""
    model.eval()
    raw_preds, decoded_preds, all_targets = [], [], []
    for track in tracks:
        frame_logits, onset_logits, offset_logits = _predict_track_logits(
            model, track, window_frames, device
        )
        raw_preds.append(np.argmax(frame_logits, axis=-1))
        decoded_preds.append(
            decode_v3_offset_ergonomic(frame_logits, onset_logits, offset_logits, decode_config)
        )
        all_targets.append(track.targets)
    targets_merged = np.concatenate(all_targets, axis=0)
    return (
        compute_frame_metrics(np.concatenate(raw_preds, axis=0), targets_merged),
        compute_frame_metrics(np.concatenate(decoded_preds, axis=0), targets_merged),
    )


def _save_v3_checkpoint(
    checkpoint_path: Path,
    model: FactorizedOnsetsOffsetsTranscriber,
    hcqt_config: HcqtConfig,
    conformer_config: ConformerConfig,
    metrics: EvaluationMetrics,
    epoch: int,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_version": "v3", "state_dict": model.state_dict(), "epoch": epoch,
        "hcqt_config": asdict(hcqt_config), "conformer_config": asdict(conformer_config),
        "val_metrics": asdict(metrics),
    }
    torch.save(payload, checkpoint_path)


def _log_v3_epoch(report: V3EpochReport) -> None:
    m = report.metrics
    print(
        f"Epoch {report.epoch:02d} | train_loss={report.train_loss:.4f} val_loss={report.val_loss:.4f} | "
        f"MP F1={m.multipitch_f1:.3f} | "
        f"Tab F1={m.tab_f1:.3f} (P={m.tab_precision:.3f} R={m.tab_recall:.3f}) | TDR={m.tdr:.3f}",
        flush=True,
    )


def fit_v3_transcriber(
    model: FactorizedOnsetsOffsetsTranscriber,
    train_loader: DataLoader[V3Sample],
    val_loader: DataLoader[V3Sample],
    hcqt_config: HcqtConfig,
    conformer_config: ConformerConfig,
    train_config: TrainConfig,
    checkpoint_path: Path,
    loss_config: V3LossConfig | None = None,
    warm_started: bool = False,
    backbone_lr_scale: float = DEFAULT_BACKBONE_LR_SCALE,
) -> tuple[V3EpochReport, ...]:
    """Train v3 factorized transcriber with multi-task loss and differential warm-start LRs."""
    loss_cfg = loss_config or V3LossConfig(silent_class_weight=train_config.silent_class_weight)
    device = select_device()
    model.to(device)
    frame_criterion = build_frame_loss(loss_cfg.silent_class_weight, device)
    onset_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([loss_cfg.onset_pos_weight], dtype=torch.float32, device=device)
    )
    offset_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([loss_cfg.offset_pos_weight], dtype=torch.float32, device=device)
    )
    optimizer = _build_v3_optimizer(model, train_config, warm_started, backbone_lr_scale)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, train_config.epochs))

    best_tab_f1, history = -1.0, []
    for epoch in range(1, train_config.epochs + 1):
        train_loss = _train_v3_epoch(
            model, train_loader, optimizer, frame_criterion, onset_criterion, offset_criterion, loss_cfg, device
        )
        val_loss, metrics = _evaluate_v3_loader(model, val_loader, frame_criterion, device)
        scheduler.step()
        report = V3EpochReport(epoch, train_loss, val_loss, metrics)
        history.append(report)
        _log_v3_epoch(report)
        if metrics.tab_f1 > best_tab_f1:
            best_tab_f1 = metrics.tab_f1
            _save_v3_checkpoint(checkpoint_path, model, hcqt_config, conformer_config, metrics, epoch)
    return tuple(history)
