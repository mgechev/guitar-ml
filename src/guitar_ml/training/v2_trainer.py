"""v2 training and evaluation engine for 50 Hz HCQT ResNet-Conformer + Onsets & Frames."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from guitar_ml.config import TrainConfig
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack
from guitar_ml.evaluation.metrics import EvaluationMetrics, compute_frame_metrics
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.hcqt_transcriber import HcqtConformerTranscriber
from guitar_ml.training.trainer import (
    build_frame_loss,
    compute_batch_frame_loss,
    compute_multipitch_bce_loss,
    select_device,
)


@dataclass(frozen=True)
class V2EpochReport:
    """Epoch loss and validation metrics for v2 Onsets-and-Frames training."""

    epoch: int
    train_loss: float
    val_loss: float
    metrics: EvaluationMetrics


def _train_v2_epoch(
    model: HcqtConformerTranscriber,
    loader: DataLoader[tuple[Tensor, Tensor, Tensor, Tensor]],
    optimizer: torch.optim.Optimizer,
    frame_criterion: nn.CrossEntropyLoss,
    onset_criterion: nn.BCEWithLogitsLoss,
    multipitch_weight: float,
    onset_weight: float,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0

    for hcqt, bp, targets, onsets in loader:
        hcqt = hcqt.to(device)
        bp = bp.to(device)
        targets = targets.to(device)
        onsets = onsets.to(device)

        optimizer.zero_grad(set_to_none=True)
        out = model(hcqt, bp)
        frame_loss = compute_batch_frame_loss(out.frame_logits, targets, frame_criterion)
        mp_loss = compute_multipitch_bce_loss(out.frame_logits, targets)
        onset_loss = onset_criterion(out.onset_logits, onsets)
        loss = frame_loss + multipitch_weight * mp_loss + onset_weight * onset_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches)


@torch.no_grad()
def _evaluate_v2_loader(
    model: HcqtConformerTranscriber,
    loader: DataLoader[tuple[Tensor, Tensor, Tensor, Tensor]],
    frame_criterion: nn.CrossEntropyLoss,
    device: torch.device,
) -> tuple[float, EvaluationMetrics]:
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for hcqt, bp, targets, _ in loader:
        hcqt = hcqt.to(device)
        bp = bp.to(device)
        targets = targets.to(device)
        out = model(hcqt, bp)
        loss = compute_batch_frame_loss(out.frame_logits, targets, frame_criterion)

        all_preds.append(torch.argmax(out.frame_logits, dim=-1).cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        total_loss += float(loss.item())
        num_batches += 1

    metrics = compute_frame_metrics(
        np.concatenate(all_preds, axis=0), np.concatenate(all_targets, axis=0)
    )
    return total_loss / max(1, num_batches), metrics


@torch.no_grad()
def evaluate_hcqt_tracks(
    model: HcqtConformerTranscriber,
    tracks: tuple[CachedHcqtTrack, ...],
    window_frames: int,
    device: torch.device,
) -> EvaluationMetrics:
    """Evaluate a v2 HCQT-Conformer model across full variable-length tracks."""
    model.eval()
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for track in tracks:
        chunks: list[np.ndarray] = []
        for start in range(0, len(track.hcqt), window_frames):
            h_chunk = torch.from_numpy(
                track.hcqt[start : start + window_frames].astype(np.float32)
            ).unsqueeze(0).to(device)
            bp_chunk = torch.from_numpy(
                track.basic_pitch[start : start + window_frames].astype(np.float32)
            ).unsqueeze(0).to(device)
            logits = model(h_chunk, bp_chunk).frame_logits[0]
            chunks.append(torch.argmax(logits, dim=-1).cpu().numpy())
        all_preds.append(np.concatenate(chunks, axis=0))
        all_targets.append(track.targets)

    return compute_frame_metrics(
        np.concatenate(all_preds, axis=0), np.concatenate(all_targets, axis=0)
    )


def fit_v2_conformer(
    model: HcqtConformerTranscriber,
    train_loader: DataLoader[tuple[Tensor, Tensor, Tensor, Tensor]],
    val_loader: DataLoader[tuple[Tensor, Tensor, Tensor, Tensor]],
    hcqt_config: HcqtConfig,
    conformer_config: ConformerConfig,
    train_config: TrainConfig,
    checkpoint_path: Path,
    multipitch_weight: float = 1.0,
    onset_weight: float = 0.5,
) -> tuple[V2EpochReport, ...]:
    """Train the v2 HCQT ResNet-Conformer + Onsets-and-Frames model."""
    device = select_device()
    model.to(device)
    frame_criterion = build_frame_loss(train_config.silent_class_weight, device)
    onset_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([8.0], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_config.epochs)
    )

    best_tab_f1 = -1.0
    history: list[V2EpochReport] = []

    for epoch in range(1, train_config.epochs + 1):
        train_loss = _train_v2_epoch(
            model, train_loader, optimizer, frame_criterion, onset_criterion,
            multipitch_weight, onset_weight, device,
        )
        val_loss, metrics = _evaluate_v2_loader(model, val_loader, frame_criterion, device)
        scheduler.step()

        report = V2EpochReport(epoch, train_loss, val_loss, metrics)
        history.append(report)
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"Multipitch F1={metrics.multipitch_f1:.3f} | "
            f"Tab F1={metrics.tab_f1:.3f} | TDR={metrics.tdr:.3f}",
            flush=True,
        )

        if metrics.tab_f1 > best_tab_f1:
            best_tab_f1 = metrics.tab_f1
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "hcqt_config": asdict(hcqt_config),
                    "conformer_config": asdict(conformer_config),
                    "val_metrics": asdict(metrics),
                    "epoch": epoch,
                },
                checkpoint_path,
            )

    return tuple(history)
