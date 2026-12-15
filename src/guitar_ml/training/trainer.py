"""Training and validation engine for frame-level guitar tab transcription."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from guitar_ml.config import (
    AudioConfig,
    MAX_FRET,
    ModelConfig,
    NUM_FRET_CLASSES,
    NUM_STRINGS,
    SILENT_CLASS,
    STANDARD_TUNING_MIDI,
    TrainConfig,
)
from guitar_ml.data.basic_pitch import GUITAR_MIN_MIDI, GUITAR_NUM_PITCHES
from guitar_ml.evaluation.metrics import EvaluationMetrics, compute_frame_metrics
from guitar_ml.models.transcriber import GuitarTabTranscriber


@dataclass(frozen=True)
class EpochReport:
    """Loss and validation metrics recorded at the end of an epoch."""

    epoch: int
    train_loss: float
    val_loss: float
    metrics: EvaluationMetrics


def select_device() -> torch.device:
    """Select the fastest available accelerator (Apple MPS, CUDA, or CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_frame_loss(silent_class_weight: float, device: torch.device) -> nn.CrossEntropyLoss:
    """Build class-weighted cross-entropy loss balancing silent vs active string frames."""
    weights = torch.ones(NUM_FRET_CLASSES, dtype=torch.float32, device=device)
    weights[SILENT_CLASS] = silent_class_weight
    return nn.CrossEntropyLoss(weight=weights)


def compute_batch_frame_loss(
    frame_logits: Tensor,
    targets: Tensor,
    criterion: nn.CrossEntropyLoss,
) -> Tensor:
    """Compute cross-entropy over [B, T, 6, 21] logits and [B, T, 6] targets."""
    return criterion(frame_logits.reshape(-1, NUM_FRET_CLASSES), targets.reshape(-1))


def compute_multipitch_bce_loss(frame_logits: Tensor, targets: Tensor) -> Tensor:
    """Differentiable multipitch BCE loss computed directly from 6-string fret logits."""
    probs = torch.softmax(frame_logits, dim=-1)[..., : MAX_FRET + 1]  # [B, T, 6, 20]
    batch_size, num_frames = targets.shape[:2]
    device = frame_logits.device

    log_not_active = torch.zeros(
        (batch_size, num_frames, GUITAR_NUM_PITCHES), dtype=torch.float32, device=device
    )
    target_pitch = torch.zeros_like(log_not_active)

    for string_idx in range(NUM_STRINGS):
        base_offset = STANDARD_TUNING_MIDI[string_idx] - GUITAR_MIN_MIDI
        string_probs = probs[:, :, string_idx, :]  # [B, T, 20]
        log_not_active[:, :, base_offset : base_offset + MAX_FRET + 1] += torch.log1p(
            -string_probs.clamp(max=1.0 - 1e-6)
        )
        frets = targets[:, :, string_idx]
        active = frets != SILENT_CLASS
        if torch.any(active):
            pitch_idx = (frets[active] + base_offset).clamp(0, GUITAR_NUM_PITCHES - 1)
            b_idx, t_idx = torch.where(active)
            target_pitch[b_idx, t_idx, pitch_idx] = 1.0

    pred_pitch = (1.0 - torch.exp(log_not_active)).clamp(1e-6, 1.0 - 1e-6)
    return nn.functional.binary_cross_entropy(pred_pitch, target_pitch)


def train_one_epoch(
    model: GuitarTabTranscriber,
    loader: DataLoader[tuple[Tensor, Tensor]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    multipitch_loss_weight: float = 0.0,
) -> float:
    """Run one training epoch and return mean batch loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        output = model(features)
        loss = compute_batch_frame_loss(output.frame_logits, targets, criterion)
        if multipitch_loss_weight > 0.0:
            loss = loss + multipitch_loss_weight * compute_multipitch_bce_loss(
                output.frame_logits, targets
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches)


@torch.no_grad()
def evaluate_loader(
    model: GuitarTabTranscriber,
    loader: DataLoader[tuple[Tensor, Tensor]],
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
) -> tuple[float, EvaluationMetrics]:
    """Evaluate model loss and AGT metrics across a validation DataLoader."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        output = model(features)
        loss = compute_batch_frame_loss(output.frame_logits, targets, criterion)

        preds = torch.argmax(output.frame_logits, dim=-1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(targets.cpu().numpy())
        total_loss += float(loss.item())
        num_batches += 1

    merged_preds = np.concatenate(all_preds, axis=0)
    merged_targets = np.concatenate(all_targets, axis=0)
    metrics = compute_frame_metrics(merged_preds, merged_targets)
    return total_loss / max(1, num_batches), metrics


def save_checkpoint(
    checkpoint_path: Path,
    model: GuitarTabTranscriber,
    audio_config: AudioConfig,
    model_config: ModelConfig,
    report: EpochReport,
) -> None:
    """Persist model weights, architecture configs, and validation summary."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "audio_config": asdict(audio_config),
            "model_config": asdict(model_config),
            "val_metrics": asdict(report.metrics),
            "epoch": report.epoch,
        },
        checkpoint_path,
    )


def fit_transcriber(
    model: GuitarTabTranscriber,
    train_loader: DataLoader[tuple[Tensor, Tensor]],
    val_loader: DataLoader[tuple[Tensor, Tensor]],
    audio_config: AudioConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    checkpoint_path: Path,
    multipitch_loss_weight: float = 0.0,
) -> tuple[EpochReport, ...]:
    """Train the transcriber and save the checkpoint with highest validation Tab F1."""
    device = select_device()
    model.to(device)
    criterion = build_frame_loss(train_config.silent_class_weight, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_config.epochs)
    )

    best_tab_f1 = -1.0
    history: list[EpochReport] = []

    for epoch in range(1, train_config.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, multipitch_loss_weight
        )
        val_loss, metrics = evaluate_loader(model, val_loader, criterion, device)
        scheduler.step()

        report = EpochReport(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            metrics=metrics,
        )
        history.append(report)
        _print_epoch_report(report)

        if metrics.tab_f1 > best_tab_f1:
            best_tab_f1 = metrics.tab_f1
            save_checkpoint(checkpoint_path, model, audio_config, model_config, report)

    return tuple(history)


def _print_epoch_report(report: EpochReport) -> None:
    m = report.metrics
    print(
        f"Epoch {report.epoch:02d} | "
        f"train_loss={report.train_loss:.4f} val_loss={report.val_loss:.4f} | "
        f"Multipitch F1={m.multipitch_f1:.3f} | "
        f"Tab F1={m.tab_f1:.3f} | TDR={m.tdr:.3f}",
        flush=True,
    )
