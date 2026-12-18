"""Semi-supervised multi-task losses and pitch-roll shifts for v6 guitar transcription."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from guitar_ml.config import MAX_FRET, NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data.basic_pitch import GUITAR_MIN_MIDI, GUITAR_NUM_PITCHES


def targets_to_pitch_roll(targets: Tensor) -> Tensor:
    """Convert [T, 6] or [B, T, 6] fret targets into float32 [..., 49] active pitch rolls."""
    single = targets.ndim == 2
    batch_targets = targets.unsqueeze(0) if single else targets
    batch_size, num_frames = batch_targets.shape[:2]
    roll = torch.zeros(
        (batch_size, num_frames, GUITAR_NUM_PITCHES),
        dtype=torch.float32,
        device=batch_targets.device,
    )
    for string_idx in range(NUM_STRINGS):
        base_offset = STANDARD_TUNING_MIDI[string_idx] - GUITAR_MIN_MIDI
        frets = batch_targets[:, :, string_idx]
        active = frets != SILENT_CLASS
        if not torch.any(active):
            continue
        pitch_idx = (frets[active] + base_offset).clamp(0, GUITAR_NUM_PITCHES - 1)
        b_idx, t_idx = torch.where(active)
        roll[b_idx, t_idx, pitch_idx] = 1.0
    return roll.squeeze(0) if single else roll


def shift_pitch_roll_semitones(pitch_roll: Tensor, semitones: int) -> Tensor:
    """Shift a [T, 49] pitch probability/binary roll upward by `semitones` semitones."""
    if semitones <= 0:
        return pitch_roll
    shifted = torch.zeros_like(pitch_roll)
    if semitones < pitch_roll.size(-1):
        shifted[:, semitones:] = pitch_roll[:, :-semitones]
    return shifted


def compute_frame_multipitch_probs(frame_logits: Tensor) -> Tensor:
    """Compute differentiable noisy-OR [B, T, 49] pitch probs from [B, T, 6, 21] logits."""
    probs = torch.softmax(frame_logits, dim=-1)[..., : MAX_FRET + 1]
    batch_size, num_frames = frame_logits.shape[:2]
    log_not_active = torch.zeros(
        (batch_size, num_frames, GUITAR_NUM_PITCHES),
        dtype=torch.float32,
        device=frame_logits.device,
    )
    for string_idx in range(NUM_STRINGS):
        base_offset = STANDARD_TUNING_MIDI[string_idx] - GUITAR_MIN_MIDI
        string_probs = probs[:, :, string_idx, :]
        log_not_active[:, :, base_offset : base_offset + MAX_FRET + 1] += torch.log1p(
            -string_probs.clamp(max=1.0 - 1e-6)
        )
    return (1.0 - torch.exp(log_not_active)).clamp(1e-6, 1.0 - 1e-6)


def compute_multipitch_bce_from_roll(frame_logits: Tensor, pitch_targets: Tensor) -> Tensor:
    """Differentiable multipitch BCE directly against [B, T, 49] pitch targets (tabbed or pitch-only)."""
    pred_pitch = compute_frame_multipitch_probs(frame_logits)
    return F.binary_cross_entropy(pred_pitch, pitch_targets)


def compute_masked_frame_ce(
    frame_logits: Tensor,
    targets: Tensor,
    has_tabs: Tensor,
    class_weights: Tensor,
    label_smoothing: float = 0.0,
) -> Tensor:
    """Compute class-weighted frame cross-entropy averaged only over samples with `has_tabs == 1`."""
    if not torch.any(has_tabs > 0.5):
        return frame_logits.new_tensor(0.0)
    batch_size, num_frames = targets.shape[:2]
    flat_loss = F.cross_entropy(
        frame_logits.reshape(-1, NUM_FRET_CLASSES),
        targets.reshape(-1),
        weight=class_weights,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    per_sample = flat_loss.view(batch_size, num_frames, NUM_STRINGS).mean(dim=(1, 2))
    return (per_sample * has_tabs).sum() / has_tabs.sum().clamp(min=1.0)


def compute_masked_bce_logits(
    logits: Tensor,
    targets: Tensor,
    sample_mask: Tensor,
    pos_weight: Tensor | None = None,
) -> Tensor:
    """Compute BCE-with-logits averaged only over samples with `sample_mask == 1`."""
    if not torch.any(sample_mask > 0.5):
        return logits.new_tensor(0.0)
    per_elem = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    reduce_dims = tuple(range(1, per_elem.ndim))
    per_sample = per_elem.mean(dim=reduce_dims)
    return (per_sample * sample_mask).sum() / sample_mask.sum().clamp(min=1.0)


def build_class_weights(silent_class_weight: float, device: torch.device) -> Tensor:
    """Return [21] class weight tensor for fret CE loss."""
    weights = torch.ones(NUM_FRET_CLASSES, dtype=torch.float32, device=device)
    weights[SILENT_CLASS] = silent_class_weight
    return weights
