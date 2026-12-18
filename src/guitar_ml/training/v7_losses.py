"""v7 loss functions: Kong soft onset/offset targets, pitch exclusivity, and noisy-OR multipitch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from guitar_ml.config import MAX_FRET, NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data.basic_pitch import GUITAR_MAX_MIDI, GUITAR_MIN_MIDI, GUITAR_NUM_PITCHES
from guitar_ml.models.v7_streaming import V7Output
from guitar_ml.training.v6_losses import compute_multipitch_bce_from_roll


@dataclass(frozen=True)
class V7LossConfig:
    """Balanced multi-task weights for v7 training (zero label smoothing on frame CE)."""

    silent_class_weight: float = 0.80
    multipitch_weight: float = 1.0
    pitch_head_weight: float = 0.85
    pitch_onset_weight: float = 0.65
    onset_weight: float = 0.55
    offset_weight: float = 0.50
    exclusivity_weight: float = 0.25
    onset_pos_weight: float = 6.0
    offset_pos_weight: float = 6.0
    teacher_onset_weight: float = 0.20


def build_soft_boundary_targets(binary_events: np.ndarray, radius: int = 1) -> np.ndarray:
    """Convert sharp binary [T, C] onset/offset events into Kong-style triangular soft peaks."""
    out = binary_events.astype(np.float32, copy=True)
    if len(out) < 2 or radius < 1:
        return out
    for dt in range(1, radius + 1):
        decay = max(0.0, 1.0 - dt / (radius + 0.5))
        if dt < len(out):
            out[dt:] = np.maximum(out[dt:], binary_events[:-dt] * decay)
            out[:-dt] = np.maximum(out[:-dt], binary_events[dt:] * decay)
    return out


def targets_to_pitch_onsets(targets: Tensor, string_onsets: Tensor) -> Tensor:
    """Derive [T, 49] or [B, T, 49] soft pitch onset targets from fret targets + string onsets."""
    single = targets.ndim == 2
    t_b = targets.unsqueeze(0) if single else targets
    o_b = string_onsets.unsqueeze(0) if single else string_onsets
    b, num_frames = t_b.shape[:2]
    out = torch.zeros((b, num_frames, GUITAR_NUM_PITCHES), dtype=torch.float32, device=targets.device)
    for s_idx in range(NUM_STRINGS):
        base = STANDARD_TUNING_MIDI[s_idx] - GUITAR_MIN_MIDI
        frets = t_b[:, :, s_idx]
        vals = o_b[:, :, s_idx]
        active = (frets != SILENT_CLASS) & (vals > 0.05)
        if not torch.any(active):
            continue
        p_idx = (frets[active] + base).clamp(0, GUITAR_NUM_PITCHES - 1)
        bi, ti = torch.where(active)
        out[bi, ti, p_idx] = torch.maximum(out[bi, ti, p_idx], vals[active])
    return out.squeeze(0) if single else out


def _build_duplicate_pitch_pairs() -> tuple[list[tuple[int, int, int, int]], ...]:
    """Return list of `(s1, f1, s2, f2)` pairs producing the same MIDI pitch on different strings."""
    by_midi: dict[int, list[tuple[int, int]]] = {}
    for s_idx, open_midi in enumerate(STANDARD_TUNING_MIDI):
        for fret in range(MAX_FRET + 1):
            midi = open_midi + fret
            if GUITAR_MIN_MIDI <= midi <= GUITAR_MAX_MIDI:
                by_midi.setdefault(midi, []).append((s_idx, fret))
    pairs: list[tuple[int, int, int, int]] = []
    for positions in by_midi.values():
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                pairs.append((positions[i][0], positions[i][1], positions[j][0], positions[j][1]))
    return tuple(pairs)


_DUP_PAIRS = _build_duplicate_pitch_pairs()
_S1 = [p[0] for p in _DUP_PAIRS]
_F1 = [p[1] for p in _DUP_PAIRS]
_S2 = [p[2] for p in _DUP_PAIRS]
_F2 = [p[3] for p in _DUP_PAIRS]


def compute_pitch_exclusivity_loss(frame_logits: Tensor) -> Tensor:
    """Penalize simultaneous high probability on two strings for the exact same MIDI pitch."""
    probs = torch.softmax(frame_logits, dim=-1)  # [B, T, 6, 21]
    p1 = probs[:, :, _S1, _F1]  # [B, T, num_pairs]
    p2 = probs[:, :, _S2, _F2]
    return (p1 * p2).sum(dim=-1).mean()


def compute_v7_total_loss(
    out: V7Output,
    targets: Tensor,
    string_onsets: Tensor,
    string_offsets: Tensor,
    pitch_roll: Tensor,
    pitch_onsets: Tensor,
    class_weights: Tensor,
    onset_pos_w: Tensor,
    offset_pos_w: Tensor,
    loss_cfg: V7LossConfig,
    teacher_onsets: Tensor | None = None,
    has_teacher: Tensor | None = None,
    string_mask: Tensor | None = None,
) -> Tensor:
    """Compute full v7/v9 multi-task loss with optional per-string mask (for Drop-D tracks)."""
    if string_mask is None:
        frame_ce = F.cross_entropy(
            out.frame_logits.reshape(-1, NUM_FRET_CLASSES),
            targets.reshape(-1),
            weight=class_weights,
            label_smoothing=0.0,
        )
        on_bce = F.binary_cross_entropy_with_logits(out.onset_logits, string_onsets, pos_weight=onset_pos_w)
        off_bce = F.binary_cross_entropy_with_logits(out.offset_logits, string_offsets, pos_weight=offset_pos_w)
    else:
        mask_bt6 = string_mask.unsqueeze(1).expand(-1, targets.size(1), -1)  # [B, T, 6]
        denom = mask_bt6.sum().clamp(min=1.0)
        per_ce = F.cross_entropy(
            out.frame_logits.reshape(-1, NUM_FRET_CLASSES),
            targets.reshape(-1),
            weight=class_weights,
            reduction="none",
        ).view_as(targets)
        frame_ce = (per_ce * mask_bt6).sum() / denom
        per_on = F.binary_cross_entropy_with_logits(
            out.onset_logits, string_onsets, pos_weight=onset_pos_w, reduction="none"
        )
        on_bce = (per_on * mask_bt6).sum() / denom
        per_off = F.binary_cross_entropy_with_logits(
            out.offset_logits, string_offsets, pos_weight=offset_pos_w, reduction="none"
        )
        off_bce = (per_off * mask_bt6).sum() / denom

    mp_bce = compute_multipitch_bce_from_roll(out.frame_logits, pitch_roll)
    p_bce = F.binary_cross_entropy_with_logits(out.pitch_logits, pitch_roll)
    po_bce = F.binary_cross_entropy_with_logits(out.pitch_onset_logits, pitch_onsets, pos_weight=onset_pos_w)
    excl = compute_pitch_exclusivity_loss(out.frame_logits)

    loss = (
        frame_ce
        + loss_cfg.multipitch_weight * mp_bce
        + loss_cfg.pitch_head_weight * p_bce
        + loss_cfg.pitch_onset_weight * po_bce
        + loss_cfg.onset_weight * on_bce
        + loss_cfg.offset_weight * off_bce
        + loss_cfg.exclusivity_weight * excl
    )
    if teacher_onsets is not None and has_teacher is not None and loss_cfg.teacher_onset_weight > 0.0:
        if torch.any(has_teacher > 0.5):
            per_s = F.binary_cross_entropy_with_logits(
                out.pitch_onset_logits, teacher_onsets, reduction="none"
            ).mean(dim=(1, 2))
            t_loss = (per_s * has_teacher).sum() / has_teacher.sum().clamp(min=1.0)
            loss = loss + loss_cfg.teacher_onset_weight * t_loss
    return loss
