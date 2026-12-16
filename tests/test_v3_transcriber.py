"""Behavioral tests for v3 offsets, +5 pitch shift, factorized routing, and v2 warm-start."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from guitar_ml.config import NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS
from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, GUITAR_NUM_PITCHES
from guitar_ml.data.guitarset import NoteEvent
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.hcqt_dataset import CachedHcqtTrack
from guitar_ml.data.targets import (
    notes_to_offset_frames,
    notes_to_tab_frames,
    targets_to_offset_frames,
)
from guitar_ml.data.v3_dataset import V3HcqtWindowDataset, shift_pitch_up_semitones_v3
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.hcqt_transcriber import HcqtConformerTranscriber
from guitar_ml.models.v3_transcriber import FactorizedOnsetsOffsetsTranscriber
from guitar_ml.training.v3_trainer import (
    compute_pitch_head_bce_loss,
    decode_v3_offset_ergonomic,
)


def test_should_extract_soft_offset_frames_consistently_from_notes_and_targets() -> None:
    # Arrange: note on string 0 fret 3 [0.20s..0.40s] -> frames 10..19, release at frame 20
    # plus contiguous fret switch on string 2: fret 5 [0.10s..0.30s], fret 7 [0.30s..0.50s]
    notes = (
        NoteEvent(0, 3, 43, onset_sec=0.20, offset_sec=0.40),
        NoteEvent(2, 5, 55, onset_sec=0.10, offset_sec=0.30),
        NoteEvent(2, 7, 57, onset_sec=0.30, offset_sec=0.50),
    )
    targets = notes_to_tab_frames(notes, num_frames=40, frame_rate_hz=50.0)

    # Act
    from_notes = notes_to_offset_frames(notes, num_frames=40, frame_rate_hz=50.0)
    from_targets = targets_to_offset_frames(targets)

    # Assert: identical soft 1-frame neighbor offsets at frames 20/21, 15/16, 25/26
    assert np.allclose(from_notes, from_targets)
    assert from_targets[19, 0] == pytest.approx(0.0)
    assert from_targets[20, 0] == pytest.approx(1.0)
    assert from_targets[21, 0] == pytest.approx(0.5)
    assert from_targets[15, 2] == pytest.approx(1.0)
    assert from_targets[16, 2] == pytest.approx(0.5)
    assert from_targets[25, 2] == pytest.approx(1.0)
    assert from_targets[26, 2] == pytest.approx(0.5)


def test_should_shift_pitch_up_by_five_semitones_and_mask_overflow_offsets() -> None:
    # Arrange: string 0 fret 5 (valid after +5 -> 10) and string 5 fret 16 (overflows -> silent)
    hcqt = torch.zeros((6, 6, 144))
    hcqt[:, :, 12] = 1.0
    bp = torch.zeros((6, BASIC_PITCH_FEATURE_DIM))
    bp[:, 4] = 0.8
    bp[:, GUITAR_NUM_PITCHES + 4] = 0.7

    targets = torch.full((6, NUM_STRINGS), SILENT_CLASS, dtype=torch.long)
    targets[1, 0] = 5
    targets[1, 5] = 16
    onsets = torch.zeros((6, NUM_STRINGS))
    onsets[1, 0] = 1.0
    onsets[1, 5] = 1.0
    offsets = torch.from_numpy(targets_to_offset_frames(targets.numpy()))

    # Act
    s_hcqt, s_bp, s_tgt, s_ons, s_off = shift_pitch_up_semitones_v3(
        hcqt, bp, targets, onsets, offsets, semitones=5, bins_per_semitone=3
    )

    # Assert
    assert s_hcqt[0, 0, 12 + 15] == pytest.approx(1.0)
    assert s_bp[0, 9] == pytest.approx(0.8)
    assert s_bp[0, GUITAR_NUM_PITCHES + 9] == pytest.approx(0.7)
    assert int(s_tgt[1, 0]) == 10
    assert float(s_off[2, 0]) == pytest.approx(1.0)
    assert float(s_off[3, 0]) == pytest.approx(0.5)
    assert int(s_tgt[1, 5]) == SILENT_CLASS
    assert float(s_ons[1, 5]) == pytest.approx(0.0)
    assert float(s_off[2, 5]) == pytest.approx(0.0)
    assert float(s_off[3, 5]) == pytest.approx(0.0)


def test_should_yield_five_tensors_from_v3_dataset_without_mutating_cache() -> None:
    # Arrange
    hcqt = np.ones((80, 6, 144), dtype=np.float16) * 0.25
    bp = np.ones((80, BASIC_PITCH_FEATURE_DIM), dtype=np.float16) * 0.5
    targets = np.full((80, NUM_STRINGS), SILENT_CLASS, dtype=np.int64)
    targets[10:25, 1] = 7
    onsets = np.zeros((80, NUM_STRINGS), dtype=np.float32)
    onsets[10, 1] = 1.0
    track = CachedHcqtTrack("synth", hcqt.copy(), bp.copy(), targets.copy(), onsets.copy())
    dataset = V3HcqtWindowDataset((track,), window_frames=60, hop_frames=60, augment=True)

    # Act
    h_t, bp_t, tgt_t, ons_t, off_t = dataset[0]

    # Assert
    assert h_t.shape == (60, 6, 144)
    assert bp_t.shape == (60, BASIC_PITCH_FEATURE_DIM)
    assert tgt_t.shape == (60, NUM_STRINGS)
    assert ons_t.shape == (60, NUM_STRINGS)
    assert off_t.shape == (60, NUM_STRINGS)
    assert torch.isfinite(h_t).all() and torch.isfinite(bp_t).all()
    assert np.array_equal(track.hcqt, hcqt)
    assert np.array_equal(track.targets, targets)


def test_should_route_pitch_logits_into_frame_logits_with_clean_gradients() -> None:
    # Arrange
    hcqt_cfg = HcqtConfig()
    conf_cfg = ConformerConfig(d_model=64, num_heads=4, num_layers=2, conv_kernel_size=7)
    model = FactorizedOnsetsOffsetsTranscriber(
        hcqt_cfg, conf_cfg, aux_pitch_dim=BASIC_PITCH_FEATURE_DIM
    )
    hcqt = torch.randn(2, 40, hcqt_cfg.num_harmonics, hcqt_cfg.num_freq_bins)
    bp = torch.randn(2, 40, BASIC_PITCH_FEATURE_DIM)
    targets = torch.full((2, 40, NUM_STRINGS), SILENT_CLASS, dtype=torch.long)
    targets[:, 5:15, 0] = 5

    # Act
    out = model(hcqt, bp)
    loss = out.frame_logits.mean() + compute_pitch_head_bce_loss(out.pitch_logits, targets)
    loss.backward()

    # Assert
    assert out.frame_logits.shape == (2, 40, NUM_STRINGS, NUM_FRET_CLASSES)
    assert out.onset_logits.shape == (2, 40, NUM_STRINGS)
    assert out.offset_logits.shape == (2, 40, NUM_STRINGS)
    assert out.pitch_logits.shape == (2, 40, GUITAR_NUM_PITCHES)
    assert model._head._pitch_alpha.grad is not None
    assert model._head._silent_beta.grad is not None
    assert torch.isfinite(model._head._pitch_alpha.grad).all()
    assert len(model.backbone_parameters()) + len(model.head_parameters()) == len(
        list(model.parameters())
    )


def test_should_warm_start_v3_backbone_from_v2_state_dict() -> None:
    # Arrange
    hcqt_cfg = HcqtConfig()
    conf_cfg = ConformerConfig(d_model=64, num_heads=4, num_layers=2, conv_kernel_size=7)
    v2_model = HcqtConformerTranscriber(hcqt_cfg, conf_cfg, aux_pitch_dim=BASIC_PITCH_FEATURE_DIM)
    v3_model = FactorizedOnsetsOffsetsTranscriber(
        hcqt_cfg, conf_cfg, aux_pitch_dim=BASIC_PITCH_FEATURE_DIM
    )

    # Act
    loaded_keys = v3_model.load_v2_backbone_weights(v2_model.state_dict())

    # Assert
    assert len(loaded_keys) > 0
    v2_sd = v2_model.state_dict()
    v3_sd = v3_model.state_dict()
    for key in loaded_keys:
        assert torch.equal(v3_sd[key], v2_sd[key])
    assert any(k.startswith("_hcqt_net.") for k in loaded_keys)
    assert any(k.startswith("_encoder.") for k in loaded_keys)
    assert any(k.startswith("_head._onset_head.") for k in loaded_keys)


def test_should_cut_sustain_tail_when_offset_fires_without_blocking_reattack() -> None:
    # Arrange: string 0 sustains fret 5 with weak margin over silent; offset fires at frames 5..6,
    # while a new attack fires at frame 8 with both onset and offset high.
    num_frames = 12
    frame_logits = np.full((num_frames, NUM_STRINGS, NUM_FRET_CLASSES), -4.0, dtype=np.float32)
    frame_logits[:, :, SILENT_CLASS] = 2.0
    frame_logits[1:11, 0, 5] = 2.6
    frame_logits[1:11, 0, SILENT_CLASS] = 2.0

    onset_logits = np.full((num_frames, NUM_STRINGS), -4.0, dtype=np.float32)
    onset_logits[1, 0] = 3.0
    onset_logits[8, 0] = 3.0

    offset_logits = np.full((num_frames, NUM_STRINGS), -4.0, dtype=np.float32)
    offset_logits[5, 0] = 3.0
    offset_logits[6, 0] = 1.5
    offset_logits[8, 0] = 2.0

    # Act
    frets = decode_v3_offset_ergonomic(frame_logits, onset_logits, offset_logits)

    # Assert
    assert frets[2, 0] == 5
    assert frets[5, 0] == SILENT_CLASS
    assert frets[6, 0] == SILENT_CLASS
    assert frets[8, 0] == 5
