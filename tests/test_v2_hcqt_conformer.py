"""Behavioral tests for v2 50 Hz HCQT, Onsets+Frames, pitch shifting, and ResNet-Conformer."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from guitar_ml.config import NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS
from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM
from guitar_ml.data.guitarset import NoteEvent
from guitar_ml.data.hcqt import HcqtConfig, compute_hcqt
from guitar_ml.data.hcqt_dataset import shift_pitch_up_semitones
from guitar_ml.data.targets import notes_to_onset_frames
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.hcqt_transcriber import HcqtConformerTranscriber


def test_should_compute_six_harmonic_hcqt_at_50hz() -> None:
    # Arrange: 1.0s synthetic 220 Hz sine wave (A3)
    cfg = HcqtConfig()
    t = np.arange(cfg.sample_rate, dtype=np.float32) / cfg.sample_rate
    waveform = 0.5 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)

    # Act
    hcqt = compute_hcqt(waveform, cfg)

    # Assert
    assert hcqt.shape[1:] == (6, 144)
    assert 49 <= hcqt.shape[0] <= 52
    assert np.isfinite(hcqt).all()


def test_should_rasterize_soft_onset_frames_including_repeated_same_fret_attacks() -> None:
    # Arrange: two repeated plucks on low E open string at 0.20s and 0.40s (50 Hz -> frames 10 & 20)
    notes = (
        NoteEvent(0, 0, 40, onset_sec=0.20, offset_sec=0.38),
        NoteEvent(0, 0, 40, onset_sec=0.40, offset_sec=0.60),
    )

    # Act
    onsets = notes_to_onset_frames(notes, num_frames=40, frame_rate_hz=50.0)

    # Assert
    assert onsets[10, 0] == pytest.approx(1.0)
    assert onsets[11, 0] == pytest.approx(0.5)
    assert onsets[20, 0] == pytest.approx(1.0)
    assert onsets[0, 0] == pytest.approx(0.0)


def test_should_shift_hcqt_basic_pitch_and_frets_consistently() -> None:
    # Arrange: active note at fret 2 (string 0) and near-max fret 18 (string 5)
    hcqt = torch.zeros((4, 6, 144))
    hcqt[:, :, 10] = 1.0
    bp = torch.zeros((4, BASIC_PITCH_FEATURE_DIM))
    bp[:, 5] = 0.9
    bp[:, 49 + 5] = 0.8
    targets = torch.full((4, 6), SILENT_CLASS, dtype=torch.long)
    targets[0, 0] = 2
    targets[0, 5] = 18
    onsets = torch.zeros((4, 6))
    onsets[0, 0] = 1.0
    onsets[0, 5] = 1.0

    # Act: shift +2 semitones (fret 2 -> 4, fret 18 -> 20 > MAX_FRET=19 -> masked silent)
    s_hcqt, s_bp, s_tgt, s_ons = shift_pitch_up_semitones(hcqt, bp, targets, onsets, semitones=2)

    # Assert
    assert s_hcqt[0, 0, 16] == pytest.approx(1.0)
    assert s_bp[0, 7] == pytest.approx(0.9)
    assert s_bp[0, 49 + 7] == pytest.approx(0.8)
    assert int(s_tgt[0, 0]) == 4
    assert int(s_tgt[0, 5]) == SILENT_CLASS
    assert float(s_ons[0, 5]) == pytest.approx(0.0)


def test_should_produce_dual_onset_and_frame_logits_in_hcqt_conformer() -> None:
    # Arrange
    hcqt_cfg = HcqtConfig()
    conf_cfg = ConformerConfig(d_model=64, num_heads=4, num_layers=2, conv_kernel_size=7)
    model = HcqtConformerTranscriber(hcqt_cfg, conf_cfg, aux_pitch_dim=BASIC_PITCH_FEATURE_DIM)
    dummy_hcqt = torch.randn(2, 50, hcqt_cfg.num_harmonics, hcqt_cfg.num_freq_bins)
    dummy_bp = torch.randn(2, 50, BASIC_PITCH_FEATURE_DIM)

    # Act
    out = model(dummy_hcqt, dummy_bp)

    # Assert
    assert out.frame_logits.shape == (2, 50, NUM_STRINGS, NUM_FRET_CLASSES)
    assert out.onset_logits.shape == (2, 50, NUM_STRINGS)
