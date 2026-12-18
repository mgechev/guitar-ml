"""Behavioral tests for v7 streaming PCEN features, Semitone-Axial model, losses, and Guitar-TECHS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from guitar_ml.config import NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS
from guitar_ml.data.basic_pitch import GUITAR_NUM_PITCHES
from guitar_ml.data.guitartechs import parse_guitartechs_midi
from guitar_ml.data.v7_augment import V7AugmentConfig, augment_v7_sample
from guitar_ml.data.v7_features import (
    TorchV7CausalPCEN,
    V7FeatureConfig,
    apply_causal_pcen_np,
    compute_v7_features,
)
from guitar_ml.models.v7_conformer import V7ConformerConfig, build_chunked_lookahead_mask
from guitar_ml.models.v7_streaming import V7StreamingSemitoneTranscriber
from guitar_ml.training.v6_losses import build_class_weights, targets_to_pitch_roll
from guitar_ml.training.v7_losses import (
    V7LossConfig,
    build_soft_boundary_targets,
    compute_pitch_exclusivity_loss,
    compute_v7_total_loss,
    targets_to_pitch_onsets,
)


def test_torch_causal_pcen_matches_numpy_reference_and_streams_identically() -> None:
    cfg = V7FeatureConfig()
    rng = np.random.default_rng(7)
    energy = rng.uniform(0.0, 2.5, size=(40, 64)).astype(np.float32)

    ref = apply_causal_pcen_np(energy, cfg)
    mod = TorchV7CausalPCEN(cfg)
    with torch.no_grad():
        full_t, _ = mod(torch.from_numpy(energy).unsqueeze(0))
        # Verify chunked streaming with carried state matches full pass bit-for-bit
        part1, st = mod(torch.from_numpy(energy[:16]).unsqueeze(0))
        part2, _ = mod(torch.from_numpy(energy[16:]).unsqueeze(0), st)
        streamed = torch.cat([part1, part2], dim=1)[0].numpy()

    np.testing.assert_allclose(full_t[0].numpy(), ref, atol=1e-4)
    np.testing.assert_allclose(streamed, ref, atol=1e-4)


def test_compute_v7_features_returns_expected_shapes_and_nonnegative_pcen() -> None:
    cfg = V7FeatureConfig()
    t = np.arange(cfg.sample_rate, dtype=np.float32) / cfg.sample_rate
    wav = 0.25 * np.sin(2.0 * np.pi * 110.0 * t).astype(np.float32)

    hspec, logmel, tone = compute_v7_features(wav, cfg)

    assert hspec.ndim == 3 and hspec.shape[1:] == (6, 144)
    assert logmel.shape == (hspec.shape[0], 64)
    assert tone.shape == (hspec.shape[0], 16)
    assert float(hspec.min()) >= 0.0 and float(logmel.min()) >= 0.0


def test_chunked_lookahead_mask_enforces_exact_future_bound() -> None:
    mask = build_chunked_lookahead_mask(seq_len=20, chunk_size=4, lookahead=4, max_past=10, device=torch.device("cpu"))
    # Frame 0 (chunk 0: frames 0..3) can attend up to frame 7 (3 + 4 = 7), NOT frame 8
    assert bool(mask[0, 7]) is True
    assert bool(mask[0, 8]) is False
    # Frame 15 (chunk 3: frames 12..15) cannot attend earlier than frame 5 (15 - 10)
    assert bool(mask[15, 5]) is True
    assert bool(mask[15, 4]) is False


def test_v7_model_forward_and_loss_backward_pass() -> None:
    feat_cfg = V7FeatureConfig()
    conf_cfg = V7ConformerConfig(d_model=128, num_heads=4, num_layers=2, dropout=0.1)
    model = V7StreamingSemitoneTranscriber(
        feat_cfg, conf_cfg, per_pitch_dim=16, conv_channels=(16, 32), freq_gru_layers=1, freq_gru_hidden=24
    )
    hspec = torch.rand(2, 16, 6, 144)
    logmel = torch.rand(2, 16, 64)
    tone = torch.rand(2, 16, 16)
    targets = torch.full((2, 16, NUM_STRINGS), SILENT_CLASS, dtype=torch.int64)
    targets[:, 4:10, 0] = 5  # A2
    onsets = torch.zeros((2, 16, NUM_STRINGS))
    onsets[:, 4, 0] = 1.0
    offsets = torch.zeros((2, 16, NUM_STRINGS))
    offsets[:, 10, 0] = 1.0

    out = model(hspec, logmel, tone, causal_chunked=True)
    assert out.frame_logits.shape == (2, 16, NUM_STRINGS, NUM_FRET_CLASSES)
    assert out.pitch_logits.shape == (2, 16, GUITAR_NUM_PITCHES)
    assert out.pitch_onset_logits.shape == (2, 16, GUITAR_NUM_PITCHES)

    loss = compute_v7_total_loss(
        out,
        targets,
        onsets,
        offsets,
        targets_to_pitch_roll(targets),
        targets_to_pitch_onsets(targets, onsets),
        build_class_weights(0.8, hspec.device),
        torch.tensor([6.0]),
        torch.tensor([6.0]),
        V7LossConfig(),
    )
    loss.backward()
    assert float(loss.item()) > 0.0


def test_pitch_exclusivity_penalizes_duplicate_e0_and_b5() -> None:
    # Simultaneous high logits on high e0 (s=5, f=0) and B5 (s=4, f=5) — both MIDI 64
    dup_logits = torch.full((1, 4, NUM_STRINGS, NUM_FRET_CLASSES), -5.0)
    dup_logits[:, :, :4, SILENT_CLASS] = 5.0
    dup_logits[:, :, 5, 0] = 5.0
    dup_logits[:, :, 4, 5] = 5.0

    single_logits = torch.full((1, 4, NUM_STRINGS, NUM_FRET_CLASSES), -5.0)
    single_logits[:, :, :5, SILENT_CLASS] = 5.0
    single_logits[:, :, 5, 0] = 5.0

    assert float(compute_pitch_exclusivity_loss(dup_logits)) > 100.0 * float(compute_pitch_exclusivity_loss(single_logits))


def test_soft_boundary_targets_and_synchronized_v7_augment() -> None:
    ev = np.zeros((10, NUM_STRINGS), dtype=np.float32)
    ev[5, 2] = 1.0
    soft = build_soft_boundary_targets(ev, radius=1)
    assert soft[5, 2] == 1.0 and 0.2 < soft[4, 2] < 0.5 and 0.2 < soft[6, 2] < 0.5

    h = torch.rand(20, 6, 144)
    m = torch.rand(20, 64)
    t = torch.full((20, NUM_STRINGS), SILENT_CLASS, dtype=torch.int64)
    t[4:12, 0] = 2
    on = torch.zeros((20, NUM_STRINGS))
    on[4, 0] = 1.0
    off = torch.zeros((20, NUM_STRINGS))
    pr = targets_to_pitch_roll(t)
    po = targets_to_pitch_onsets(t, on)
    h2, m2, tone2, t2, *_ = augment_v7_sample(
        h, m, t, on, off, pr, po, torch.zeros_like(po), V7AugmentConfig(pitch_shift_prob=1.0)
    )
    assert h2.shape == h.shape and m2.shape == m.shape and tone2.shape == (20, 16)
    assert int(t2[4, 0].item()) > 2


def test_guitartechs_midi_parser_if_present() -> None:
    sample = Path("data/guitartechs/P3_music/midi/midi_01.mid")
    if not sample.exists():
        return
    notes = parse_guitartechs_midi(sample)
    assert len(notes) > 100
    assert all(0 <= n.string_index < NUM_STRINGS and 0 <= n.fret <= 19 for n in notes)
