"""Behavioral tests for V9DesktopEnsembleBackend (v9 solo, 3-model ensemble, and Beam decoding)."""

from __future__ import annotations

import numpy as np
import torch

from guitar_ml.config import NUM_STRINGS, SILENT_CLASS
from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, GUITAR_NUM_PITCHES
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.live.ensemble_backend import V9DesktopEnsembleBackend
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.v6_multires import DualResGuitarTranscriber
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v8_hybrid import V8HybridSemitoneTranscriber
from guitar_ml.models.v9_axial import V9AxialHarmonicTranscriber


def test_v9_ensemble_backend_blends_models_and_decodes_valid_frets() -> None:
    hcfg, mcfg = HcqtConfig(), LogMelConfig()
    v7_cfg = V7ConformerConfig(d_model=64, num_heads=4, num_layers=1, dropout=0.0, chunk_size=4, lookahead_frames=10)
    v6_cfg = ConformerConfig(d_model=64, num_heads=4, num_layers=1, dropout=0.0)
    dev = torch.device("cpu")

    v9 = V9AxialHarmonicTranscriber(hcfg, mcfg, v7_cfg, BASIC_PITCH_FEATURE_DIM, axial_dim=32).eval()
    v8 = V8HybridSemitoneTranscriber(hcfg, mcfg, v7_cfg, BASIC_PITCH_FEATURE_DIM, conv_channels=(16, 24), freq_gru_layers=1, freq_gru_hidden=16, per_pitch_dim=16).eval()
    v6 = DualResGuitarTranscriber(hcfg, v6_cfg, BASIC_PITCH_FEATURE_DIM, (16, 24, 32), mcfg).eval()

    backend = V9DesktopEnsembleBackend(v9, mcfg, dev, v8_model=v8, v6c_model=v6)
    assert backend.has_full_ensemble

    hcqt = np.random.randn(40, 6, 144).astype(np.float32)
    bp = np.random.rand(40, BASIC_PITCH_FEATURE_DIM).astype(np.float32)
    mel = np.random.randn(40, 64).astype(np.float32)

    solo_logits = backend.predict_logits(hcqt, bp, mel, causal_chunked=True, use_ensemble=False)
    ens_logits = backend.predict_logits(hcqt, bp, mel, causal_chunked=True, use_ensemble=True)

    assert solo_logits.frame_logits.shape == (40, NUM_STRINGS, 21)
    assert ens_logits.pitch_logits.shape == (40, GUITAR_NUM_PITCHES)
    assert not np.allclose(solo_logits.frame_logits, ens_logits.frame_logits)

    frets = backend.decode_beam(ens_logits)
    assert frets.shape == (40, NUM_STRINGS)
    assert int(frets.min()) >= 0 and int(frets.max()) <= SILENT_CLASS
