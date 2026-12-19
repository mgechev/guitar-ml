"""Behavioral unit tests for high-gain rock amp + cabinet-IR DSP and high-fret target shifting."""

from __future__ import annotations

import numpy as np
import pytest

from guitar_ml.config import SILENT_CLASS
from guitar_ml.data.rock_augment import (
    RockAmpConfig,
    apply_rock_amp_and_cab,
    max_active_fret,
    shift_audio_and_targets_up,
)


def test_apply_rock_amp_preserves_length_and_stays_bounded() -> None:
    sr = 25600
    t = np.arange(sr, dtype=np.float32) / sr
    di = 0.1 * np.sin(2.0 * np.pi * 110.0 * t).astype(np.float32)
    ir = np.zeros(128, dtype=np.float32)
    ir[0] = 0.8
    ir[12] = -0.3
    rng = np.random.default_rng(42)

    out = apply_rock_amp_and_cab(di, sr, ir, RockAmpConfig(pre_gain=16.0, bleed_db=-28.0), rng)
    assert out.shape == di.shape
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 0.96
    # Overdrive adds upper harmonics (spectral energy above 200 Hz increases significantly)
    spec = np.abs(np.fft.rfft(out))
    freqs = np.fft.rfftfreq(len(out), 1.0 / sr)
    assert float(np.sum(spec[freqs > 200.0])) > 0.25 * float(np.sum(spec))


def test_shift_audio_and_targets_up_updates_frets_and_guards_bounds() -> None:
    sr = 25600
    audio = 0.1 * np.sin(2.0 * np.pi * 110.0 * np.arange(sr // 2, dtype=np.float32) / sr)
    targets = np.full((25, 6), SILENT_CLASS, dtype=np.int64)
    targets[5:15, 0] = 5
    targets[5:15, 1] = 7
    assert max_active_fret(targets) == 7

    s_aud, s_targ = shift_audio_and_targets_up(audio, sr, targets, semitones=7)
    assert len(s_aud) == len(audio)
    assert int(s_targ[10, 0]) == 12
    assert int(s_targ[10, 1]) == 14
    assert int(s_targ[0, 0]) == SILENT_CLASS

    with pytest.raises(ValueError, match="exceeds 19"):
        shift_audio_and_targets_up(audio, sr, targets, semitones=13)
