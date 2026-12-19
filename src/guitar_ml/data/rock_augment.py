"""High-gain guitar amp + real cabinet-IR DSP and high-fret pitch-shift augmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, lfilter, resample_poly

from guitar_ml.config import MAX_FRET, NUM_STRINGS, SILENT_CLASS


@dataclass(frozen=True)
class RockAmpConfig:
    """Parameters for a realistic multi-stage guitar overdrive + cabinet IR chain."""

    pre_gain: float = 12.0
    asymmetry: float = 0.18
    power_drive: float = 1.8
    hpf_hz: float = 110.0
    lpf_hz: float = 5500.0
    bleed_db: float = -30.0  # simulated stem-separation noise floor (<= -60 disables)


def load_cabinet_ir(ir_path: Path, target_sr: int = 25600) -> np.ndarray:
    """Load, mono-mix, resample, and energy-normalize a guitar cabinet impulse response."""
    ir, sr = sf.read(ir_path, dtype="float32")
    if ir.ndim > 1:
        ir = ir.mean(axis=1)
    if sr != target_sr:
        g = int(np.gcd(sr, target_sr))
        ir = resample_poly(ir, target_sr // g, sr // g).astype(np.float32)
    # Trim trailing near-silence past 80 ms for fast convolution
    max_len = min(len(ir), int(target_sr * 0.08))
    ir = ir[:max_len]
    norm = float(np.sqrt(np.sum(ir * ir)) + 1e-8)
    return (ir / norm).astype(np.float32)


def _butter_filter(audio: np.ndarray, cutoff_hz: float, sr: int, btype: str) -> np.ndarray:
    nyq = 0.5 * sr
    wn = float(np.clip(cutoff_hz / nyq, 0.005, 0.95))
    b, a = butter(2, wn, btype=btype)
    return lfilter(b, a, audio).astype(np.float32)


def _generate_pink_noise(length: int, rng: np.random.Generator) -> np.ndarray:
    """Generate simple 1/f-tilted noise mimicking Demucs background stem bleed."""
    white = rng.standard_normal(length).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length)
    scale = 1.0 / np.maximum(freqs, 1e-3) ** 0.5
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=length).astype(np.float32)
    pink /= float(np.sqrt(np.mean(pink * pink)) + 1e-8)
    return pink


def apply_rock_amp_and_cab(
    di_audio: np.ndarray,
    sr: int,
    cab_ir: np.ndarray,
    cfg: RockAmpConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Run clean electric DI guitar through high-gain tube waveshaping + real cabinet IR."""
    x = di_audio.astype(np.float32, copy=True)
    rms = float(np.sqrt(np.mean(x * x)) + 1e-8)
    if rms < 1e-5:
        return x
    # Normalize input into consistent preamp operating level
    x = x / (rms * 4.0)

    # 1. Tight high-pass before gain (Tube Screamer style low-end tightening)
    x = _butter_filter(x, cfg.hpf_hz, sr, "high")

    # 2. Preamp Stage 1: asymmetric soft tube clipping (generates even + odd harmonics)
    bias = cfg.asymmetry
    x = np.tanh(cfg.pre_gain * x + bias) - np.tanh(bias)
    x = _butter_filter(x, cfg.lpf_hz, sr, "low")

    # 3. Poweramp Stage 2: warm saturation
    x = np.tanh(cfg.power_drive * x).astype(np.float32)

    # 4. Convolve with real guitar speaker cabinet impulse response
    y = fftconvolve(x, cab_ir, mode="full")[: len(x)].astype(np.float32)

    # 5. Match output level + optional stem-bleed noise floor
    out_rms = float(np.sqrt(np.mean(y * y)) + 1e-8)
    target_rms = min(0.22, max(0.08, rms * 1.4))
    y = y * (target_rms / out_rms)

    if cfg.bleed_db > -60.0:
        noise = _generate_pink_noise(len(y), rng)
        noise_scale = target_rms * (10.0 ** (cfg.bleed_db / 20.0))
        y = y + noise * noise_scale

    peak = float(np.max(np.abs(y)) + 1e-8)
    if peak > 0.95:
        y = y * (0.95 / peak)
    return y.astype(np.float32)


def max_active_fret(targets: np.ndarray) -> int:
    """Return highest active fret (0..19) in `[T, 6]` target array, or -1 if silent."""
    active = targets[targets != SILENT_CLASS]
    return int(np.max(active)) if len(active) > 0 else -1


def shift_audio_and_targets_up(
    audio: np.ndarray,
    sr: int,
    targets: np.ndarray,
    semitones: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pitch-shift DI audio up by `+semitones` and shift all active fret targets identically.

    Raises ValueError if any active fret would exceed ``MAX_FRET`` (19).
    """
    if semitones <= 0:
        return audio.copy(), targets.copy()
    hi = max_active_fret(targets)
    if hi >= 0 and hi + semitones > MAX_FRET:
        raise ValueError(f"Cannot shift max fret {hi} up by +{semitones} (exceeds {MAX_FRET}).")

    shifted_audio = librosa.effects.pitch_shift(audio.astype(np.float32), sr=sr, n_steps=float(semitones))
    shifted_targets = targets.copy()
    active_mask = shifted_targets != SILENT_CLASS
    shifted_targets[active_mask] = shifted_targets[active_mask] + semitones
    assert shifted_targets.shape[-1] == NUM_STRINGS
    return shifted_audio.astype(np.float32), shifted_targets
