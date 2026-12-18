"""Physical waveform-domain Body IR, Amp/Cabinet IR, and Room RIR convolution for guitar audio.

Closes the sim-to-real gap for DI electric and synthetic guitar recordings by convolving
clean waveforms with realistic guitar body resonances, tube soft-clipping + speaker cabinet
frequency responses, and acoustic room reverberation tails (RT60 0.25-0.85s).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt


def _biquad_resonance(
    n_samples: int,
    sr: int,
    freq_hz: float,
    decay_sec: float,
    gain: float,
) -> np.ndarray:
    """Synthesize a damped sinusoidal acoustic mode (body cavity or cabinet resonance)."""
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    env = np.exp(-t / max(1e-4, decay_sec))
    return (gain * env * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def synthesize_acoustic_body_ir(sr: int = 25_600, seed: int = 0) -> np.ndarray:
    """Synthesize a realistic classical/acoustic wooden guitar body impulse response (~45 ms)."""
    rng = np.random.default_rng(seed)
    n = int(sr * 0.045)
    ir = np.zeros(n, dtype=np.float32)
    ir[0] = 0.55  # Direct bridge impulse
    # Helmholtz air mode (~95-115 Hz), main top-plate mode (~190-235 Hz), back & upper modes
    modes = [
        (rng.uniform(92.0, 118.0), rng.uniform(0.012, 0.022), rng.uniform(0.28, 0.45)),
        (rng.uniform(185.0, 240.0), rng.uniform(0.010, 0.018), rng.uniform(0.25, 0.42)),
        (rng.uniform(360.0, 460.0), rng.uniform(0.007, 0.014), rng.uniform(0.15, 0.28)),
        (rng.uniform(750.0, 1150.0), rng.uniform(0.005, 0.010), rng.uniform(0.10, 0.22)),
    ]
    for freq, dec, gain in modes:
        ir += _biquad_resonance(n, sr, freq, dec, gain)
    # Gentle warm wooden high-frequency rolloff (nylon/classical character)
    sos = butter(2, rng.uniform(3200.0, 5200.0), btype="low", fs=sr, output="sos")
    ir = sosfilt(sos, ir).astype(np.float32)
    return ir / (np.linalg.norm(ir) + 1e-6)


def synthesize_amp_cabinet_ir(sr: int = 25_600, seed: int = 0) -> np.ndarray:
    """Synthesize a 12-inch guitar speaker cabinet + SM57 mic impulse response (~35 ms)."""
    rng = np.random.default_rng(seed)
    n = int(sr * 0.035)
    ir = np.zeros(n, dtype=np.float32)
    ir[0] = 0.65
    # Speaker low resonance (85-115 Hz), midrange presence peak (1.8-3.2 kHz), cone breakup
    modes = [
        (rng.uniform(85.0, 115.0), rng.uniform(0.008, 0.015), rng.uniform(0.25, 0.42)),
        (rng.uniform(450.0, 750.0), rng.uniform(0.005, 0.010), rng.uniform(-0.18, 0.20)),
        (rng.uniform(1800.0, 3200.0), rng.uniform(0.003, 0.007), rng.uniform(0.22, 0.40)),
    ]
    for freq, dec, gain in modes:
        ir += _biquad_resonance(n, sr, freq, dec, gain)
    # Guitar speaker bandpass: steep roll-off below 75 Hz and above 4.8-6.2 kHz
    hp = butter(2, rng.uniform(68.0, 95.0), btype="high", fs=sr, output="sos")
    lp = butter(4, rng.uniform(4600.0, 6400.0), btype="low", fs=sr, output="sos")
    ir = sosfilt(lp, sosfilt(hp, ir)).astype(np.float32)
    return ir / (np.linalg.norm(ir) + 1e-6)


def synthesize_room_rir(sr: int = 25_600, rt60_sec: float = 0.45, seed: int = 0) -> np.ndarray:
    """Synthesize a realistic bedroom/studio room impulse response with early reflections + tail."""
    rng = np.random.default_rng(seed)
    n = int(sr * min(0.80, rt60_sec * 1.1))
    rir = np.zeros(n, dtype=np.float32)
    rir[0] = 1.0
    # 6 discrete early reflections (5..38 ms)
    for _ in range(6):
        delay = int(sr * rng.uniform(0.005, 0.038))
        if delay < n:
            rir[delay] += float(rng.uniform(-0.28, 0.28))
    # Exponentially decaying diffuse velvet-noise tail
    t = np.arange(n, dtype=np.float32) / float(sr)
    tau = max(0.05, rt60_sec / 6.9078)
    tail = rng.standard_normal(n).astype(np.float32) * np.exp(-t / tau)
    sos = butter(2, rng.uniform(2800.0, 5000.0), btype="low", fs=sr, output="sos")
    tail = sosfilt(sos, tail).astype(np.float32)
    start_diff = min(n - 1, int(sr * 0.015))
    rir[start_diff:] += 0.22 * tail[start_diff:] / (np.max(np.abs(tail)) + 1e-6)
    return rir / (np.linalg.norm(rir) + 1e-6)


def apply_physical_chain(
    waveform: np.ndarray,
    mode: str,
    sr: int = 25_600,
    seed: int = 0,
) -> np.ndarray:
    """Apply physical waveform processing ('amp_room', 'body_room', or 'mic_room') preserving length."""
    rng = np.random.default_rng(seed)
    wav = waveform.astype(np.float32, copy=False)
    n = len(wav)
    if n == 0:
        return wav

    out = wav
    if mode == "amp_room":
        # Mild clean-to-edge-of-breakup tube preamp warmth + 12" cabinet IR + room mic
        drive = float(rng.uniform(1.1, 2.4))
        out = np.tanh(out * drive) / np.tanh(drive)
        cab_ir = synthesize_amp_cabinet_ir(sr, seed=seed)
        out = fftconvolve(out, cab_ir, mode="full")[:n]
    elif mode == "body_room":
        body_ir = synthesize_acoustic_body_ir(sr, seed=seed)
        wet = float(rng.uniform(0.45, 0.80))
        conv = fftconvolve(out, body_ir, mode="full")[:n]
        out = (1.0 - wet) * out + wet * conv

    # Add realistic room RIR + optional laptop mic low-cut + subtle room floor
    rt60 = float(rng.uniform(0.25, 0.65))
    rir = synthesize_room_rir(sr, rt60_sec=rt60, seed=seed + 101)
    room_wet = float(rng.uniform(0.18, 0.42))
    out = (1.0 - room_wet) * out + room_wet * fftconvolve(out, rir, mode="full")[:n]

    if rng.random() < 0.45:
        hp = butter(2, float(rng.uniform(85.0, 145.0)), btype="high", fs=sr, output="sos")
        out = sosfilt(hp, out).astype(np.float32)

    peak = float(np.max(np.abs(out)))
    if peak > 1e-5:
        out = out / peak * float(rng.uniform(0.65, 0.92))
    return out.astype(np.float32, copy=False)
