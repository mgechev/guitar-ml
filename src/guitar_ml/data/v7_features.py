"""v7 Streaming Tri-Window STFT-LogFreq + 20 ms Log-Mel + Causal PCEN + 16-dim Tone Descriptor.

100% ONNX-native (pure Conv1d/STFT + matrix projection) with low algorithmic latency (~40-80 ms
vs 625 ms for E2 CQT) and causal PCEN normalization identical between full-track training and live
real-time streaming.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import torch
from scipy.signal import lfilter
from torch import Tensor, nn
from torch.nn import functional as F

from guitar_ml.data.features import load_mono_audio


@dataclass(frozen=True)
class V7FeatureConfig:
    """Immutable configuration for v7 50 Hz streaming harmonic STFT-LogFreq + Log-Mel + PCEN."""

    sample_rate: int = 25_600
    hop_length: int = 512  # Exact 50.0 Hz (20.0 ms per frame)
    short_n_fft: int = 512  # 20 ms: crisp attacks + Log-Mel + high harmonics
    mid_n_fft: int = 2048  # 80 ms: 12.5 Hz resolution for mid guitar register
    low_n_fft: int = 4096  # 160 ms: 6.25 Hz resolution for low E2..D3 fundamentals
    fmin_hz: float = 82.4068892282175  # E2 (MIDI 40)
    bins_per_octave: int = 36  # 3 bins per semitone
    num_freq_bins: int = 144  # 4 octaves: E2..E6 (48 exact semitones)
    harmonics: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
    n_mels: int = 64
    mel_fmin_hz: float = 75.0
    mel_fmax_hz: float = 8_000.0
    pcen_smooth_coeff: float = 0.04  # ~0.5s causal EMA time constant at 50 Hz
    pcen_alpha: float = 0.80
    pcen_delta: float = 2.0
    pcen_r: float = 0.50
    pcen_eps: float = 1e-5
    tone_dim: int = 16

    @property
    def frame_rate_hz(self) -> float:
        return self.sample_rate / self.hop_length

    @property
    def num_harmonics(self) -> int:
        return len(self.harmonics)


def _build_logfreq_matrix(
    sr: int,
    n_fft: int,
    center_freqs: np.ndarray,
    bins_per_octave: int,
) -> np.ndarray:
    """Build triangular/Gaussian [F, n_fft//2+1] filterbank mapping STFT magnitudes to log-freq."""
    n_bins = n_fft // 2 + 1
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float64)
    nyq = sr / 2.0
    fb = np.zeros((len(center_freqs), n_bins), dtype=np.float32)
    # Half-bandwidth = 1/bins_per_octave in log2 space, floored by 1.25 FFT bins
    semitone_bw = (2.0 ** (1.0 / bins_per_octave) - 1.0)
    df = sr / n_fft

    for i, fc in enumerate(center_freqs):
        if fc <= 0.0 or fc >= nyq * 0.98:
            continue
        sigma = max(0.75 * df, 0.55 * fc * semitone_bw)
        weights = np.exp(-0.5 * ((fft_freqs - fc) / sigma) ** 2)
        weights[weights < 1e-3] = 0.0
        total = float(weights.sum())
        if total > 1e-8:
            fb[i] = (weights / total).astype(np.float32)
    return fb


def _build_triwindow_harmonic_banks(
    cfg: V7FeatureConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build low/mid/short filterbanks for 6 harmonics + 64-bin Log-Mel bank.

    Routes each (harmonic, freq_bin) to the optimal STFT window by frequency:
      - < 220 Hz  -> low_n_fft  (4096, 6.25 Hz spacing for crisp bass pitch separation)
      - 220..1200 -> mid_n_fft  (2048, 12.5 Hz spacing)
      - >= 1200   -> short_n_fft (512, 20 ms attack sharpness)
    """
    base_freqs = cfg.fmin_hz * (2.0 ** (np.arange(cfg.num_freq_bins) / cfg.bins_per_octave))
    all_freqs = np.concatenate([base_freqs * h for h in cfg.harmonics])  # [H * F]

    fb_low = _build_logfreq_matrix(cfg.sample_rate, cfg.low_n_fft, all_freqs, cfg.bins_per_octave)
    fb_mid = _build_logfreq_matrix(cfg.sample_rate, cfg.mid_n_fft, all_freqs, cfg.bins_per_octave)
    fb_short = _build_logfreq_matrix(cfg.sample_rate, cfg.short_n_fft, all_freqs, cfg.bins_per_octave)

    low_mask = (all_freqs < 220.0).astype(np.float32)[:, None]
    mid_mask = ((all_freqs >= 220.0) & (all_freqs < 1200.0)).astype(np.float32)[:, None]
    short_mask = (all_freqs >= 1200.0).astype(np.float32)[:, None]

    mel_fb = librosa.filters.mel(
        sr=cfg.sample_rate,
        n_fft=cfg.short_n_fft,
        n_mels=cfg.n_mels,
        fmin=cfg.mel_fmin_hz,
        fmax=cfg.mel_fmax_hz,
    ).astype(np.float32)

    return fb_low * low_mask, fb_mid * mid_mask, fb_short * short_mask, mel_fb


_BANK_CACHE: dict[V7FeatureConfig, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_banks(cfg: V7FeatureConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if cfg not in _BANK_CACHE:
        _BANK_CACHE[cfg] = _build_triwindow_harmonic_banks(cfg)
    return _BANK_CACHE[cfg]


def apply_causal_pcen_np(energy: np.ndarray, cfg: V7FeatureConfig) -> np.ndarray:
    """Apply causal Per-Channel Energy Normalization along axis 0 (time).

    Silence maps cleanly to ~0.0 (bounded, non-negative), eliminating global vs 2s-window
    z-score noise explosions in live streaming.
    """
    e = np.maximum(energy.astype(np.float32, copy=False), 0.0)
    s = cfg.pcen_smooth_coeff
    # Causal 1st-order IIR: M[t] = (1 - s) * M[t-1] + s * E[t]
    m = lfilter([s], [1.0, -(1.0 - s)], e, axis=0).astype(np.float32)
    denom = np.power(cfg.pcen_eps + np.maximum(m, 0.0), cfg.pcen_alpha)
    pcen = np.power(e / denom + cfg.pcen_delta, cfg.pcen_r) - (cfg.pcen_delta ** cfg.pcen_r)
    return np.maximum(pcen, 0.0).astype(np.float32, copy=False)


def compute_causal_tone_descriptor(
    hspec: np.ndarray,
    logmel: np.ndarray,
    cfg: V7FeatureConfig = V7FeatureConfig(),
) -> np.ndarray:
    """Compute causal 16-dim guitar/mic/room tone descriptor [T, 16] from PCEN features.

    Captures 6 octave-band energy ratios (from Log-Mel), 5 harmonic brightness ratios
    (H0.5, H2..H5 relative to H1), spectral centroid, high/low tilt, total loudness,
    spectral flatness, and crest factor — causally smoothed (~1.0s EMA).
    """
    num_frames = hspec.shape[0]
    desc = np.zeros((num_frames, cfg.tone_dim), dtype=np.float32)

    # 6 coarse mel bands (0..5)
    mel_splits = np.array_split(logmel, 6, axis=1)
    band_means = np.stack([b.mean(axis=1) for b in mel_splits], axis=1)  # [T, 6]
    mel_total = np.maximum(band_means.sum(axis=1, keepdims=True), 1e-4)
    desc[:, 0:6] = band_means / mel_total

    # 5 harmonic ratios relative to fundamental H1 (index 1) -> dims 6..10
    h_energy = hspec.mean(axis=2)  # [T, 6]
    h1 = np.maximum(h_energy[:, 1:2], 1e-4)
    desc[:, 6] = np.clip(h_energy[:, 0] / h1[:, 0], 0.0, 3.0)
    for k in range(4):
        desc[:, 7 + k] = np.clip(h_energy[:, 2 + k] / h1[:, 0], 0.0, 3.0)

    # Global spectral statistics -> dims 11..15
    bins = np.linspace(0.0, 1.0, logmel.shape[1], dtype=np.float32)[None, :]
    m_sum = np.maximum(logmel.sum(axis=1), 1e-4)
    desc[:, 11] = (logmel * bins).sum(axis=1) / m_sum  # Spectral centroid
    desc[:, 12] = (band_means[:, 4] + band_means[:, 5] - band_means[:, 0] - band_means[:, 1]) / mel_total[:, 0]
    desc[:, 13] = np.log1p(m_sum)  # Loudness
    geo = np.exp(np.mean(np.log(np.maximum(logmel, 1e-4)), axis=1))
    desc[:, 14] = np.clip(geo / np.maximum(logmel.mean(axis=1), 1e-4), 0.0, 1.0)  # Flatness
    desc[:, 15] = np.clip(logmel.max(axis=1) / np.maximum(logmel.mean(axis=1), 1e-4), 0.0, 10.0) / 10.0

    # Causal ~1.0s EMA smoothing (alpha = 0.02 at 50 Hz)
    return lfilter([0.02], [1.0, -0.98], desc, axis=0).astype(np.float32)


def compute_v7_features(
    waveform: np.ndarray,
    cfg: V7FeatureConfig = V7FeatureConfig(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract causal 50 Hz (hspec [T, 6, 144], logmel [T, 64], tone [T, 16]) from mono 25.6 kHz audio."""
    wav = waveform.astype(np.float32, copy=False)
    fb_low, fb_mid, fb_short, mel_fb = _get_banks(cfg)

    def _stft_mag(n_fft: int) -> np.ndarray:
        return np.abs(
            librosa.stft(wav, n_fft=n_fft, hop_length=cfg.hop_length, window="hann", center=True)
        ).astype(np.float32)

    mag_s = _stft_mag(cfg.short_n_fft)
    mag_m = _stft_mag(cfg.mid_n_fft)
    mag_l = _stft_mag(cfg.low_n_fft)
    num_frames = min(mag_s.shape[1], mag_m.shape[1], mag_l.shape[1])

    # Project tri-window magnitudes -> [H*F, T] -> [T, H, F]
    h_raw = (
        fb_low @ mag_l[:, :num_frames]
        + fb_mid @ mag_m[:, :num_frames]
        + fb_short @ mag_s[:, :num_frames]
    )
    h_raw = h_raw.T.reshape(num_frames, cfg.num_harmonics, cfg.num_freq_bins)
    mel_raw = (mel_fb @ mag_s[:, :num_frames]).T  # [T, 64]

    hspec = apply_causal_pcen_np(h_raw, cfg)
    logmel = apply_causal_pcen_np(mel_raw, cfg)
    tone = compute_causal_tone_descriptor(hspec, logmel, cfg)
    return hspec, logmel, tone


def extract_v7_features_from_file(
    audio_path: Path,
    cfg: V7FeatureConfig = V7FeatureConfig(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load audio at 25.6 kHz mono and extract v7 streaming PCEN features."""
    wav = load_mono_audio(audio_path, cfg.sample_rate)
    return compute_v7_features(wav, cfg)


class TorchV7CausalPCEN(nn.Module):
    """Exact ONNX-exportable stateful causal PCEN module matching `apply_causal_pcen_np`."""

    def __init__(self, cfg: V7FeatureConfig = V7FeatureConfig()) -> None:
        super().__init__()
        self._s = cfg.pcen_smooth_coeff
        self._alpha = cfg.pcen_alpha
        self._delta = cfg.pcen_delta
        self._r = cfg.pcen_r
        self._eps = cfg.pcen_eps
        self._delta_r = cfg.pcen_delta ** cfg.pcen_r

    def forward(self, energy: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Apply causal PCEN over `[B, T, ...]` energy tensor, returning `(pcen, next_state)`."""
        e = energy.clamp(min=0.0)
        cur = torch.zeros_like(e[:, 0]) if state is None else state
        smoothed = []
        s = self._s
        one_minus_s = 1.0 - s
        for t in range(e.size(1)):
            cur = one_minus_s * cur + s * e[:, t]
            smoothed.append(cur)
        m = torch.stack(smoothed, dim=1)
        denom = torch.pow(self._eps + m.clamp(min=0.0), self._alpha)
        pcen = torch.pow(e / denom + self._delta, self._r) - self._delta_r
        return pcen.clamp(min=0.0), cur
