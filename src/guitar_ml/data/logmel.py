"""Fast 50 Hz short-window (20 ms) Log-Mel spectrogram extractor + ONNX-ready TorchLogMel module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from guitar_ml.data.features import load_mono_audio


@dataclass(frozen=True)
class LogMelConfig:
    """Parameters for 50 Hz 20 ms short-window Log-Mel extraction complementing HCQT."""

    sample_rate: int = 25_600
    n_fft: int = 512  # Exact 20.0 ms attack/offset window
    hop_length: int = 512  # Exact 50.0 Hz (aligned frame-for-frame with HCQT)
    n_mels: int = 64
    fmin_hz: float = 75.0
    fmax_hz: float = 8_000.0


def compute_logmel(waveform: np.ndarray, config: LogMelConfig = LogMelConfig()) -> np.ndarray:
    """Compute standardized [T, 64] 50 Hz short-window Log-Mel features."""
    mel = librosa.feature.melspectrogram(
        y=waveform.astype(np.float32, copy=False),
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        fmin=config.fmin_hz,
        fmax=config.fmax_hz,
        power=1.0,
        center=True,
    )
    log_mel = np.log1p(mel * 10.0)  # [64, T]
    mean = float(np.mean(log_mel))
    std = float(np.std(log_mel)) + 1e-6
    return ((log_mel - mean) / std).T.astype(np.float32, copy=False)


def load_or_cache_logmel(
    track_id: str,
    audio_path: Path,
    target_frames: int,
    cache_dir: Path,
    config: LogMelConfig = LogMelConfig(),
) -> np.ndarray:
    """Load or compute [target_frames, 64] float16 Log-Mel aligned to HCQT frame count."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{track_id}.npy"
    if cache_file.exists():
        arr = np.load(cache_file)
    else:
        wav = load_mono_audio(audio_path, config.sample_rate)
        arr = compute_logmel(wav, config).astype(np.float16)
        np.save(cache_file, arr)

    if len(arr) >= target_frames:
        return arr[:target_frames]
    pad = np.zeros((target_frames - len(arr), config.n_mels), dtype=np.float16)
    return np.vstack([arr, pad])


class TorchLogMel(nn.Module):
    """Exact ONNX-exportable 50 Hz short-window Log-Mel extractor using Conv1d DFT + Mel matrix."""

    def __init__(self, config: LogMelConfig = LogMelConfig()) -> None:
        super().__init__()
        self._hop = config.hop_length
        self._pad = config.n_fft // 2
        n_bins = config.n_fft // 2 + 1
        win = np.hanning(config.n_fft + 1)[:-1].astype(np.float32)
        t = np.arange(config.n_fft, dtype=np.float32)
        k = np.arange(n_bins, dtype=np.float32)[:, None]
        angles = 2.0 * np.pi * k * t[None, :] / config.n_fft
        dft_re = (np.cos(angles) * win[None, :]).astype(np.float32)
        dft_im = (-np.sin(angles) * win[None, :]).astype(np.float32)
        mel_fb = librosa.filters.mel(
            sr=config.sample_rate,
            n_fft=config.n_fft,
            n_mels=config.n_mels,
            fmin=config.fmin_hz,
            fmax=config.fmax_hz,
        ).astype(np.float32)

        self.register_buffer("_dft_re", torch.from_numpy(dft_re).unsqueeze(1))
        self.register_buffer("_dft_im", torch.from_numpy(dft_im).unsqueeze(1))
        self.register_buffer("_mel_fb", torch.from_numpy(mel_fb))  # [64, 257]

    def forward(self, wav: Tensor, target_frames: int = 100) -> Tensor:
        """Convert [B, N] 25.6 kHz mono audio into standardized [B, T, 64] Log-Mel."""
        x = wav.unsqueeze(1)
        re = F.conv1d(x, self._dft_re, stride=self._hop, padding=self._pad)
        im = F.conv1d(x, self._dft_im, stride=self._hop, padding=self._pad)
        mag = torch.sqrt(re * re + im * im + 1e-12)[:, :, :target_frames]  # [B, 257, T]
        mel = torch.matmul(self._mel_fb, mag)  # [B, 64, T]
        log_mel = torch.log1p(mel * 10.0)
        mean = log_mel.mean(dim=(1, 2), keepdim=True)
        std = log_mel.std(dim=(1, 2), unbiased=False, keepdim=True) + 1e-6
        return ((log_mel - mean) / std).transpose(1, 2)


_MEL_SHIFT_CACHE: dict[tuple[int, int], tuple[Tensor, Tensor, Tensor, Tensor]] = {}


def shift_logmel_semitones(
    logmel: Tensor,
    semitones: int,
    config: LogMelConfig = LogMelConfig(),
) -> Tensor:
    """Warp [T, 64] Log-Mel upward by `semitones` along exact Hz-to-mel frequency mapping."""
    if semitones <= 0:
        return logmel
    key = (config.n_mels, semitones)
    if key not in _MEL_SHIFT_CACHE:
        mel_hz = librosa.mel_frequencies(
            n_mels=config.n_mels, fmin=config.fmin_hz, fmax=config.fmax_hz
        )
        src_hz = mel_hz / (2.0 ** (semitones / 12.0))
        src_idx = np.interp(src_hz, mel_hz, np.arange(config.n_mels, dtype=np.float32), left=-1.0, right=-1.0)
        valid = src_idx >= 0.0
        clamped = np.clip(src_idx, 0.0, config.n_mels - 1.0001)
        i0 = np.floor(clamped).astype(np.int64)
        i1 = np.minimum(config.n_mels - 1, i0 + 1)
        w1 = (clamped - i0).astype(np.float32)
        _MEL_SHIFT_CACHE[key] = (
            torch.from_numpy(i0),
            torch.from_numpy(i1),
            torch.from_numpy(w1),
            torch.from_numpy(valid),
        )
    i0, i1, w1, valid = _MEL_SHIFT_CACHE[key]
    warped = logmel[:, i0] * (1.0 - w1) + logmel[:, i1] * w1
    return torch.where(valid.unsqueeze(0), warped, torch.zeros_like(warped))
