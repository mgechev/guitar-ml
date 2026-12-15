"""Pure audio feature extraction functions (CQT spectrograms)."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from guitar_ml.config import AudioConfig
from guitar_ml.errors import AudioProcessingError


def load_mono_audio(audio_path: Path, target_sample_rate: int) -> np.ndarray:
    """Load an audio file as a normalized mono float32 waveform.

    Args:
        audio_path: Path to a readable audio file (WAV, FLAC, etc.).
        target_sample_rate: Sample rate in Hz to resample to if needed.

    Returns:
        1D float32 numpy array normalized to [-1, 1].

    Raises:
        AudioProcessingError: If the file cannot be read or is empty.
    """
    if not audio_path.exists():
        raise AudioProcessingError(f"Audio file not found: {audio_path}")

    waveform, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if waveform.size == 0:
        raise AudioProcessingError(f"Audio file is empty: {audio_path}")

    mono = waveform.mean(axis=1) if waveform.ndim > 1 else waveform
    if sample_rate != target_sample_rate:
        mono = librosa.resample(mono, orig_sr=sample_rate, target_sr=target_sample_rate)

    peak = float(np.max(np.abs(mono)))
    if peak > 0.0:
        mono = mono / peak
    return mono.astype(np.float32, copy=False)


def compute_log_cqt(waveform: np.ndarray, config: AudioConfig) -> np.ndarray:
    """Compute a standardized log-magnitude CQT spectrogram of shape [T, F].

    Args:
        waveform: 1D mono float32 waveform at ``config.sample_rate``.
        config: Audio feature extraction configuration.

    Returns:
        2D float32 array with shape ``(num_frames, config.num_freq_bins)``.

    Raises:
        AudioProcessingError: If the input waveform is not 1D or is empty.
    """
    if waveform.ndim != 1 or waveform.size == 0:
        raise AudioProcessingError("Waveform must be a non-empty 1D array.")

    cqt_complex = librosa.cqt(
        y=waveform,
        sr=config.sample_rate,
        hop_length=config.hop_length,
        fmin=config.fmin_hz,
        n_bins=config.num_freq_bins,
        bins_per_octave=config.bins_per_octave,
    )
    magnitude = np.abs(cqt_complex)
    log_mag = np.log1p(magnitude * 10.0)
    mean = float(np.mean(log_mag))
    std = float(np.std(log_mag)) + 1e-6
    normalized = (log_mag - mean) / std
    return normalized.T.astype(np.float32, copy=False)


def extract_cqt_from_file(audio_path: Path, config: AudioConfig) -> np.ndarray:
    """Load an audio file and extract its normalized log-CQT spectrogram."""
    waveform = load_mono_audio(audio_path, config.sample_rate)
    return compute_log_cqt(waveform, config)
