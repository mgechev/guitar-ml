"""50 Hz Harmonic Constant-Q Transform (HCQT) feature extractor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

from guitar_ml.data.features import load_mono_audio
from guitar_ml.errors import AudioProcessingError

HCQT_HARMONICS: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)


@dataclass(frozen=True)
class HcqtConfig:
    """Parameters for 50 Hz 6-harmonic CQT extraction covering E2..E6."""

    sample_rate: int = 25_600
    hop_length: int = 512  # Exact 50.0 Hz (20 ms/frame)
    base_fmin_hz: float = 82.4068892282175  # E2 (low E string)
    bins_per_octave: int = 36  # 3 bins per semitone
    num_octaves: int = 4  # 4 octaves = 144 bins (E2..E6 = all 24 frets)
    harmonics: tuple[float, ...] = HCQT_HARMONICS

    @property
    def num_freq_bins(self) -> int:
        """Number of frequency bins per harmonic channel."""
        return self.bins_per_octave * self.num_octaves

    @property
    def num_harmonics(self) -> int:
        """Number of stacked harmonic channels."""
        return len(self.harmonics)

    @property
    def frame_rate_hz(self) -> float:
        """Output frame rate in Hz."""
        return self.sample_rate / self.hop_length

    @property
    def bins_per_semitone(self) -> int:
        """Number of CQT bins per musical semitone."""
        return self.bins_per_octave // 12


def _harmonic_bin_offsets(config: HcqtConfig) -> tuple[int, ...]:
    min_h = min(config.harmonics)
    return tuple(
        int(round(config.bins_per_octave * np.log2(h / min_h)))
        for h in config.harmonics
    )


def compute_hcqt(waveform: np.ndarray, config: HcqtConfig) -> np.ndarray:
    """Compute a standardized 6-harmonic CQT tensor of shape [T, H, F] in a single pass.

    Computes one wide CQT covering the lowest sub-harmonic through the highest
    overtone and slices aligned harmonic channels at exact log-frequency offsets.
    """
    if waveform.ndim != 1 or waveform.size == 0:
        raise AudioProcessingError("Waveform must be a non-empty 1D array.")

    offsets = _harmonic_bin_offsets(config)
    total_bins = max(offsets) + config.num_freq_bins
    lowest_fmin = config.base_fmin_hz * min(config.harmonics)

    cqt_complex = librosa.cqt(
        y=waveform,
        sr=config.sample_rate,
        hop_length=config.hop_length,
        fmin=lowest_fmin,
        n_bins=total_bins,
        bins_per_octave=config.bins_per_octave,
    )
    log_mag = np.log1p(np.abs(cqt_complex) * 10.0)  # [total_bins, T]

    channels: list[np.ndarray] = []
    for offset in offsets:
        band = log_mag[offset : offset + config.num_freq_bins, :]
        mean = float(np.mean(band))
        std = float(np.std(band)) + 1e-6
        channels.append(((band - mean) / std).T)

    # Shape: [T, H, F]
    return np.stack(channels, axis=1).astype(np.float32, copy=False)


def extract_hcqt_from_file(audio_path: Path, config: HcqtConfig) -> np.ndarray:
    """Load an audio file and extract its 50 Hz [T, H, F] HCQT tensor."""
    waveform = load_mono_audio(audio_path, config.sample_rate)
    return compute_hcqt(waveform, config)
