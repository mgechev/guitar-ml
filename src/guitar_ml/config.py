"""Core domain constants and immutable configurations for guitar-ml."""

from __future__ import annotations

from dataclasses import dataclass

NUM_STRINGS: int = 6
MAX_FRET: int = 19
SILENT_CLASS: int = MAX_FRET + 1
NUM_FRET_CLASSES: int = MAX_FRET + 2  # 0..19 = frets, 20 = silent
STANDARD_TUNING_MIDI: tuple[int, ...] = (40, 45, 50, 55, 59, 64)
STRING_NAMES_LOW_TO_HIGH: tuple[str, ...] = ("E", "A", "D", "G", "B", "e")

# Vocabulary layout for Stage 3 autoregressive tab decoder.
PAD_TOKEN_ID: int = 0
BOS_TOKEN_ID: int = 1
EOS_TOKEN_ID: int = 2
FRAME_SEP_TOKEN_ID: int = 3
NOTE_TOKEN_OFFSET: int = 4
NUM_NOTE_TOKENS: int = NUM_STRINGS * (MAX_FRET + 1)
TAB_VOCAB_SIZE: int = NOTE_TOKEN_OFFSET + NUM_NOTE_TOKENS


@dataclass(frozen=True)
class AudioConfig:
    """Parameters controlling audio loading and CQT feature extraction."""

    sample_rate: int = 25600
    hop_length: int = 1024  # Exact 25.0 Hz frame rate, matching SpectroStream
    fmin_hz: float = 82.4068892282175  # E2 (open low-E string)
    bins_per_octave: int = 24
    num_octaves: int = 6

    @property
    def num_freq_bins(self) -> int:
        """Total number of CQT frequency bins."""
        return self.bins_per_octave * self.num_octaves

    @property
    def frame_rate_hz(self) -> float:
        """Frame rate in Hz."""
        return self.sample_rate / self.hop_length


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters shared across front-end, encoder, and heads."""

    d_model: int = 128
    num_heads: int = 4
    num_encoder_layers: int = 4
    num_decoder_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.15
    max_seq_len: int = 1024
    use_decoder: bool = False


@dataclass(frozen=True)
class TrainConfig:
    """Training loop hyperparameters."""

    window_frames: int = 125  # 5.0 seconds at 25 Hz
    hop_frames: int = 50  # 2.0 seconds stride between training windows
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 15
    silent_class_weight: float = 0.35
    val_player_id: str = "05"
    seed: int = 42
