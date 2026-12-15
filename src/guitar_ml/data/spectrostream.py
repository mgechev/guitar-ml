"""SpectroStream 25 Hz continuous acoustic latent extractor (Apple MLX)."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from guitar_ml.errors import AudioProcessingError, DatasetNotFoundError

SPECTROSTREAM_SAMPLE_RATE: int = 48_000
SPECTROSTREAM_HOP_SAMPLES: int = 1_920  # 48,000 / 1,920 = exact 25.0 Hz
SPECTROSTREAM_FRAME_RATE_HZ: float = 25.0
SPECTROSTREAM_BATCH_FRAMES: int = 700  # 28.0 seconds fixed input for exported .mlxfn
SPECTROSTREAM_BATCH_SAMPLES: int = SPECTROSTREAM_BATCH_FRAMES * SPECTROSTREAM_HOP_SAMPLES
SPECTROSTREAM_OVERLAP_FRAMES: int = 100  # 4.0s causal warm-up for chunks beyond 28s
SPECTROSTREAM_EMBEDDING_DIM: int = 256
QUANTIZER_TENSOR_KEY: str = "params/soundstream/quantizer/embedding"


def prepare_stereo_48k(audio_path: Path) -> tuple[np.ndarray, int]:
    """Load an audio file as normalized 48 kHz stereo float32 aligned to 25 Hz frames.

    Args:
        audio_path: Path to a readable audio file.

    Returns:
        Tuple of ``(stereo_waveform [N, 2], num_frames)``.

    Raises:
        AudioProcessingError: If the file is missing or empty.
    """
    if not audio_path.exists():
        raise AudioProcessingError(f"Audio file not found: {audio_path}")

    waveform, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if waveform.size == 0:
        raise AudioProcessingError(f"Audio file is empty: {audio_path}")

    mono = waveform.mean(axis=1) if waveform.ndim > 1 else waveform
    if sample_rate != SPECTROSTREAM_SAMPLE_RATE:
        mono = librosa.resample(
            mono, orig_sr=sample_rate, target_sr=SPECTROSTREAM_SAMPLE_RATE
        )

    peak = float(np.max(np.abs(mono)))
    if peak > 0.0:
        mono = mono / peak

    num_frames = len(mono) // SPECTROSTREAM_HOP_SAMPLES
    if num_frames == 0:
        raise AudioProcessingError(f"Audio shorter than one 40ms frame: {audio_path}")

    trimmed = mono[: num_frames * SPECTROSTREAM_HOP_SAMPLES]
    stereo = np.stack([trimmed, trimmed], axis=1).astype(np.float32, copy=False)
    return stereo, num_frames


def compute_chunk_spans(
    total_frames: int,
    batch_frames: int = SPECTROSTREAM_BATCH_FRAMES,
    overlap_frames: int = SPECTROSTREAM_OVERLAP_FRAMES,
) -> tuple[tuple[int, int, int], ...]:
    """Compute (chunk_start, keep_offset, keep_count) spans covering ``total_frames``.

    Each span feeds up to ``batch_frames`` into the causal batch encoder, using
    ``overlap_frames`` of left context on subsequent chunks to avoid boundary artifacts.
    """
    if total_frames <= 0:
        return ()
    if total_frames <= batch_frames:
        return ((0, 0, total_frames),)

    stride = batch_frames - overlap_frames
    spans: list[tuple[int, int, int]] = []
    emitted = 0

    while emitted < total_frames:
        chunk_start = 0 if emitted == 0 else emitted - overlap_frames
        keep_offset = emitted - chunk_start
        available = min(batch_frames, total_frames - chunk_start)
        keep_count = available - keep_offset
        spans.append((chunk_start, keep_offset, keep_count))
        emitted += keep_count
        if stride <= 0:
            break

    return tuple(spans)


def rvq_codes_to_latents(
    codes: np.ndarray,
    codebook: np.ndarray,
    num_rvq_levels: int | None = None,
) -> np.ndarray:
    """Sum pretrained RVQ codebook vectors across levels to obtain [T, D] latents.

    Args:
        codes: Integer array of shape ``(T, num_codebooks)``.
        codebook: Float32 array of shape ``(num_codebooks, vocab_size, embed_dim)``.
        num_rvq_levels: Optional number of leading RVQ levels to sum (defaults to all).

    Returns:
        Float32 array of shape ``(T, embed_dim)``.
    """
    levels = codes.shape[1] if num_rvq_levels is None else min(num_rvq_levels, codes.shape[1])
    level_indices = np.arange(levels, dtype=np.int64)[None, :]
    selected_codes = codes[:, :levels].astype(np.int64, copy=False)
    return codebook[level_indices, selected_codes].sum(axis=1).astype(np.float32, copy=False)


class SpectroStreamExtractor:
    """Extracts 25 Hz continuous SpectroStream acoustic latents via MLX."""

    def __init__(self, weights_dir: Path, num_rvq_levels: int | None = None) -> None:
        encoder_path = weights_dir / "spectrostream_encoder.mlxfn"
        quantizer_path = weights_dir / "quantizer.safetensors"
        if not encoder_path.exists() or not quantizer_path.exists():
            raise DatasetNotFoundError(
                f"Missing SpectroStream weights under {weights_dir}. "
                "Expected 'spectrostream_encoder.mlxfn' and 'quantizer.safetensors'."
            )

        import mlx.core as mx

        self._mx = mx
        self._encoder_fn = mx.import_function(str(encoder_path))
        quantizer_dict = mx.load(str(quantizer_path))
        self._codebook = np.array(quantizer_dict[QUANTIZER_TENSOR_KEY], dtype=np.float32)
        self._num_rvq_levels = num_rvq_levels

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of output continuous frame embeddings."""
        return int(self._codebook.shape[-1])

    def extract_from_file(self, audio_path: Path) -> np.ndarray:
        """Encode an audio file into [T, 256] continuous SpectroStream latents."""
        stereo, total_frames = prepare_stereo_48k(audio_path)
        code_chunks: list[np.ndarray] = []

        for chunk_start, keep_offset, keep_count in compute_chunk_spans(total_frames):
            codes = self._encode_fixed_chunk(stereo, chunk_start)
            code_chunks.append(codes[keep_offset : keep_offset + keep_count])

        full_codes = np.concatenate(code_chunks, axis=0)
        return rvq_codes_to_latents(full_codes, self._codebook, self._num_rvq_levels)

    def _encode_fixed_chunk(self, stereo: np.ndarray, chunk_start_frame: int) -> np.ndarray:
        start_sample = chunk_start_frame * SPECTROSTREAM_HOP_SAMPLES
        end_sample = min(len(stereo), start_sample + SPECTROSTREAM_BATCH_SAMPLES)
        padded = np.zeros((SPECTROSTREAM_BATCH_SAMPLES, 2), dtype=np.float32)
        padded[: end_sample - start_sample] = stereo[start_sample:end_sample]

        mx_input = self._mx.array(padded[None], dtype=self._mx.float32)
        outputs = self._encoder_fn(mx_input)
        self._mx.eval(outputs)
        return np.array(outputs[0])[0]
