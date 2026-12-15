"""Basic Pitch ONNX 25 Hz polyphonic note and onset posteriorgram extractor."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf

from guitar_ml.errors import AudioProcessingError, DatasetNotFoundError

BASIC_PITCH_SR: int = 22_050
BASIC_PITCH_HOP: int = 256
BASIC_PITCH_FPS: float = BASIC_PITCH_SR / BASIC_PITCH_HOP
BASIC_PITCH_WINDOW_SAMPLES: int = 43_844
BASIC_PITCH_OVERLAP_FRAMES: int = 30
BASIC_PITCH_HALF_OVERLAP: int = BASIC_PITCH_OVERLAP_FRAMES // 2
BASIC_PITCH_MIDI_OFFSET: int = 21  # Bin 0 = A0 (MIDI 21)

GUITAR_MIN_MIDI: int = 40  # E2
GUITAR_MAX_MIDI: int = 88  # E6 (24th fret on high e)
GUITAR_NUM_PITCHES: int = GUITAR_MAX_MIDI - GUITAR_MIN_MIDI + 1  # 49 pitches
BASIC_PITCH_FEATURE_DIM: int = GUITAR_NUM_PITCHES * 2  # 49 notes + 49 onsets = 98

DEFAULT_BASIC_PITCH_ONNX = Path(
    "/Users/mgechev/Library/Application Support/tools.guitarist.studio"
    "/models_cache/basic_pitch/nmp.onnx"
)


def resample_posteriorgram_to_fps(
    matrix: np.ndarray,
    duration_sec: float,
    target_fps: float,
) -> np.ndarray:
    """Linearly resample a [T_src, D] posteriorgram onto a uniform ``target_fps`` grid."""
    target_frames = max(1, int(round(duration_sec * target_fps)))
    if len(matrix) == 0:
        return np.zeros((target_frames, matrix.shape[1]), dtype=np.float32)
    if len(matrix) == target_frames:
        return matrix.astype(np.float32, copy=False)

    positions = np.linspace(0.0, len(matrix) - 1, target_frames, dtype=np.float32)
    lo = np.floor(positions).astype(np.int64)
    hi = np.minimum(lo + 1, len(matrix) - 1)
    weight = (positions - lo)[:, None]
    return (matrix[lo] * (1.0 - weight) + matrix[hi] * weight).astype(np.float32)


def slice_guitar_posteriorgrams(
    notes_88: np.ndarray,
    onsets_88: np.ndarray,
) -> np.ndarray:
    """Slice 88-key note & onset posteriorgrams to the 49-pitch guitar range [T, 98]."""
    lo_bin = GUITAR_MIN_MIDI - BASIC_PITCH_MIDI_OFFSET
    hi_bin = GUITAR_MAX_MIDI - BASIC_PITCH_MIDI_OFFSET + 1
    return np.concatenate(
        [notes_88[:, lo_bin:hi_bin], onsets_88[:, lo_bin:hi_bin]], axis=-1
    ).astype(np.float32, copy=False)


class BasicPitchExtractor:
    """Extracts 25 Hz guitar note + onset posteriorgrams [T, 98] via Basic Pitch ONNX."""

    def __init__(
        self,
        model_path: Path = DEFAULT_BASIC_PITCH_ONNX,
        target_fps: float = 25.0,
    ) -> None:
        if not model_path.exists():
            raise DatasetNotFoundError(f"Basic Pitch ONNX model not found: {model_path}")
        self._session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._note_out, self._onset_out = _resolve_note_onset_outputs(self._session)
        self._target_fps = target_fps

    def extract_from_file(self, audio_path: Path) -> np.ndarray:
        """Load an audio file and extract [T, 98] Basic Pitch guitar posteriorgrams."""
        mono_22k, duration_sec = _load_mono_22k(audio_path)
        return self.extract_from_array(mono_22k, duration_sec)

    def extract_from_array(
        self,
        mono_22k: np.ndarray,
        duration_sec: float | None = None,
    ) -> np.ndarray:
        """Run windowed ONNX inference on a 22,050 Hz mono float32 waveform."""
        if mono_22k.size == 0:
            raise AudioProcessingError("Empty waveform passed to BasicPitchExtractor.")
        dur = duration_sec if duration_sec is not None else len(mono_22k) / BASIC_PITCH_SR
        pad = BASIC_PITCH_OVERLAP_FRAMES * BASIC_PITCH_HOP // 2
        padded = np.concatenate([np.zeros(pad, dtype=np.float32), mono_22k])
        windows = _slice_windows(padded)
        notes_raw, onsets_raw = self._run_batched(windows)

        src_frames = int(np.ceil(dur * BASIC_PITCH_FPS))
        notes_88 = _unwrap_windows(notes_raw, src_frames)
        onsets_88 = _unwrap_windows(onsets_raw, src_frames)
        guitar_98 = slice_guitar_posteriorgrams(notes_88, onsets_88)
        return resample_posteriorgram_to_fps(guitar_98, dur, self._target_fps)

    def _run_batched(
        self,
        windows: np.ndarray,
        batch_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        note_chunks: list[np.ndarray] = []
        onset_chunks: list[np.ndarray] = []
        for start in range(0, len(windows), batch_size):
            batch = windows[start : start + batch_size, :, np.newaxis]
            notes_out, onsets_out = self._session.run(
                [self._note_out, self._onset_out], {self._input_name: batch}
            )
            note_chunks.append(notes_out)
            onset_chunks.append(onsets_out)
        return np.concatenate(note_chunks, axis=0), np.concatenate(onset_chunks, axis=0)


def _resolve_note_onset_outputs(session: ort.InferenceSession) -> tuple[str, str]:
    by_name = {out.name: out for out in session.get_outputs()}
    if "StatefulPartitionedCall:1" in by_name and "StatefulPartitionedCall:2" in by_name:
        return "StatefulPartitionedCall:1", "StatefulPartitionedCall:2"
    mat_88 = [out.name for out in session.get_outputs() if out.shape[-1] == 88]
    if len(mat_88) != 2:
        raise AudioProcessingError(f"Unexpected Basic Pitch ONNX outputs: {list(by_name)}")
    return mat_88[0], mat_88[1]


def _load_mono_22k(audio_path: Path) -> tuple[np.ndarray, float]:
    if not audio_path.exists():
        raise AudioProcessingError(f"Audio file not found: {audio_path}")
    waveform, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if waveform.size == 0:
        raise AudioProcessingError(f"Audio file is empty: {audio_path}")
    mono = waveform.mean(axis=1) if waveform.ndim > 1 else waveform
    duration_sec = len(mono) / sr
    if sr != BASIC_PITCH_SR:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=BASIC_PITCH_SR)
    return mono.astype(np.float32, copy=False), duration_sec


def _slice_windows(padded_audio: np.ndarray) -> np.ndarray:
    win_frames = (BASIC_PITCH_WINDOW_SAMPLES + BASIC_PITCH_HOP - 1) // BASIC_PITCH_HOP
    hop_samples = (win_frames - BASIC_PITCH_OVERLAP_FRAMES) * BASIC_PITCH_HOP
    windows: list[np.ndarray] = []
    for start in range(0, len(padded_audio), hop_samples):
        chunk = padded_audio[start : start + BASIC_PITCH_WINDOW_SAMPLES]
        if len(chunk) < BASIC_PITCH_WINDOW_SAMPLES:
            chunk = np.pad(chunk, (0, BASIC_PITCH_WINDOW_SAMPLES - len(chunk)))
        windows.append(chunk)
    return np.stack(windows, axis=0).astype(np.float32)


def _unwrap_windows(output: np.ndarray, target_frames: int) -> np.ndarray:
    trimmed = output[:, BASIC_PITCH_HALF_OVERLAP:-BASIC_PITCH_HALF_OVERLAP, :]
    return trimmed.reshape(-1, output.shape[-1])[:target_frames].astype(np.float32)
