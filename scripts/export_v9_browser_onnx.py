"""Export best v9 2D Harmonic-Axial checkpoint to quantized browser ONNX & verify accuracy/speed."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import Tensor, nn

from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, BasicPitchExtractor, DEFAULT_BASIC_PITCH_ONNX
from guitar_ml.data.hcqt import HcqtConfig, compute_hcqt
from guitar_ml.data.logmel import LogMelConfig, TorchLogMel, compute_logmel
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v9_axial import V9AxialHarmonicTranscriber
from scripts.export_browser_onnx import BROWSER_FRAMES, BROWSER_WINDOW_SAMPLES, TorchHcqt, export_demo_clips


class BrowserGuitarV9Model(nn.Module):
    """Self-contained browser ONNX module: raw 25.6 kHz audio + Basic Pitch -> v9 logits."""

    def __init__(
        self,
        hcqt_cfg: HcqtConfig,
        mel_cfg: LogMelConfig,
        transcriber: V9AxialHarmonicTranscriber,
    ) -> None:
        super().__init__()
        self._hcqt = TorchHcqt(hcqt_cfg)
        self._logmel = TorchLogMel(mel_cfg)
        self._transcriber = transcriber

    def forward(self, wav_25k6: Tensor, bp_features: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        hcqt = self._hcqt(wav_25k6)
        logmel = self._logmel(wav_25k6, target_frames=BROWSER_FRAMES)
        out = self._transcriber(hcqt, bp_features, logmel, causal_chunked=False)
        return out.frame_logits, out.onset_logits, out.offset_logits, out.pitch_logits


def load_v9_checkpoint(path: Path) -> tuple[HcqtConfig, LogMelConfig, V9AxialHarmonicTranscriber]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    hcfg = HcqtConfig(**ckpt["hcqt_config"])
    mcfg = LogMelConfig(**ckpt["logmel_config"])
    ccfg = V7ConformerConfig(**ckpt["conformer_config"])
    model = V9AxialHarmonicTranscriber(
        hcfg, mcfg, ccfg, BASIC_PITCH_FEATURE_DIM, axial_dim=int(ckpt.get("axial_dim", 64))
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return hcfg, mcfg, model


def _verify_onnx(
    int8_path: Path,
    v9_model: V9AxialHarmonicTranscriber,
    hcfg: HcqtConfig,
    mcfg: LogMelConfig,
    wav_path: Path,
    label: str,
) -> None:
    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav_25k6 = librosa.resample(wav, orig_sr=sr, target_sr=hcfg.sample_rate)
    start = min(len(wav_25k6) - BROWSER_WINDOW_SAMPLES, hcfg.sample_rate * 2)
    wav_25k6 = wav_25k6[max(0, start) : max(0, start) + BROWSER_WINDOW_SAMPLES].astype(np.float32)

    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX)
    wav_22k = librosa.resample(wav_25k6, orig_sr=hcfg.sample_rate, target_sr=22_050).astype(np.float32)
    bp_raw = bp_ext.extract_from_array(wav_22k, duration_sec=2.0)
    idx = np.linspace(0, len(bp_raw) - 1, BROWSER_FRAMES)
    bp_feat = np.vstack([np.interp(idx, np.arange(len(bp_raw)), bp_raw[:, c]) for c in range(bp_raw.shape[1])]).T.astype(np.float32)

    ref_hcqt = compute_hcqt(wav_25k6, hcfg)[:BROWSER_FRAMES]
    ref_mel = compute_logmel(wav_25k6, mcfg)[:BROWSER_FRAMES]
    with torch.no_grad():
        ref_out = v9_model(
            torch.from_numpy(ref_hcqt).unsqueeze(0),
            torch.from_numpy(bp_feat).unsqueeze(0),
            torch.from_numpy(ref_mel).unsqueeze(0),
            causal_chunked=False,
        )

    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    # Warmup + time
    _ = sess.run(None, {"wav_25k6": wav_25k6[None, :], "bp_features": bp_feat[None, :]})
    t0 = time.perf_counter()
    ort_frame, ort_onset, ort_offset, ort_pitch = sess.run(
        None, {"wav_25k6": wav_25k6[None, :], "bp_features": bp_feat[None, :]}
    )
    ms = (time.perf_counter() - t0) * 1000
    f_corr = float(np.corrcoef(ref_out.frame_logits.numpy().ravel(), ort_frame.ravel())[0, 1])
    p_corr = float(np.corrcoef(ref_out.pitch_logits.numpy().ravel(), ort_pitch.ravel())[0, 1])
    ref_top = np.argmax(ref_out.frame_logits.numpy()[0], axis=-1)
    ort_top = np.argmax(ort_frame[0], axis=-1)
    agree = float((ref_top == ort_top).mean() * 100.0)
    print(
        f"  [{label:12s}] CPU={ms:.1f} ms | frame_corr={f_corr:.4f} | pitch_corr={p_corr:.4f} | argmax_agree={agree:.1f}%",
        flush=True,
    )


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    out_dir = Path("/Users/mgechev/Projects/blog.mgechev.com/static/assets/guitar-ml")
    out_dir.mkdir(parents=True, exist_ok=True)

    hcfg, mcfg, v9_model = load_v9_checkpoint(project_root / "checkpoints/v9_axial_harmonic.pt")
    wrapper = BrowserGuitarV9Model(hcfg, mcfg, v9_model).eval()

    dummy_wav = torch.zeros((1, BROWSER_WINDOW_SAMPLES), dtype=torch.float32)
    dummy_bp = torch.zeros((1, BROWSER_FRAMES, BASIC_PITCH_FEATURE_DIM), dtype=torch.float32)

    fp32_path = project_root / "checkpoints/guitar_v9_browser_fp32.onnx"
    int8_path = out_dir / "guitar_v9_int8.onnx"

    torch.onnx.export(
        wrapper,
        (dummy_wav, dummy_bp),
        str(fp32_path),
        input_names=["wav_25k6", "bp_features"],
        output_names=["frame_logits", "onset_logits", "offset_logits", "pitch_logits"],
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported FP32 ONNX: {fp32_path.stat().st_size / (1024 * 1024):.2f} MB", flush=True)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    print(f"Exported INT8 ONNX: {int8_path.stat().st_size / (1024 * 1024):.2f} MB -> {int8_path}", flush=True)

    shutil.copy2(DEFAULT_BASIC_PITCH_ONNX, out_dir / "basic_pitch.onnx")
    export_demo_clips(project_root, out_dir)

    print("Verifying PyTorch FP32 (librosa) vs Browser INT8 ONNX (baked TorchHcqt+TorchLogMel):", flush=True)
    _verify_onnx(int8_path, v9_model, hcfg, mcfg, project_root / "data/egdb/audio_DI/100.wav", "EGDB DI")
    _verify_onnx(int8_path, v9_model, hcfg, mcfg, project_root / "data/gaps/audio_25k6/031_vpswc.wav", "GAPS Nylon")


if __name__ == "__main__":
    main()
