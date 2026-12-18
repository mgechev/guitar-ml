"""Export the guitar-ml v4 browser bundle: TorchHcqt + v3 Conformer INT8 ONNX + Basic Pitch + demo clips."""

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
from scipy.signal import firwin
from torch import Tensor, nn
from torch.nn import functional as F

from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, BasicPitchExtractor, DEFAULT_BASIC_PITCH_ONNX
from guitar_ml.data.hcqt import HcqtConfig, _harmonic_bin_offsets, compute_hcqt
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.v3_transcriber import FactorizedOnsetsOffsetsTranscriber

BROWSER_WINDOW_SAMPLES = 51_200  # 2.0 s @ 25.6 kHz -> 101 frames (sliced to 100)
BROWSER_FRAMES = 100


class TorchHcqt(nn.Module):
    """Exact librosa-matched 50 Hz 6-harmonic CQT using multi-octave Conv1d."""

    def __init__(self, cfg: HcqtConfig) -> None:
        super().__init__()
        self._offsets = _harmonic_bin_offsets(cfg)
        self._num_freq_bins = cfg.num_freq_bins
        self._total_bins = max(self._offsets) + cfg.num_freq_bins
        self._bpo = cfg.bins_per_octave
        self._n_oct = int(np.ceil(self._total_bins / self._bpo))

        lowest = cfg.base_fmin_hz * min(cfg.harmonics)
        freqs_all = lowest * (2.0 ** (np.arange(self._total_bins) / self._bpo))
        lengths_all, _ = librosa.filters.wavelet_lengths(freqs=freqs_all, sr=cfg.sample_rate)
        lp = (firwin(33, 0.45) * np.sqrt(2.0)).astype(np.float32)
        self.register_buffer("_lp", torch.from_numpy(lp).view(1, 1, -1))

        self._oct_re = nn.ParameterList()
        self._oct_im = nn.ParameterList()
        self._oct_hops: list[int] = []
        self._oct_down: list[bool] = []

        my_sr, my_hop = float(cfg.sample_rate), cfg.hop_length
        for o in range(self._n_oct):
            hi_end = self._total_bins - o * self._bpo
            lo_start = max(0, hi_end - self._bpo)
            basis, lengths_o = librosa.filters.wavelet(freqs=freqs_all[lo_start:hi_end], sr=my_sr, pad_fft=False)
            scale = (lengths_o * np.sqrt(cfg.sample_rate / my_sr) / np.sqrt(lengths_all[lo_start:hi_end]))[:, None]
            b_scaled = basis * scale
            if b_scaled.shape[-1] % 2 == 0:
                b_scaled = np.pad(b_scaled, ((0, 0), (0, 1)))
            self._oct_re.append(nn.Parameter(torch.from_numpy(b_scaled.real.astype(np.float32)).unsqueeze(1), requires_grad=False))
            self._oct_im.append(nn.Parameter(torch.from_numpy(b_scaled.imag.astype(np.float32)).unsqueeze(1), requires_grad=False))
            self._oct_hops.append(my_hop)
            can_down = (o < self._n_oct - 1) and (my_hop % 2 == 0) and (freqs_all[lo_start - 1] <= my_sr / 5.0)
            self._oct_down.append(can_down)
            if can_down:
                my_hop //= 2
                my_sr /= 2.0

    def forward(self, wav: Tensor) -> Tensor:
        """Convert [1, 51200] 25.6 kHz mono audio into [1, 100, 6, 144] HCQT."""
        x = wav.unsqueeze(1)
        slices: list[Tensor] = []
        for o in range(self._n_oct):
            re_w, im_w = self._oct_re[o], self._oct_im[o]
            pad = re_w.shape[-1] // 2
            re = F.conv1d(x, re_w, stride=self._oct_hops[o], padding=pad)
            im = F.conv1d(x, im_w, stride=self._oct_hops[o], padding=pad)
            mag = torch.sqrt(re * re + im * im + 1e-12)[:, :, :BROWSER_FRAMES]
            slices.append(mag)
            if self._oct_down[o]:
                x = F.conv1d(x, self._lp, stride=2, padding=16)

        slices.reverse()
        full = torch.cat(slices, dim=1)
        log_mag = torch.log1p(full * 10.0)
        chans = []
        for off in self._offsets:
            band = log_mag[:, off : off + self._num_freq_bins, :]
            mean = band.mean(dim=(1, 2), keepdim=True)
            std = band.std(dim=(1, 2), unbiased=False, keepdim=True) + 1e-6
            chans.append(((band - mean) / std).transpose(1, 2))
        return torch.stack(chans, dim=2)


class BrowserGuitarV4Model(nn.Module):
    """End-to-end browser ONNX module: raw 25.6 kHz audio + Basic Pitch -> v3 logits."""

    def __init__(self, hcqt_cfg: HcqtConfig, transcriber: FactorizedOnsetsOffsetsTranscriber) -> None:
        super().__init__()
        self._hcqt = TorchHcqt(hcqt_cfg)
        self._transcriber = transcriber

    def forward(self, wav_25k6: Tensor, bp_features: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        hcqt = self._hcqt(wav_25k6)
        out = self._transcriber(hcqt, bp_features)
        return out.frame_logits, out.onset_logits, out.offset_logits, out.pitch_logits


def load_v3_model(checkpoint_path: Path) -> tuple[HcqtConfig, FactorizedOnsetsOffsetsTranscriber]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hcqt_cfg = HcqtConfig(**ckpt["hcqt_config"]) if "hcqt_config" in ckpt else HcqtConfig()
    conf_cfg = ConformerConfig(**ckpt["conformer_config"]) if "conformer_config" in ckpt else ConformerConfig()
    model = FactorizedOnsetsOffsetsTranscriber(
        hcqt_config=hcqt_cfg,
        conformer_config=conf_cfg,
        aux_pitch_dim=BASIC_PITCH_FEATURE_DIM,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return hcqt_cfg, model


def export_demo_clips(project_root: Path, out_dir: Path) -> None:
    """Export two short, crisp 8-second clean electric DI guitar clips (22.05 kHz 16-bit WAV)."""
    candidates = [
        ("egdb_chords.wav", project_root / "data/egdb/audio_DI/120.wav", 0.0, 8.0),
        ("egdb_riff.wav", project_root / "data/egdb/audio_DI/150.wav", 0.0, 8.0),
        ("gaps_nylon.wav", project_root / "data/gaps/audio_25k6/031_vpswc.wav", 1.0, 8.0),
    ]
    for name, src, start_s, dur_s in candidates:
        if not src.exists():
            continue
        wav, sr = sf.read(src, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        seg = wav[int(start_s * sr) : int((start_s + dur_s) * sr)]
        seg_22k = librosa.resample(seg, orig_sr=sr, target_sr=22_050)
        peak = float(np.max(np.abs(seg_22k))) or 1.0
        seg_22k = (seg_22k / peak * 0.90).astype(np.float32)
        sf.write(out_dir / name, seg_22k, 22_050, subtype="PCM_16")
        print(f"Exported demo clip {name}: {(out_dir / name).stat().st_size / 1024:.1f} KB")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    out_dir = Path("/Users/mgechev/Projects/blog.mgechev.com/static/assets/guitar-ml")
    out_dir.mkdir(parents=True, exist_ok=True)

    hcqt_cfg, v3_model = load_v3_model(project_root / "checkpoints/v5_multiguitar_small.pt")
    wrapper = BrowserGuitarV4Model(hcqt_cfg, v3_model).eval()

    dummy_wav = torch.zeros((1, BROWSER_WINDOW_SAMPLES), dtype=torch.float32)
    dummy_bp = torch.zeros((1, BROWSER_FRAMES, BASIC_PITCH_FEATURE_DIM), dtype=torch.float32)

    fp32_path = project_root / "checkpoints/guitar_v5_browser_fp32.onnx"
    int8_path = out_dir / "guitar_v4_int8.onnx"

    torch.onnx.export(
        wrapper,
        (dummy_wav, dummy_bp),
        str(fp32_path),
        input_names=["wav_25k6", "bp_features"],
        output_names=["frame_logits", "onset_logits", "offset_logits", "pitch_logits"],
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported FP32 ONNX: {fp32_path.stat().st_size / (1024 * 1024):.2f} MB")

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    print(f"Exported INT8 ONNX: {int8_path.stat().st_size / (1024 * 1024):.2f} MB")

    shutil.copy2(DEFAULT_BASIC_PITCH_ONNX, out_dir / "basic_pitch.onnx")
    print(f"Copied basic_pitch.onnx: {(out_dir / 'basic_pitch.onnx').stat().st_size / 1024:.1f} KB")

    export_demo_clips(project_root, out_dir)

    # Verify PyTorch (librosa HCQT) vs INT8 ONNX (baked TorchHcqt) on real clean electric DI audio
    wav, sr = sf.read(project_root / "data/egdb/audio_DI/100.wav", dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav_25k6 = librosa.resample(wav, orig_sr=sr, target_sr=hcqt_cfg.sample_rate)[:BROWSER_WINDOW_SAMPLES].astype(np.float32)
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX)
    wav_22k = librosa.resample(wav_25k6, orig_sr=hcqt_cfg.sample_rate, target_sr=22_050).astype(np.float32)
    bp_raw = bp_ext.extract_from_array(wav_22k, duration_sec=2.0)
    idx = np.linspace(0, len(bp_raw) - 1, BROWSER_FRAMES)
    bp_feat = np.vstack([np.interp(idx, np.arange(len(bp_raw)), bp_raw[:, c]) for c in range(bp_raw.shape[1])]).T.astype(np.float32)
    ref_hcqt = compute_hcqt(wav_25k6, hcqt_cfg)[:BROWSER_FRAMES]

    with torch.no_grad():
        ref_out = v3_model(
            torch.from_numpy(ref_hcqt).unsqueeze(0),
            torch.from_numpy(bp_feat).unsqueeze(0),
        )

    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    ort_frame, ort_onset, ort_offset, ort_pitch = sess.run(
        None,
        {"wav_25k6": wav_25k6[None, :], "bp_features": bp_feat[None, :]},
    )
    ms = (time.perf_counter() - t0) * 1000
    f_corr = np.corrcoef(ref_out.frame_logits.numpy().ravel(), ort_frame.ravel())[0, 1]
    p_corr = np.corrcoef(ref_out.pitch_logits.numpy().ravel(), ort_pitch.ravel())[0, 1]
    print(f"INT8 ONNX verification: {ms:.1f} ms CPU · frame_logits corr={f_corr:.4f} · pitch_logits corr={p_corr:.4f}")


if __name__ == "__main__":
    main()
