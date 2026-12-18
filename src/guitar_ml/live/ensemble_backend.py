"""Desktop-GPU v9 Harmonic-Axial (+ v8 + v6-C) Ensemble & Beam Tracker backend for live/offline inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from guitar_ml.config import NUM_STRINGS
from guitar_ml.data.basic_pitch import BASIC_PITCH_FEATURE_DIM, GUITAR_NUM_PITCHES
from guitar_ml.data.hcqt import HcqtConfig
from guitar_ml.data.logmel import LogMelConfig
from guitar_ml.decoding.beam_tracker import BeamTrackerConfig, StatefulBeamFretboardTracker
from guitar_ml.models.conformer import ConformerConfig
from guitar_ml.models.v6_multires import DualResGuitarTranscriber
from guitar_ml.models.v7_conformer import V7ConformerConfig
from guitar_ml.models.v8_hybrid import V8HybridSemitoneTranscriber
from guitar_ml.models.v9_axial import V9AxialHarmonicTranscriber

DEFAULT_V9_CHECKPOINT = Path("checkpoints/v9_axial_harmonic.pt")
DEFAULT_V8_CHECKPOINT = Path("checkpoints/v8_hybrid_semitone.pt")
DEFAULT_V6C_CHECKPOINT = Path("checkpoints/v6c_dualres_semisup.pt")

WINNING_BEAM_CONFIG = BeamTrackerConfig(
    same_fret_hold_bonus=0.50,
    pitch_logit_weight=0.35,
    silent_logit_bias=-0.20,
    offset_threshold=0.70,
)


@dataclass(frozen=True)
class EnsembleLogits:
    """Blended raw logits `[T, ...]` ready for beam fretboard decoding."""

    frame_logits: np.ndarray
    onset_logits: np.ndarray
    offset_logits: np.ndarray
    pitch_logits: np.ndarray


def _load_v9(path: Path, device: torch.device) -> tuple[nn.Module, HcqtConfig, LogMelConfig] | None:
    if not path.exists():
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    hcfg = HcqtConfig(**ck["hcqt_config"])
    mcfg = LogMelConfig(**ck["logmel_config"])
    ccfg = V7ConformerConfig(**ck["conformer_config"])
    model = V9AxialHarmonicTranscriber(
        hcfg, mcfg, ccfg, BASIC_PITCH_FEATURE_DIM, axial_dim=int(ck.get("axial_dim", 64))
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, hcfg, mcfg


def _load_v8(path: Path, device: torch.device) -> nn.Module | None:
    if not path.exists():
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = V8HybridSemitoneTranscriber(
        HcqtConfig(**ck["hcqt_config"]),
        LogMelConfig(**ck["logmel_config"]),
        V7ConformerConfig(**ck["conformer_config"]),
        BASIC_PITCH_FEATURE_DIM,
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def _load_v6c(path: Path, device: torch.device) -> nn.Module | None:
    if not path.exists():
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = DualResGuitarTranscriber(
        HcqtConfig(**ck["hcqt_config"]),
        ConformerConfig(**ck["conformer_config"]),
        BASIC_PITCH_FEATURE_DIM,
        tuple(ck["resnet_channels"]),
        LogMelConfig(**ck["logmel_config"]),
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _infer_single_model(
    model: nn.Module,
    hcqt: np.ndarray,
    bp: np.ndarray,
    logmel: np.ndarray,
    device: torch.device,
    causal_chunked: bool,
    supports_causal: bool,
    window: int,
) -> EnsembleLogits:
    """Overlap-add inference for full tracks, or single-shot pass for live `<= window` buffers."""
    total = len(hcqt)
    if total <= window:
        h_t = torch.from_numpy(hcqt.astype(np.float32, copy=False)).unsqueeze(0).to(device)
        b_t = torch.from_numpy(bp.astype(np.float32, copy=False)).unsqueeze(0).to(device)
        m_t = torch.from_numpy(logmel.astype(np.float32, copy=False)).unsqueeze(0).to(device)
        out = model(h_t, b_t, m_t, causal_chunked=causal_chunked) if supports_causal else model(h_t, b_t, m_t)
        return EnsembleLogits(
            out.frame_logits[0].cpu().numpy(),
            out.onset_logits[0].cpu().numpy(),
            out.offset_logits[0].cpu().numpy(),
            out.pitch_logits[0].cpu().numpy(),
        )

    stride = window // 2
    f_sum = np.zeros((total, NUM_STRINGS, 21), dtype=np.float32)
    on_sum = np.zeros((total, NUM_STRINGS), dtype=np.float32)
    off_sum = np.zeros((total, NUM_STRINGS), dtype=np.float32)
    p_sum = np.zeros((total, GUITAR_NUM_PITCHES), dtype=np.float32)
    counts = np.zeros((total, 1), dtype=np.float32)

    starts = list(range(0, max(1, total - window + 1), stride))
    if starts[-1] + window < total:
        starts.append(max(0, total - window))

    for s in starts:
        e = min(total, s + window)
        length = e - s
        h_t = torch.from_numpy(hcqt[s:e].astype(np.float32, copy=False)).unsqueeze(0).to(device)
        b_t = torch.from_numpy(bp[s:e].astype(np.float32, copy=False)).unsqueeze(0).to(device)
        m_t = torch.from_numpy(logmel[s:e].astype(np.float32, copy=False)).unsqueeze(0).to(device)
        out = model(h_t, b_t, m_t, causal_chunked=causal_chunked) if supports_causal else model(h_t, b_t, m_t)
        ramp = np.linspace(0.5, 1.0, length // 2, dtype=np.float32)
        w = np.concatenate([ramp, np.ones(length - 2 * len(ramp), dtype=np.float32), ramp[::-1]])
        f_sum[s:e] += out.frame_logits[0].cpu().numpy() * w[:, None, None]
        on_sum[s:e] += out.onset_logits[0].cpu().numpy() * w[:, None]
        off_sum[s:e] += out.offset_logits[0].cpu().numpy() * w[:, None]
        p_sum[s:e] += out.pitch_logits[0].cpu().numpy() * w[:, None]
        counts[s:e] += w[:, None]

    counts = np.maximum(counts, 1e-6)
    return EnsembleLogits(f_sum / counts[:, :, None], on_sum / counts, off_sum / counts, p_sum / counts)


class V9DesktopEnsembleBackend:
    """Runs v9 solo or the v9+v8+v6-C desktop-GPU ensemble with StatefulBeamFretboardTracker."""

    def __init__(
        self,
        v9_model: nn.Module,
        mel_cfg: LogMelConfig,
        device: torch.device,
        v8_model: nn.Module | None = None,
        v6c_model: nn.Module | None = None,
        beam_cfg: BeamTrackerConfig = WINNING_BEAM_CONFIG,
    ) -> None:
        self._v9 = v9_model
        self._v8 = v8_model
        self._v6c = v6c_model
        self._mel_cfg = mel_cfg
        self._device = device
        self._beam_cfg = beam_cfg

    @classmethod
    def try_load(
        cls,
        project_root: Path,
        device: torch.device,
        v9_path: Path = DEFAULT_V9_CHECKPOINT,
        v8_path: Path = DEFAULT_V8_CHECKPOINT,
        v6c_path: Path = DEFAULT_V6C_CHECKPOINT,
    ) -> V9DesktopEnsembleBackend | None:
        """Load v9 (required) plus optional v8 and v6-C checkpoints if present on disk."""
        loaded_v9 = _load_v9(project_root / v9_path, device)
        if loaded_v9 is None:
            return None
        v9_model, _, mel_cfg = loaded_v9
        v8_model = _load_v8(project_root / v8_path, device)
        v6c_model = _load_v6c(project_root / v6c_path, device)
        return cls(v9_model, mel_cfg, device, v8_model=v8_model, v6c_model=v6c_model)

    @property
    def mel_config(self) -> LogMelConfig:
        return self._mel_cfg

    @property
    def has_full_ensemble(self) -> bool:
        return self._v8 is not None or self._v6c is not None

    def predict_logits(
        self,
        hcqt: np.ndarray,
        bp: np.ndarray,
        logmel: np.ndarray,
        causal_chunked: bool = False,
        use_ensemble: bool = True,
    ) -> EnsembleLogits:
        """Predict blended frame/onset/offset/pitch logits from v9 (+ v8 + v6-C if enabled)."""
        items: list[tuple[float, EnsembleLogits]] = [
            (0.50, _infer_single_model(self._v9, hcqt, bp, logmel, self._device, causal_chunked, True, 250))
        ]
        if use_ensemble and self._v8 is not None:
            items.append(
                (0.25, _infer_single_model(self._v8, hcqt, bp, logmel, self._device, causal_chunked, True, 200))
            )
        if use_ensemble and self._v6c is not None:
            items.append(
                (0.25, _infer_single_model(self._v6c, hcqt, bp, logmel, self._device, False, False, 200))
            )

        tot_w = sum(w for w, _ in items)
        fl = sum((w / tot_w) * x.frame_logits for w, x in items)
        on = sum((w / tot_w) * x.onset_logits for w, x in items)
        off = sum((w / tot_w) * x.offset_logits for w, x in items)
        pl = sum((w / tot_w) * x.pitch_logits for w, x in items)
        return EnsembleLogits(fl, on, off, pl)

    def decode_beam(self, logits: EnsembleLogits) -> np.ndarray:
        """Decode logits via StatefulBeamFretboardTracker into `[T, 6]` fret indices."""
        tracker = StatefulBeamFretboardTracker(self._beam_cfg)
        return tracker.decode_sequence(
            logits.frame_logits, logits.onset_logits, logits.offset_logits, logits.pitch_logits
        )
