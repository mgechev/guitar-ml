"""Generate & cache high-gain rock/metal + high-fret training & held-out validation tracks for v10.

Zero leakage guarantee:
  - Train distorted + high-fret tracks use ONLY EGDB train DI (199) + Guitar-TECHS DI (120)
    with Celestion & Eminence cabinet IRs.
  - Held-out distorted validation split uses ONLY EGDB val DI (40) with the UNSEEN Mesa cabinet IR.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from tqdm import tqdm

from guitar_ml.data.basic_pitch import BasicPitchExtractor, DEFAULT_BASIC_PITCH_ONNX
from guitar_ml.data.dataset import _load_track_notes
from guitar_ml.data.egdb import discover_egdb_tracks
from guitar_ml.data.features import load_mono_audio
from guitar_ml.data.guitartechs import discover_guitartechs_tracks, parse_guitartechs_midi
from guitar_ml.data.hcqt import HcqtConfig, compute_hcqt
from guitar_ml.data.logmel import LogMelConfig, compute_logmel
from guitar_ml.data.rock_augment import (
    RockAmpConfig,
    apply_rock_amp_and_cab,
    load_cabinet_ir,
    max_active_fret,
    shift_audio_and_targets_up,
)
from guitar_ml.data.targets import notes_to_onset_frames, notes_to_tab_frames

IR_DIR = Path("/Users/mgechev/Projects/guitarist.tools/public/nam/irs")


def _align_bp(bp_raw: np.ndarray, target_frames: int) -> np.ndarray:
    if len(bp_raw) == target_frames:
        return bp_raw.astype(np.float32, copy=False)
    if len(bp_raw) == 0:
        return np.zeros((target_frames, 98), dtype=np.float32)
    src_x = np.arange(len(bp_raw), dtype=np.float32)
    dst_x = np.linspace(0.0, float(len(bp_raw) - 1), target_frames, dtype=np.float32)
    out = np.empty((target_frames, bp_raw.shape[1]), dtype=np.float32)
    for col in range(bp_raw.shape[1]):
        out[:, col] = np.interp(dst_x, src_x, bp_raw[:, col])
    return out


def _cache_rendered_track(
    cache_id: str,
    audio_25k6: np.ndarray,
    targets: np.ndarray,
    onsets: np.ndarray,
    hcqt_cfg: HcqtConfig,
    mel_cfg: LogMelConfig,
    bp_ext: BasicPitchExtractor,
    hcqt_dir: Path,
    mel_dir: Path,
) -> None:
    npz_path = hcqt_dir / f"{cache_id}.npz"
    mel_path = mel_dir / f"{cache_id}.npy"
    if npz_path.exists() and mel_path.exists():
        return

    hcqt = compute_hcqt(audio_25k6, hcqt_cfg)
    mel = compute_logmel(audio_25k6, mel_cfg)
    mono_22k = resample_poly(audio_25k6, up=441, down=512).astype(np.float32)
    bp_raw = bp_ext.extract_from_array(mono_22k, duration_sec=len(audio_25k6) / hcqt_cfg.sample_rate)

    n = min(len(hcqt), len(mel), len(targets))
    hcqt = hcqt[:n].astype(np.float16)
    mel = mel[:n].astype(np.float16)
    bp = _align_bp(bp_raw, n).astype(np.float16)
    t_arr = targets[:n].astype(np.int64)
    o_arr = onsets[:n].astype(np.float32)

    np.savez_compressed(npz_path, hcqt=hcqt, basic_pitch=bp, targets=t_arr, onsets=o_arr)
    np.save(mel_path, mel)


def main() -> None:
    hcqt_cfg, mel_cfg = HcqtConfig(), LogMelConfig()
    hcqt_dir, mel_dir = Path("data/cache_hcqt_50hz"), Path("data/cache_logmel_50hz")
    hcqt_dir.mkdir(parents=True, exist_ok=True)
    mel_dir.mkdir(parents=True, exist_ok=True)
    bp_ext = BasicPitchExtractor(DEFAULT_BASIC_PITCH_ONNX, target_fps=50.0)
    rng = np.random.default_rng(2026)

    train_irs = [
        ("cel", load_cabinet_ir(IR_DIR / "celestion.wav", hcqt_cfg.sample_rate)),
        ("emi", load_cabinet_ir(IR_DIR / "eminence.wav", hcqt_cfg.sample_rate)),
    ]
    val_ir = load_cabinet_ir(IR_DIR / "mesa.wav", hcqt_cfg.sample_rate)

    egdb_di = discover_egdb_tracks(Path("data/egdb"), audio_subdir="audio_DI")
    egdb_train = [r for r in egdb_di if r.player_id == "egdb_train"]
    egdb_val = [r for r in egdb_di if r.player_id == "egdb_val"]
    gtechs_di = list(discover_guitartechs_tracks(Path("data/guitartechs"), perspectives=("di",)))[:120]

    train_ids: list[str] = []
    highfret_ids: list[str] = []
    val_ids: list[str] = []

    print(f"1/3 Caching {len(egdb_train)} EGDB train high-gain + high-fret tracks (Celestion/Eminence IRs)...", flush=True)
    for idx, rec in enumerate(tqdm(egdb_train, desc="EGDB Train Distorted")):
        ir_name, ir = train_irs[idx % len(train_irs)]
        cid = f"v10_dist_egdb_{rec.audio_path.stem}_{ir_name}"
        need_dist = not (hcqt_dir / f"{cid}.npz").exists() or not (mel_dir / f"{cid}.npy").exists()
        mono = load_mono_audio(rec.audio_path, hcqt_cfg.sample_rate) if need_dist else None
        # Check existing cached targets or compute
        if need_dist:
            assert mono is not None
            n_frames = compute_hcqt(mono, hcqt_cfg).shape[0]
            notes = _load_track_notes(rec.annotation_path)
            targets = notes_to_tab_frames(notes, n_frames, hcqt_cfg.frame_rate_hz)
            onsets = notes_to_onset_frames(notes, n_frames, hcqt_cfg.frame_rate_hz)
            gain = float(rng.uniform(7.0, 22.0))
            bleed = float(rng.uniform(-34.0, -24.0)) if (idx % 2 == 0) else -80.0
            cfg = RockAmpConfig(pre_gain=gain, asymmetry=float(rng.uniform(0.10, 0.26)), lpf_hz=float(rng.uniform(4500.0, 6500.0)), bleed_db=bleed)
            dist = apply_rock_amp_and_cab(mono, hcqt_cfg.sample_rate, ir, cfg, rng)
            _cache_rendered_track(cid, dist, targets, onsets, hcqt_cfg, mel_cfg, bp_ext, hcqt_dir, mel_dir)
        else:
            z = np.load(hcqt_dir / f"{cid}.npz")
            targets, onsets = z["targets"], z["onsets"]
        train_ids.append(cid)

        # High-fret variant (+5 or +7 semitones, or +12 when max_fret <= 7) -> unlocks frets 7..19!
        hi = max_active_fret(targets)
        shift = 12 if (0 <= hi <= 7 and idx % 3 == 0) else (7 if 0 <= hi <= 12 else (5 if 0 <= hi <= 14 else 0))
        if shift > 0:
            cid_hf = f"v10_hf{shift}_egdb_{rec.audio_path.stem}_{ir_name}"
            if not (hcqt_dir / f"{cid_hf}.npz").exists() or not (mel_dir / f"{cid_hf}.npy").exists():
                if mono is None:
                    mono = load_mono_audio(rec.audio_path, hcqt_cfg.sample_rate)
                s_aud, s_targ = shift_audio_and_targets_up(mono, hcqt_cfg.sample_rate, targets, shift)
                ir2 = train_irs[(idx + 1) % len(train_irs)][1]
                cfg2 = RockAmpConfig(pre_gain=float(rng.uniform(8.0, 20.0)), bleed_db=-28.0 if (idx % 2 == 1) else -80.0)
                s_dist = apply_rock_amp_and_cab(s_aud, hcqt_cfg.sample_rate, ir2, cfg2, rng)
                _cache_rendered_track(cid_hf, s_dist, s_targ, onsets, hcqt_cfg, mel_cfg, bp_ext, hcqt_dir, mel_dir)
            highfret_ids.append(cid_hf)

    print(f"2/3 Caching {len(gtechs_di)} Guitar-TECHS DI high-gain tracks...", flush=True)
    for idx, rec in enumerate(tqdm(gtechs_di, desc="Guitar-TECHS Distorted")):
        ir_name, ir = train_irs[idx % len(train_irs)]
        cid = f"v10_dist_{rec.track_id}_{ir_name}"
        if not (hcqt_dir / f"{cid}.npz").exists() or not (mel_dir / f"{cid}.npy").exists():
            mono = load_mono_audio(rec.audio_path, hcqt_cfg.sample_rate)
            n_frames = compute_hcqt(mono, hcqt_cfg).shape[0]
            notes = parse_guitartechs_midi(rec.midi_path)
            targets = notes_to_tab_frames(notes, n_frames, hcqt_cfg.frame_rate_hz)
            onsets = notes_to_onset_frames(notes, n_frames, hcqt_cfg.frame_rate_hz)
            cfg = RockAmpConfig(pre_gain=float(rng.uniform(9.0, 24.0)), bleed_db=float(rng.uniform(-32.0, -24.0)) if idx % 2 == 0 else -80.0)
            dist = apply_rock_amp_and_cab(mono, hcqt_cfg.sample_rate, ir, cfg, rng)
            _cache_rendered_track(cid, dist, targets, onsets, hcqt_cfg, mel_cfg, bp_ext, hcqt_dir, mel_dir)
        train_ids.append(cid)

    print(f"3/3 Caching {len(egdb_val)} HELD-OUT EGDB val high-gain tracks (UNSEEN Mesa IR)...", flush=True)
    for idx, rec in enumerate(tqdm(egdb_val, desc="EGDB Val Mesa High-Gain")):
        cid = f"v10_val_mesa_{rec.audio_path.stem}"
        if not (hcqt_dir / f"{cid}.npz").exists() or not (mel_dir / f"{cid}.npy").exists():
            mono = load_mono_audio(rec.audio_path, hcqt_cfg.sample_rate)
            n_frames = compute_hcqt(mono, hcqt_cfg).shape[0]
            notes = _load_track_notes(rec.annotation_path)
            targets = notes_to_tab_frames(notes, n_frames, hcqt_cfg.frame_rate_hz)
            onsets = notes_to_onset_frames(notes, n_frames, hcqt_cfg.frame_rate_hz)
            cfg = RockAmpConfig(pre_gain=14.0, asymmetry=0.18, lpf_hz=5200.0, bleed_db=-28.0)
            dist = apply_rock_amp_and_cab(mono, hcqt_cfg.sample_rate, val_ir, cfg, rng)
            _cache_rendered_track(cid, dist, targets, onsets, hcqt_cfg, mel_cfg, bp_ext, hcqt_dir, mel_dir)
        val_ids.append(cid)

    manifest = {
        "train_distorted": train_ids,
        "train_highfret": highfret_ids,
        "val_mesa_highgain": val_ids,
    }
    manifest_path = hcqt_dir / "v10_rock_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"Done! Cached v10 rock/metal manifest -> {manifest_path} "
        f"(train_dist={len(train_ids)}, train_highfret={len(highfret_ids)}, val_mesa={len(val_ids)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
