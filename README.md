# guitar-ml

Audio-to-guitar-tablature transcription built in progressive, composable stages:

```text
Audio (WAV/FLAC / Live CoreAudio)
  ├─► v9 (50 Hz, 15.95M, 14.7ms MPS): HCQT + Causal ΔHCQT + 20ms Log-Mel + BasicPitch
  │      -> 4x Harmonic-Axial Blocks (-12,-7,0,+7,+12,+19,+24 + Freq Attn + 4.82s Dilated Temporal)
  │      -> 6-Layer RoPE Conformer (Dual-Mode 200ms Causal / Full) + ToneFiLM + Factorized Pitch-Routed Head
  ├─► v8 (50 Hz, 12.97M): Log-HCQT + 20ms Log-Mel + BasicPitch -> 48-Semitone Freq-BiGRU -> RoPE Conformer
  ├─► v6-C (50 Hz, 6.72M): Dual-Res HCQT ResNet + 20ms Log-Mel + BasicPitch -> Conformer
  └─► Decoding: StatefulBeamFretboardTracker (44.8ms MPS for full v9+v8+v6-C 3-model ensemble!)
```

## Latest Multi-Guitar Benchmarks (v9 / v8 / v6-C across 4 Held-Out Domains)

Trained across **GuitarSet** (steel acoustic), **EGDB** (clean DI + amp + physical cabinet IR), **IDMT-SMT-Guitar**, **GAPS** (209 mic'd nylon classical tracks: 173 Standard-E + 36 Drop-D), **Guitar-TECHS** (312 multi-mic electric DI/amp/room tracks), and **SynthTab**.

| Model | 2s MPS Latency | **4-Split Core Avg** (Frame Tab / MP) | **Note50 Avg** (Tab / Pitch) | **GAPS Nylon (8)** | **EGSet12 Elec (12)** | **EGDB DI (40)** | **GuitarSet (60)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v9+v8+v6-C` Ensemble + Beam** | `44.8 ms` | **`0.7832 / 0.8331`** | **`0.8056 / 0.8689`** | `0.664 / 0.750` *(N: `0.726 / 0.818`)* | **`0.806 / 0.878`** *(N: `0.775 / 0.892`)* | `0.772 / 0.805` *(N: `0.833 / 0.869`)* | **`0.891 / 0.899`** *(N: `0.888 / 0.898`)* |
| **`v9` 2D Harmonic-Axial + Beam** | `14.7 ms` | **`0.7721 / 0.8292`** | `0.7747 / 0.8436` | `0.652 / 0.750` | `0.800 / 0.873` | `0.756 / 0.801` | `0.882 / 0.892` |
| **`v9` Solo (Causal 200ms)** | `14.7 ms` | `0.7652 / 0.8277` | `0.7493 / 0.8148` | `0.641 / 0.746` | `0.787 / 0.872` | `0.755 / 0.802` | `0.877 / 0.891` |
| **`v8` Hybrid Semitone-Axial** | `~30 ms` | `0.7584 / 0.8076` | `0.7426 / 0.7995` | `0.627 / 0.699` | `0.777 / 0.852` | `0.754 / 0.791` | `0.875 / 0.889` |
| **`v6-C` Dual-Res Semi-Sup** | `~19 ms` | `0.7477 / 0.8107` | — | `0.615 / 0.710` | `0.744 / 0.842` | `0.768 / 0.803` | `0.864 / 0.888` |
| *`YourMT3+` (46M offline baseline)* | *`254 ms` enc* | *pitch only* | *pitch only* | *`— / 0.581` (N: `0.698`)* | *`— / 0.606` (N: `0.603`)* | — | — |

## Earlier v3 & v2 Benchmark Results (50 Hz Models)

| Model | EGDB Clean DI *(40 held-out raw DI)* | EGSet12 *(unseen Telecaster)* | GuitarSet Acoustic *(p05)* |
| :--- | :---: | :---: | :---: |
| **`v4 Decoupled (60% BP + 40% v3 → FretboardTracker)`** | Frame `0.760` · Note `0.777` · TDR `0.960` | **Frame `0.694` · Note `0.628` · MP `0.813`** | Frame `0.856` · Note `0.799` · TDR `0.975` |
| **`v4 8K-Song GuitarPro Stage2 + 60BP/40v3`** | Frame `0.755` · Note `0.760` · TDR `0.958` | Frame `0.685` · Note `0.623` · **Note Pitch `0.764`** | Frame `0.853` · Note `0.787` · TDR `0.975` |
| **`v4 Trained Stage1 → Stage2 (audio-only)`** | Frame `0.762` · **Note `0.789` (Pitch `0.817`)** | Frame `0.651` *(causal)* · Note Pitch `0.736` | Frame `0.866` · Note `0.822` *(Pitch `0.841`)* |
| **`v3 Factorized + Offsets`** | Frame `0.765` · Note `0.788` · TDR `0.969` | Frame `0.664` · Note `0.610` · **TDR `0.895`** | **Frame `0.871` · Note `0.827`** · TDR `0.985` |
| **`v2 + Event Cross-Attention + Ergonomic`** | **Frame `0.771`** · TDR **`0.974`** | Frame `0.637` · TDR `0.878` | Frame `0.870` · TDR `0.987` |
| **`v2 + Ergonomic Viterbi`** | Frame `0.768` · Note **`0.791`** · TDR `0.972` | Frame `0.649` · Note `0.578` · TDR `0.884` | Frame `0.870` · Note `0.822` · TDR `0.987` |
| `v2 HCQT ResNet-Conformer + BP (Raw 50 Hz)` | Frame `0.763` · TDR `0.971` | Frame `0.650` · TDR `0.889` | Frame `0.864` · TDR `0.987` |
| `v1 CQT + BasicPitch (25 Hz)` | Frame `0.700` · TDR `0.919` | Frame `0.641` · TDR `0.865` | Frame `0.837` · TDR `0.974` |
| `v1 Tri-Stream (CQT+BP+SS, 25 Hz)` | MP `0.752` · Tab `0.719` · TDR `0.971` | MP `0.695` · Tab `0.527` · TDR `0.792` | MP `0.868` · Tab `0.825` · TDR `0.965` |
| `v1 Hybrid (CQT + SpectroStream, 25 Hz)` | MP `0.759` · Tab `0.721` · TDR `0.962` | MP `0.646` · Tab `0.480` · TDR `0.774` | MP `0.863` · Tab `0.829` · TDR `0.971` |

### v2 Polyphony Breakdown (EGDB Clean DI Held-Out)

| Activity Slice | Multipitch F1 | Tab F1 | TDR |
| :--- | :---: | :---: | :---: |
| Big chords (4+ strings) | `0.894` | `0.883` | `0.989` |
| Full chords (3+ strings) | `0.895` | `0.872` | `0.978` |
| Polyphonic (2+ strings) | `0.883` | `0.852` | `0.970` |
| Single-note frames (1 string) | `0.730` | `0.705` | `0.975` |

## v1 Benchmark Results (GuitarSet Pickup Mix, Unseen Guitarist `05`)

| Model | Params | Multipitch F1 | Tab F1 | TDR |
| :--- | :---: | :---: | :---: | :---: |
| Basic Pitch ONNX (raw, standalone @ thr=0.4) | 230 KB | `0.828` | — | — |
| SpectroStream (64 RVQ) + Transformer Encoder | 597K | `0.815` | `0.782` | `0.978` |
| CQT-CNN + Transformer Encoder | 750K | `0.871` | `0.841` | `0.977` |
| **CQT-CNN + BasicPitch ONNX + Multipitch BCE** | 813K | **`0.884`** | `0.845` | `0.970` |
| Hybrid (CQT-CNN + SpectroStream) + Transformer Encoder | 834K | `0.880` | `0.852` | `0.978` |
| **Tri-Stream (CQT + BasicPitch + SpectroStream) + MP BCE** | 846K | `0.882` | **`0.854`** | **`0.981`** |
| **Stage 3 Hybrid + Cross-Attention Decoder *(Encoder Aux Head)*** | 1.46M | — | **`0.857`** | — |
| Stage 3 Hybrid + Cross-Attention Decoder *(Autoregressive Greedy)* | 1.46M | `0.752` | `0.734` | `0.978` |

## Multi-Domain Retrain Results (`GuitarSet + EGDB Clean DI ×2 + IDMT Electric`)

| Model | EGDB Clean DI *(40 held-out raw DI)* | EGSet12 *(unseen Telecaster)* | GuitarSet Acoustic *(p05)* |
| :--- | :---: | :---: | :---: |
| **`CQT + BasicPitch`** | MP **`0.776`** · Tab `0.700` · TDR `0.919` | **MP `0.767` · Tab `0.641` · TDR `0.865`** | **MP `0.870` · Tab `0.837` · TDR `0.974`** |
| **`Tri-Stream (CQT+BP+SS)`** | MP `0.752` · Tab `0.719` · **TDR `0.971`** | MP `0.695` · Tab `0.527` · TDR `0.792` | MP `0.868` · Tab `0.825` · TDR `0.965` |
| **`Hybrid (CQT + SpectroStream)`** | MP `0.759` · **Tab `0.721`** · TDR `0.962` | MP `0.646` · Tab `0.480` · TDR `0.774` | MP `0.863` · Tab `0.829` · TDR `0.971` |

## Quick Start

```bash
# Run unit tests
.venv/bin/pytest -v

# Launch the Live Chord & Fretboard Preview Web UI (demo tracks + live DI audio interface)
.venv/bin/python scripts/live_chord_ui.py --port 8765

# Train v2 50 Hz HCQT ResNet-Conformer (recommended)
.venv/bin/python scripts/train_v2_hcqt_conformer.py --epochs 16

# Train Event-Level Cross-Attention refinement head atop frozen v2
.venv/bin/python scripts/train_event_cross_attention.py --epochs 6

# Train v1 models
.venv/bin/python scripts/train_baseline.py --epochs 15
.venv/bin/python scripts/train_spectrostream.py --epochs 15
.venv/bin/python scripts/train_hybrid.py --epochs 15
.venv/bin/python scripts/train_stage3_cross_attention.py --frontend hybrid \
  --init-from checkpoints/baseline_hybrid.pt --epochs 15

# Transcribe any clean DI guitar WAV/FLAC to ASCII tabs
.venv/bin/python scripts/transcribe_wav.py path/to/your_riff.wav \
  --mode hybrid --checkpoint checkpoints/baseline_hybrid.pt
```

## License

MIT License — see [LICENSE](LICENSE). Code and released model checkpoints are licensed under MIT; third-party training datasets retain their respective licenses.
