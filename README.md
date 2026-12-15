# guitar-ml

Audio-to-guitar-tablature transcription built in progressive, composable stages:

```text
Audio (WAV/FLAC)
  └─► AudioFrontEnd (25 Hz frame embeddings [B, T, D])
        ├── CqtCnnFrontEnd               (CQT spectrogram + 2D CNN)
        ├── PrecomputedEmbeddingFrontEnd (SpectroStream 25 Hz continuous latents)
        └── HybridFrontEnd               (CQT-CNN + SpectroStream fusion)
  └─► GuitarTransformerEncoder           (self-attention over multi-second context)
        ├── FrameTabHead                 (Stage 2: 6 strings × 21 fret classes per frame)
        └── CrossAttentionTabDecoder     (Stage 3: autoregressive symbolic tab tokens)
```

## Benchmark Results (GuitarSet Pickup Mix, Unseen Guitarist `05`)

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

# Train individual models
.venv/bin/python scripts/train_baseline.py --epochs 15
.venv/bin/python scripts/train_spectrostream.py --epochs 15
.venv/bin/python scripts/train_hybrid.py --epochs 15
.venv/bin/python scripts/train_stage3_cross_attention.py --frontend hybrid \
  --init-from checkpoints/baseline_hybrid.pt --epochs 15

# Transcribe any clean DI guitar WAV/FLAC to ASCII tabs
.venv/bin/python scripts/transcribe_wav.py path/to/your_riff.wav \
  --mode hybrid --checkpoint checkpoints/baseline_hybrid.pt
```
