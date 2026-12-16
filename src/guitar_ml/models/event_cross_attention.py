"""Causal event-level Cross-Attention Decoder refining v2 Conformer logits from past chords."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from guitar_ml.config import NUM_FRET_CLASSES, NUM_STRINGS, SILENT_CLASS

MASK_HISTORY_CLASS: int = NUM_FRET_CLASSES  # Extra vocab entry for dropped/missing history


@dataclass(frozen=True)
class EventCrossAttentionConfig:
    """Hyperparameters for the onset-triggered causal Cross-Attention refinement head."""

    d_model: int = 192
    num_heads: int = 6
    num_layers: int = 2
    dim_feedforward: int = 384
    dropout: float = 0.15
    onset_threshold: float = 0.30
    min_event_gap: int = 3  # 60 ms debounce at 50 Hz
    max_event_span: int = 15  # 300 ms max span between events
    history_dropout: float = 0.50


def detect_event_boundaries(
    onset_probs: Tensor,
    onset_threshold: float = 0.30,
    min_event_gap: int = 3,
    max_event_span: int = 15,
) -> list[int]:
    """Detect sorted event start frame indices from [T, 6] onset probabilities."""
    num_frames = int(onset_probs.size(0))
    if num_frames == 0:
        return []
    peak_onset = onset_probs.max(dim=-1).values.detach().cpu().tolist()
    return _boundaries_from_peaks(peak_onset, onset_threshold, min_event_gap, max_event_span)


def _boundaries_from_peaks(
    peak_onset: list[float],
    onset_threshold: float,
    min_event_gap: int,
    max_event_span: int,
) -> list[int]:
    starts: list[int] = [0]
    last = 0
    for t in range(1, len(peak_onset)):
        gap = t - last
        if (peak_onset[t] >= onset_threshold and gap >= min_event_gap) or gap >= max_event_span:
            starts.append(t)
            last = t
    return starts


def build_event_spans(starts: list[int], num_frames: int) -> list[tuple[int, int]]:
    """Convert sorted event start indices into [start, end) frame spans covering 0..num_frames."""
    if not starts:
        return []
    spans: list[tuple[int, int]] = []
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else num_frames
        spans.append((start, end))
    return spans


def pool_event_audio_queries(
    encoded: Tensor,
    spans: list[tuple[int, int]],
) -> Tensor:
    """Mean-pool [T, D] Conformer features over each event's attack frames -> [K, D]."""
    pooled = [encoded[s : min(e, s + 4)].mean(dim=0) for s, e in spans]
    return torch.stack(pooled, dim=0)


def extract_event_targets(
    targets: Tensor,
    spans: list[tuple[int, int]],
) -> Tensor:
    """Extract representative [K, 6] ground-truth frets at each event's onset window."""
    # Pick the frame with most active notes in the first 4 frames of each event.
    event_frets: list[Tensor] = []
    for start, end in spans:
        window = targets[start : min(end, start + 4)]
        active_counts = (window != SILENT_CLASS).sum(dim=-1)
        best_offset = int(torch.argmax(active_counts).item())
        event_frets.append(window[best_offset])
    return torch.stack(event_frets, dim=0)


class _VoicingHistoryEmbedder(nn.Module):
    """Embeds a 6-string fret voicing [B, K, 6] into a [B, K, d_model] query representation."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self._per_string = nn.ModuleList(
            [nn.Embedding(NUM_FRET_CLASSES + 1, d_model // 2) for _ in range(NUM_STRINGS)]
        )
        self._proj = nn.Sequential(
            nn.Linear((d_model // 2) * NUM_STRINGS, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, frets: Tensor) -> Tensor:
        parts = [emb(frets[:, :, s]) for s, emb in enumerate(self._per_string)]
        return self._proj(torch.cat(parts, dim=-1))


class EventCrossAttentionHead(nn.Module):
    """Causal Event-Level Cross-Attention Decoder conditioning current frets on past chords."""

    def __init__(self, config: EventCrossAttentionConfig) -> None:
        super().__init__()
        self.config = config
        self._history_emb = _VoicingHistoryEmbedder(config.d_model)
        self._query_fuse = nn.Sequential(
            nn.Linear(config.d_model * 2, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.GELU(),
        )
        layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self._decoder = nn.TransformerDecoder(layer, num_layers=config.num_layers)
        self._delta_out = nn.Linear(config.d_model, NUM_STRINGS * NUM_FRET_CLASSES)
        # Zero-init residual output so training starts cleanly at the v2 baseline.
        nn.init.zeros_(self._delta_out.weight)
        nn.init.zeros_(self._delta_out.bias)

    def _causal_mask(self, num_events: int, device: torch.device) -> Tensor:
        return nn.Transformer.generate_square_subsequent_mask(
            num_events, device=device, dtype=torch.bool
        )

    def decode_events(
        self,
        memory: Tensor,
        event_audio: Tensor,
        prev_frets: Tensor,
        tgt_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Run causal cross-attention from [B, K, D] event queries into [B, T, D] audio."""
        hist_emb = self._history_emb(prev_frets)
        queries = self._query_fuse(torch.cat([event_audio, hist_emb], dim=-1))
        mask = self._causal_mask(queries.size(1), queries.device)
        decoded = self._decoder(
            tgt=queries,
            memory=memory,
            tgt_mask=mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        bsz, num_events, _ = decoded.shape
        return self._delta_out(decoded).view(bsz, num_events, NUM_STRINGS, NUM_FRET_CLASSES)

    def forward_teacher_forced(
        self,
        encoded: Tensor,
        base_frame_logits: Tensor,
        onset_logits: Tensor,
        targets: Tensor,
    ) -> Tensor:
        """Batched teacher-forced training pass with 50% history dropout and single CPU sync."""
        batch_size, num_frames, d_model = encoded.shape
        device = encoded.device
        # Single GPU->CPU transfer for the whole batch avoids per-event MPS stalls.
        peaks_cpu = torch.sigmoid(onset_logits).max(dim=-1).values.detach().cpu().tolist()
        targets_cpu = targets.detach().cpu()

        all_spans: list[list[tuple[int, int]]] = []
        max_k = 1
        for b in range(batch_size):
            starts = _boundaries_from_peaks(
                peaks_cpu[b],
                self.config.onset_threshold,
                self.config.min_event_gap,
                self.config.max_event_span,
            )
            spans = build_event_spans(starts, num_frames)
            all_spans.append(spans)
            max_k = max(max_k, len(spans))

        frame_to_event = torch.zeros((batch_size, num_frames), dtype=torch.long)
        gather_idx = torch.zeros((batch_size, max_k), dtype=torch.long)
        padded_prev_cpu = torch.full(
            (batch_size, max_k, NUM_STRINGS), MASK_HISTORY_CLASS, dtype=torch.long
        )
        pad_mask_cpu = torch.ones((batch_size, max_k), dtype=torch.bool)

        for b, spans in enumerate(all_spans):
            k_len = len(spans)
            pad_mask_cpu[b, :k_len] = False
            ev_gt = extract_event_targets(targets_cpu[b], spans)
            padded_prev_cpu[b, :k_len] = self._build_shifted_history(
                ev_gt, apply_dropout=self.training
            )
            for k, (s, e) in enumerate(spans):
                frame_to_event[b, s:e] = k
                gather_idx[b, k] = min(s + 1, e - 1)

        gather_dev = gather_idx.to(device).unsqueeze(-1).expand(-1, -1, d_model)
        padded_audio = torch.gather(encoded, dim=1, index=gather_dev)
        deltas = self.decode_events(
            encoded,
            padded_audio,
            padded_prev_cpu.to(device),
            tgt_key_padding_mask=pad_mask_cpu.to(device),
        )
        f2e = (
            frame_to_event.to(device)
            .unsqueeze(-1)
            .unsqueeze(-1)
            .expand(-1, -1, NUM_STRINGS, NUM_FRET_CLASSES)
        )
        return base_frame_logits + torch.gather(deltas, dim=1, index=f2e)

    @torch.no_grad()
    def infer_sequence(
        self,
        encoded: Tensor,
        base_frame_logits: Tensor,
        onset_logits: Tensor,
    ) -> Tensor:
        """Truly causal autoregressive event-by-event inference (no ground truth used)."""
        batch_size = encoded.size(0)
        onset_probs = torch.sigmoid(onset_logits)
        refined_list: list[Tensor] = []

        for b in range(batch_size):
            num_frames = int(encoded.size(1))
            starts = detect_event_boundaries(
                onset_probs[b],
                self.config.onset_threshold,
                self.config.min_event_gap,
                self.config.max_event_span,
            )
            spans = build_event_spans(starts, num_frames)
            num_events = len(spans)
            gather_idx = torch.tensor(
                [min(s + 1, e - 1) for s, e in spans], dtype=torch.long, device=encoded.device
            )
            event_audio = encoded[b, gather_idx].unsqueeze(0)
            prev_frets = torch.full(
                (1, num_events, NUM_STRINGS),
                MASK_HISTORY_CLASS,
                dtype=torch.long,
                device=encoded.device,
            )
            deltas = torch.zeros(
                (num_events, NUM_STRINGS, NUM_FRET_CLASSES),
                dtype=base_frame_logits.dtype,
                device=encoded.device,
            )

            for k in range(num_events):
                step_delta = self.decode_events(
                    encoded[b : b + 1], event_audio[:, : k + 1], prev_frets[:, : k + 1]
                )[0, k]
                deltas[k] = step_delta
                if k + 1 < num_events:
                    s, e = spans[k]
                    ev_logits = base_frame_logits[b, s : min(e, s + 4)].mean(dim=0) + step_delta
                    prev_frets[0, k + 1] = torch.argmax(ev_logits, dim=-1)

            refined_list.append(_apply_event_deltas(base_frame_logits[b], deltas, spans))

        return torch.stack(refined_list, dim=0)

    def _build_shifted_history(self, event_gt: Tensor, apply_dropout: bool) -> Tensor:
        num_events = event_gt.size(0)
        prev = torch.full(
            (num_events, NUM_STRINGS),
            MASK_HISTORY_CLASS,
            dtype=torch.long,
            device=event_gt.device,
        )
        if num_events > 1:
            prev[1:] = event_gt[:-1]
        if apply_dropout and self.config.history_dropout > 0.0:
            drop_mask = torch.rand((num_events, 1), device=event_gt.device) < self.config.history_dropout
            prev = torch.where(drop_mask, torch.full_like(prev, MASK_HISTORY_CLASS), prev)
        return prev


def _apply_event_deltas(
    base_logits: Tensor,
    deltas: Tensor,
    spans: list[tuple[int, int]],
) -> Tensor:
    """Broadcast [K, 6, 21] event residual logits onto each event's [start, end) frames."""
    frame_deltas = torch.zeros_like(base_logits)
    for k, (start, end) in enumerate(spans):
        frame_deltas[start:end] = deltas[k].unsqueeze(0)
    return base_logits + frame_deltas
