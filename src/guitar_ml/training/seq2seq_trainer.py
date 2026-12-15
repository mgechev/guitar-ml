"""Stage 3 seq2seq training and autoregressive greedy decoding for cross-attention tabs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from guitar_ml.config import (
    AudioConfig,
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    ModelConfig,
    PAD_TOKEN_ID,
    TAB_VOCAB_SIZE,
    TrainConfig,
)
from guitar_ml.data.targets import tab_frames_to_tokens, tokens_to_tab_frames
from guitar_ml.evaluation.metrics import EvaluationMetrics, compute_frame_metrics
from guitar_ml.models.transcriber import GuitarTabTranscriber
from guitar_ml.training.trainer import (
    build_frame_loss,
    compute_batch_frame_loss,
    select_device,
)


@dataclass(frozen=True)
class Seq2SeqBatch:
    """Collated batch for joint frame-head and cross-attention decoder training."""

    features: Tensor  # [B, T, F]
    frame_targets: Tensor  # [B, T, 6]
    decoder_inputs: Tensor  # [B, L]
    decoder_targets: Tensor  # [B, L]


@dataclass(frozen=True)
class Seq2SeqEpochReport:
    """Epoch summary comparing teacher-forced loss, auxiliary head, and greedy decoder."""

    epoch: int
    train_loss: float
    val_token_loss: float
    aux_frame_metrics: EvaluationMetrics
    decoder_metrics: EvaluationMetrics | None


def collate_seq2seq_batch(
    samples: list[tuple[Tensor, Tensor]],
    max_tokens: int = 512,
) -> Seq2SeqBatch:
    """Collate (features, frame_targets) pairs into padded seq2seq token tensors."""
    features = torch.stack([feat for feat, _ in samples], dim=0)
    frame_targets = torch.stack([tgt for _, tgt in samples], dim=0)

    token_seqs = [
        tab_frames_to_tokens(tgt.numpy())[:max_tokens] for _, tgt in samples
    ]
    max_len = max(len(seq) for seq in token_seqs)
    padded = torch.full((len(samples), max_len), PAD_TOKEN_ID, dtype=torch.long)
    for row_idx, seq in enumerate(token_seqs):
        padded[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)

    return Seq2SeqBatch(
        features=features,
        frame_targets=frame_targets,
        decoder_inputs=padded[:, :-1],
        decoder_targets=padded[:, 1:],
    )


@torch.no_grad()
def decode_greedy_batch(
    model: GuitarTabTranscriber,
    features: Tensor,
    max_decode_steps: int,
) -> list[list[int]]:
    """Run autoregressive greedy decoding with cross-attention over encoded audio."""
    memory = model.encode_audio(features)
    batch_size = features.size(0)
    device = features.device
    generated = torch.full((batch_size, 1), BOS_TOKEN_ID, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_decode_steps):
        logits = model.decode_tokens(generated, memory)
        next_token = torch.argmax(logits[:, -1, :], dim=-1)
        next_token = torch.where(
            finished,
            torch.full_like(next_token, PAD_TOKEN_ID),
            next_token,
        )
        generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
        finished = finished | (next_token == EOS_TOKEN_ID)
        if bool(torch.all(finished)):
            break

    return generated[:, 1:].cpu().tolist()


def train_seq2seq_epoch(
    model: GuitarTabTranscriber,
    loader: DataLoader[Seq2SeqBatch],
    optimizer: torch.optim.Optimizer,
    token_criterion: nn.CrossEntropyLoss,
    frame_criterion: nn.CrossEntropyLoss,
    aux_frame_weight: float,
    device: torch.device,
) -> float:
    """Run one multi-task epoch (cross-attention decoder CE + auxiliary frame CE)."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in loader:
        features = batch.features.to(device)
        frame_targets = batch.frame_targets.to(device)
        dec_inputs = batch.decoder_inputs.to(device)
        dec_targets = batch.decoder_targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        output = model(features, decoder_input_ids=dec_inputs)
        assert output.decoder_logits is not None

        dec_loss = token_criterion(
            output.decoder_logits.reshape(-1, TAB_VOCAB_SIZE),
            dec_targets.reshape(-1),
        )
        frame_loss = compute_batch_frame_loss(output.frame_logits, frame_targets, frame_criterion)
        loss = dec_loss + aux_frame_weight * frame_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches)


@torch.no_grad()
def evaluate_seq2seq_loader(
    model: GuitarTabTranscriber,
    loader: DataLoader[Seq2SeqBatch],
    token_criterion: nn.CrossEntropyLoss,
    device: torch.device,
    run_greedy_decode: bool,
    max_decode_steps: int,
) -> tuple[float, EvaluationMetrics, EvaluationMetrics | None]:
    """Evaluate teacher-forced token loss, auxiliary frame head, and optional greedy decoding."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    aux_preds: list[np.ndarray] = []
    dec_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for batch in loader:
        features = batch.features.to(device)
        dec_inputs = batch.decoder_inputs.to(device)
        dec_targets = batch.decoder_targets.to(device)

        output = model(features, decoder_input_ids=dec_inputs)
        assert output.decoder_logits is not None
        loss = token_criterion(
            output.decoder_logits.reshape(-1, TAB_VOCAB_SIZE),
            dec_targets.reshape(-1),
        )
        total_loss += float(loss.item())
        num_batches += 1

        aux_preds.append(torch.argmax(output.frame_logits, dim=-1).cpu().numpy())
        all_targets.append(batch.frame_targets.numpy())

        if run_greedy_decode:
            num_frames = batch.frame_targets.size(1)
            token_lists = decode_greedy_batch(model, features, max_decode_steps)
            decoded_grids = np.stack(
                [tokens_to_tab_frames(seq, num_frames) for seq in token_lists], axis=0
            )
            dec_preds.append(decoded_grids)

    targets_np = np.concatenate(all_targets, axis=0)
    aux_metrics = compute_frame_metrics(np.concatenate(aux_preds, axis=0), targets_np)
    dec_metrics = (
        compute_frame_metrics(np.concatenate(dec_preds, axis=0), targets_np)
        if run_greedy_decode
        else None
    )
    return total_loss / max(1, num_batches), aux_metrics, dec_metrics


def fit_seq2seq_transcriber(
    model: GuitarTabTranscriber,
    train_loader: DataLoader[Seq2SeqBatch],
    val_loader: DataLoader[Seq2SeqBatch],
    audio_config: AudioConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    checkpoint_path: Path,
    aux_frame_weight: float = 0.5,
    decode_every: int = 5,
    max_decode_steps: int = 240,
) -> tuple[Seq2SeqEpochReport, ...]:
    """Train Stage 3 cross-attention transcriber and save the best checkpoint."""
    device = select_device()
    model.to(device)
    token_criterion = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN_ID)
    frame_criterion = build_frame_loss(train_config.silent_class_weight, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_config.epochs)
    )

    best_score = -1.0
    history: list[Seq2SeqEpochReport] = []

    for epoch in range(1, train_config.epochs + 1):
        train_loss = train_seq2seq_epoch(
            model, train_loader, optimizer, token_criterion, frame_criterion,
            aux_frame_weight, device,
        )
        should_decode = (epoch % decode_every == 0) or (epoch == train_config.epochs)
        val_tok_loss, aux_m, dec_m = evaluate_seq2seq_loader(
            model, val_loader, token_criterion, device, should_decode, max_decode_steps
        )
        scheduler.step()

        report = Seq2SeqEpochReport(
            epoch=epoch,
            train_loss=train_loss,
            val_token_loss=val_tok_loss,
            aux_frame_metrics=aux_m,
            decoder_metrics=dec_m,
        )
        history.append(report)
        _print_seq2seq_report(report)

        score = dec_m.tab_f1 if dec_m is not None else -1.0
        if score > best_score:
            best_score = score
            _save_seq2seq_checkpoint(
                checkpoint_path, model, audio_config, model_config, report
            )

    return tuple(history)


def _save_seq2seq_checkpoint(
    checkpoint_path: Path,
    model: GuitarTabTranscriber,
    audio_config: AudioConfig,
    model_config: ModelConfig,
    report: Seq2SeqEpochReport,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "audio_config": asdict(audio_config),
            "model_config": asdict(model_config),
            "aux_metrics": asdict(report.aux_frame_metrics),
            "decoder_metrics": (
                asdict(report.decoder_metrics) if report.decoder_metrics else None
            ),
            "epoch": report.epoch,
        },
        checkpoint_path,
    )


def _print_seq2seq_report(report: Seq2SeqEpochReport) -> None:
    aux = report.aux_frame_metrics
    line = (
        f"Epoch {report.epoch:02d} | train_loss={report.train_loss:.4f} "
        f"val_tok_loss={report.val_token_loss:.4f} | "
        f"AuxTabF1={aux.tab_f1:.3f}"
    )
    if report.decoder_metrics is not None:
        dec = report.decoder_metrics
        line += (
            f" || CrossAttn Greedy: Multipitch F1={dec.multipitch_f1:.3f} "
            f"| Tab F1={dec.tab_f1:.3f} | TDR={dec.tdr:.3f}"
        )
    print(line, flush=True)
