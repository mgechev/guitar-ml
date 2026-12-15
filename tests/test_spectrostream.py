"""Behavioral tests for SpectroStream chunking and RVQ codebook reconstruction."""

from __future__ import annotations

import numpy as np
import pytest

from guitar_ml.data.spectrostream import compute_chunk_spans, rvq_codes_to_latents


def test_should_return_single_span_when_track_fits_in_one_batch() -> None:
    # Arrange & Act
    spans = compute_chunk_spans(total_frames=558, batch_frames=700, overlap_frames=100)

    # Assert
    assert spans == ((0, 0, 558),)


def test_should_cover_long_track_with_causal_overlap_and_exact_frame_count() -> None:
    # Arrange
    total_frames = 1150

    # Act
    spans = compute_chunk_spans(total_frames=total_frames, batch_frames=700, overlap_frames=100)

    # Assert: chunks cover all 1150 frames contiguously with 100-frame warm-up after chunk 0
    assert sum(keep for _, _, keep in spans) == total_frames
    assert spans[0] == (0, 0, 700)
    assert spans[1] == (600, 100, 450)


def test_should_sum_rvq_codebook_vectors_across_requested_levels() -> None:
    # Arrange: 3 RVQ levels, vocab size 4, embed dim 2
    codebook = np.zeros((3, 4, 2), dtype=np.float32)
    codebook[0, 1] = [1.0, 2.0]
    codebook[1, 3] = [10.0, 20.0]
    codebook[2, 2] = [100.0, 200.0]
    codes = np.array([[1, 3, 2]], dtype=np.int64)

    # Act
    full_sum = rvq_codes_to_latents(codes, codebook)
    partial_sum = rvq_codes_to_latents(codes, codebook, num_rvq_levels=2)

    # Assert
    assert full_sum.shape == (1, 2)
    assert full_sum[0] == pytest.approx([111.0, 222.0])
    assert partial_sum[0] == pytest.approx([11.0, 22.0])
