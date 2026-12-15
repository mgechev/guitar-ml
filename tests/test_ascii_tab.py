"""Behavioral tests for ASCII guitar tab rendering."""

from __future__ import annotations

import numpy as np

from guitar_ml.config import SILENT_CLASS
from guitar_ml.evaluation import render_ascii_tab, suppress_short_blips


def test_should_suppress_isolated_single_frame_glitches() -> None:
    # Arrange
    grid = np.full((6, 6), SILENT_CLASS, dtype=np.int64)
    grid[1, 0] = 7  # 1-frame glitch
    grid[3:6, 2] = 5  # 3-frame real note

    # Act
    cleaned = suppress_short_blips(grid, min_hold_frames=2)

    # Assert
    assert cleaned[1, 0] == SILENT_CLASS
    assert np.all(cleaned[3:6, 2] == 5)


def test_should_render_six_strings_high_e_to_low_e_with_chord_aligned() -> None:
    # Arrange: 2-frame hold of power chord (E@3, A@5, D@5)
    grid = np.full((4, 6), SILENT_CLASS, dtype=np.int64)
    grid[0:2, 0] = 3
    grid[0:2, 1] = 5
    grid[0:2, 2] = 5

    # Act
    tab_text = render_ascii_tab(grid, min_hold_frames=2)
    lines = tab_text.splitlines()

    # Assert
    assert len(lines) == 6
    assert lines[0].startswith("e|")
    assert lines[5].startswith("E|")
    assert "3-" in lines[5]
    assert "5-" in lines[4]
    assert "5-" in lines[3]
