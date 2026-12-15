"""Behavioral tests for EGDB MIDI, IDMT XML, short-clip padding, and EQ augmentation."""

from __future__ import annotations

from pathlib import Path

import mido
import numpy as np

from guitar_ml.config import SILENT_CLASS
from guitar_ml.data.dataset import CachedTrack, WindowedTabDataset
from guitar_ml.data.egdb import parse_egdb_midi
from guitar_ml.data.idmt import parse_idmt_xml


def test_should_parse_egdb_midi_high_to_low_channels(tmp_path: Path) -> None:
    # Arrange: channel 0 = high e (MIDI 64 + 5 = 69), channel 5 = low E (MIDI 40 + 3 = 43)
    mid = mido.MidiFile(ticks_per_beat=480)
    meta = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500_000, time=0)])
    high_e = mido.MidiTrack([
        mido.Message("note_on", channel=0, note=69, velocity=80, time=0),
        mido.Message("note_on", channel=0, note=69, velocity=0, time=480),
    ])
    low_e = mido.MidiTrack([
        mido.Message("note_on", channel=5, note=43, velocity=80, time=480),
        mido.Message("note_on", channel=5, note=43, velocity=0, time=480),
    ])
    mid.tracks.extend([meta, high_e, low_e])
    midi_path = tmp_path / "sample.midi"
    mid.save(str(midi_path))

    # Act
    events = parse_egdb_midi(midi_path)

    # Assert
    assert len(events) == 2
    assert (events[0].string_index, events[0].fret) == (5, 5)
    assert (events[1].string_index, events[1].fret) == (0, 3)


def test_should_parse_idmt_xml_low_to_high_strings(tmp_path: Path) -> None:
    # Arrange: string 1 = low E fret 2 (F#2 = 42), string 6 = high e fret 0 (E4 = 64)
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
    <instrumentRecording><transcription>
      <event><pitch>42</pitch><onsetSec>0.2</onsetSec><offsetSec>1.2</offsetSec><fretNumber>2</fretNumber><stringNumber>1</stringNumber></event>
      <event><pitch>64</pitch><onsetSec>0.2</onsetSec><offsetSec>1.2</offsetSec><fretNumber>0</fretNumber><stringNumber>6</stringNumber></event>
    </transcription></instrumentRecording>"""
    xml_path = tmp_path / "sample.xml"
    xml_path.write_text(xml_text, encoding="utf-8")

    # Act
    events = parse_idmt_xml(xml_path)

    # Assert
    assert len(events) == 2
    assert (events[0].string_index, events[0].fret) == (0, 2)
    assert (events[1].string_index, events[1].fret) == (5, 0)


def test_should_pad_short_clips_and_augment_cqt_without_mutating_aux_features() -> None:
    # Arrange: 40-frame short clip (< 125 window) with 144 CQT + 98 aux features
    feats = np.zeros((40, 242), dtype=np.float32)
    feats[:, 144:] = 0.75
    targets = np.full((40, 6), SILENT_CLASS, dtype=np.int64)
    targets[:10, 0] = 3
    track = CachedTrack("short_1", "idmt", feats, targets)
    ds = WindowedTabDataset((track,), window_frames=125, hop_frames=50, cqt_bins_to_augment=144)

    # Act
    out_feat, out_tgt = ds[0]

    # Assert
    assert out_feat.shape == (125, 242)
    assert out_tgt.shape == (125, 6)
    assert np.all(out_tgt[40:].numpy() == SILENT_CLASS)
    assert np.allclose(out_feat[:40, 144:].numpy(), 0.75)
    assert np.all(feats[:, :144] == 0.0)  # original cache never mutated
