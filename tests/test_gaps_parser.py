"""Behavioral tests for the GAPS MusicXML repeat/tie/bar-Viterbi tablature aligner."""

from __future__ import annotations

import io

import pretty_midi

from guitar_ml.data.gaps_parser import DROP_D_OPEN_MIDI, DROP_D_STAFF_TUNINGS, align_gaps_musicxml_to_midi


def _build_repeat_xml() -> bytes:
    """Create a 2-bar Standard-E MusicXML score with a repeat (unrolls to 4 bars) and a tie."""
    return b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise>
  <part id="P1"><measure number="1"/><measure number="2"/></part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <staff-details>
          <staff-tuning line="1"><tuning-step>E</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="2"><tuning-step>A</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="3"><tuning-step>D</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="4"><tuning-step>G</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="5"><tuning-step>B</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="6"><tuning-step>E</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
        </staff-details>
      </attributes>
      <barline location="left"><repeat direction="forward"/></barline>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><tie type="start"/>
        <notations><technical><string>1</string><fret>0</fret></technical></notations></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><tie type="stop"/>
        <notations><technical><string>1</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <note><pitch><step>A</step><octave>2</octave></pitch><duration>8</duration>
        <notations><technical><string>5</string><fret>0</fret></technical></notations></note>
      <barline location="right"><repeat direction="backward"/></barline>
    </measure>
  </part>
</score-partwise>"""


def _build_repeated_midi(num_repeats: int = 22) -> tuple[bytes, list[list[float]]]:
    """Synthesize repeated 2-bar MIDI + syncpoints including a 3-element mid-measure row."""
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=24)
    sp: list[list[float]] = []
    bar = 0
    for _ in range(num_repeats):
        t0 = bar * 2.0
        sp.append([bar, t0])
        sp.append([bar, t0 + 1.0, 240])  # Mid-measure syncpoint that must not overwrite bar start
        inst.notes.append(pretty_midi.Note(80, 64, t0 + 0.05, t0 + 1.8))
        bar += 1
        t1 = bar * 2.0
        sp.append([bar, t1])
        inst.notes.append(pretty_midi.Note(80, 45, t1 + 0.05, t1 + 1.8))
        bar += 1
    pm.instruments.append(inst)
    buf = io.BytesIO()
    pm.write(buf)
    return buf.getvalue(), sp


def test_align_gaps_unrolls_repeats_skips_tie_stop_and_ignores_mid_bar_syncpoints() -> None:
    xml_bytes = _build_repeat_xml()
    mid_bytes, syncpoints = _build_repeated_midi(num_repeats=22)

    # Duplicate measures inside XML so total_tech >= 40
    big_xml = xml_bytes.replace(
        b"</part>\n</score-partwise>",
        b"".join(
            f'<measure number="{i}"><note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration>'
            f'<notations><technical><string>1</string><fret>0</fret></technical></notations></note></measure>'.encode()
            for i in range(3, 45)
        )
        + b"</part>\n</score-partwise>",
    )

    aligned, std_ratio, match_ratio = align_gaps_musicxml_to_midi(big_xml, mid_bytes, syncpoints)

    assert std_ratio == 1.0
    assert match_ratio == 1.0
    assert len(aligned) == 44
    assert aligned[0]["string"] == 5 and aligned[0]["fret"] == 0  # High E4 open
    assert aligned[1]["string"] == 1 and aligned[1]["fret"] == 0  # Open A2



def test_align_gaps_accepts_drop_d_tuning_when_explicitly_enabled() -> None:
    xml_bytes = _build_repeat_xml().replace(
        b'<staff-tuning line="1"><tuning-step>E</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>',
        b'<staff-tuning line="1"><tuning-step>D</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>',
    )
    mid_bytes, syncpoints = _build_repeated_midi(num_repeats=22)
    big_xml = xml_bytes.replace(
        b"</part>\n</score-partwise>",
        b"".join(
            f'<measure number="{i}"><note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration>'
            f'<notations><technical><string>1</string><fret>0</fret></technical></notations></note></measure>'.encode()
            for i in range(3, 45)
        )
        + b"</part>\n</score-partwise>",
    )

    # Rejected under Standard-E default
    std_aligned, _, _ = align_gaps_musicxml_to_midi(big_xml, mid_bytes, syncpoints)
    assert std_aligned == []

    # Accepted under Drop-D tuning
    dd_aligned, ratio, match = align_gaps_musicxml_to_midi(
        big_xml, mid_bytes, syncpoints, open_midi=DROP_D_OPEN_MIDI, allowed_tunings=DROP_D_STAFF_TUNINGS
    )
    assert ratio == 1.0
    assert match == 1.0
    assert len(dd_aligned) == 44
