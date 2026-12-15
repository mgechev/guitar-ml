"""IDMT-SMT-Guitar v2 clean electric guitar discovery and XML annotation parsing."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from guitar_ml.config import MAX_FRET, NUM_STRINGS, STANDARD_TUNING_MIDI
from guitar_ml.data.guitarset import NoteEvent, TrackRecord
from guitar_ml.errors import DatasetNotFoundError

IDMT_ANNOTATED_SUBSETS: tuple[str, ...] = ("dataset1", "dataset2", "dataset3")


def parse_idmt_xml(xml_path: Path) -> tuple[NoteEvent, ...]:
    """Parse an IDMT-SMT-Guitar XML file into sorted standard-tuning NoteEvents.

    IDMT numbers strings 1..6 low-to-high (1 = low E, 6 = high e), mapping to
    ``string_index = stringNumber - 1``. Events whose pitch disagrees with standard
    tuning (e.g., non-standard tuning or extreme bends) are skipped cleanly.
    """
    if not xml_path.exists():
        raise DatasetNotFoundError(f"IDMT XML file not found: {xml_path}")

    tree = ET.parse(xml_path)
    events: list[NoteEvent] = []
    for elem in tree.findall(".//event"):
        note = _parse_xml_event(elem)
        if note is not None:
            events.append(note)

    events.sort(key=lambda ev: (ev.onset_sec, ev.string_index))
    return tuple(events)


def _parse_xml_event(elem: ET.Element) -> NoteEvent | None:
    pitch_txt = elem.findtext("pitch")
    fret_txt = elem.findtext("fretNumber")
    string_txt = elem.findtext("stringNumber")
    onset_txt = elem.findtext("onsetSec")
    offset_txt = elem.findtext("offsetSec")
    if not (pitch_txt and fret_txt and string_txt and onset_txt and offset_txt):
        return None

    string_index = int(string_txt) - 1
    fret = int(fret_txt)
    midi_pitch = int(round(float(pitch_txt)))
    onset = float(onset_txt)
    offset = float(offset_txt)

    if not (0 <= string_index < NUM_STRINGS and 0 <= fret <= MAX_FRET):
        return None
    if offset <= onset:
        return None
    if STANDARD_TUNING_MIDI[string_index] + fret != midi_pitch:
        return None

    return NoteEvent(
        string_index=string_index,
        fret=fret,
        midi_pitch=midi_pitch,
        onset_sec=onset,
        offset_sec=offset,
    )


def discover_idmt_tracks(dataset_root: Path) -> tuple[TrackRecord, ...]:
    """Discover matched IDMT-SMT-Guitar v2 clean electric WAVs and XML annotations."""
    inner = dataset_root / "IDMT-SMT-GUITAR_V2"
    base_dir = inner if inner.exists() else dataset_root
    if not base_dir.exists():
        raise DatasetNotFoundError(f"IDMT-SMT-Guitar directory not found: {dataset_root}")

    records: list[TrackRecord] = []
    for subset in IDMT_ANNOTATED_SUBSETS:
        subset_dir = base_dir / subset
        if not subset_dir.exists():
            continue
        for xml_path in sorted(subset_dir.rglob("*.xml")):
            wav_path = _find_idmt_wav(xml_path)
            if wav_path is None:
                continue
            rel_slug = xml_path.relative_to(base_dir).with_suffix("").as_posix()
            safe_id = "idmt_" + rel_slug.replace("/", "__").replace(" ", "_")
            records.append(
                TrackRecord(
                    track_id=safe_id,
                    player_id=f"idmt_{subset}",
                    audio_path=wav_path,
                    annotation_path=xml_path,
                )
            )

    if not records:
        raise DatasetNotFoundError(f"No matched IDMT-SMT-Guitar tracks found in {base_dir}.")
    return tuple(records)


def _find_idmt_wav(xml_path: Path) -> Path | None:
    audio_dir = xml_path.parent.parent / "audio"
    candidate = audio_dir / f"{xml_path.stem}.wav"
    if candidate.exists():
        return candidate
    sibling = xml_path.with_suffix(".wav")
    return sibling if sibling.exists() else None
