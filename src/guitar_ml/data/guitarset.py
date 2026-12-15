"""GuitarSet dataset discovery and JAMS annotation parsing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from guitar_ml.config import MAX_FRET, NUM_STRINGS, STANDARD_TUNING_MIDI
from guitar_ml.errors import DatasetNotFoundError, InvalidAnnotationError

PICKUP_MIX_SUFFIX = "_mix.wav"
JAMS_EXTENSION = ".jams"


@dataclass(frozen=True)
class NoteEvent:
    """Single guitar note played on a specific string and fret."""

    string_index: int
    fret: int
    midi_pitch: int
    onset_sec: float
    offset_sec: float


@dataclass(frozen=True)
class TrackRecord:
    """Paired audio and annotation paths for one GuitarSet track."""

    track_id: str
    player_id: str
    audio_path: Path
    annotation_path: Path


def _extract_string_index(annotation: dict[str, Any], fallback_index: int) -> int:
    metadata = annotation.get("annotation_metadata", {})
    data_source = metadata.get("data_source")
    if isinstance(data_source, str) and data_source.isdigit():
        return int(data_source)
    return fallback_index


def _parse_single_note(
    observation: dict[str, Any],
    string_index: int,
) -> NoteEvent | None:
    midi_pitch = round(float(observation["value"]))
    fret = midi_pitch - STANDARD_TUNING_MIDI[string_index]
    if fret < 0 or fret > MAX_FRET:
        return None

    onset = float(observation["time"])
    duration = float(observation["duration"])
    if duration <= 0.0:
        return None

    return NoteEvent(
        string_index=string_index,
        fret=fret,
        midi_pitch=midi_pitch,
        onset_sec=onset,
        offset_sec=onset + duration,
    )


def parse_jams_annotations(jams_data: dict[str, Any]) -> tuple[NoteEvent, ...]:
    """Parse a GuitarSet JAMS dictionary into sorted NoteEvents.

    Args:
        jams_data: Parsed JSON object from a GuitarSet ``.jams`` file.

    Returns:
        Tuple of valid ``NoteEvent`` instances sorted by onset time.

    Raises:
        InvalidAnnotationError: If expected ``note_midi`` annotations are missing.
    """
    annotations = jams_data.get("annotations")
    if not isinstance(annotations, list):
        raise InvalidAnnotationError("JAMS payload is missing an 'annotations' list.")

    midi_annotations = [
        ann for ann in annotations if ann.get("namespace") == "note_midi"
    ]
    if len(midi_annotations) != NUM_STRINGS:
        raise InvalidAnnotationError(
            f"Expected {NUM_STRINGS} note_midi annotations, found {len(midi_annotations)}."
        )

    events: list[NoteEvent] = []
    for fallback_idx, ann in enumerate(midi_annotations):
        string_index = _extract_string_index(ann, fallback_idx)
        if not 0 <= string_index < NUM_STRINGS:
            raise InvalidAnnotationError(f"Invalid string index: {string_index}")

        for obs in ann.get("data", []):
            note = _parse_single_note(obs, string_index)
            if note is not None:
                events.append(note)

    events.sort(key=lambda event: (event.onset_sec, event.string_index))
    return tuple(events)


def load_jams_file(annotation_path: Path) -> tuple[NoteEvent, ...]:
    """Read and parse a GuitarSet ``.jams`` file from disk."""
    if not annotation_path.exists():
        raise DatasetNotFoundError(f"Annotation file not found: {annotation_path}")
    with annotation_path.open("r", encoding="utf-8") as handle:
        return parse_jams_annotations(json.load(handle))


def discover_guitarset_tracks(dataset_root: Path) -> tuple[TrackRecord, ...]:
    """Discover paired pickup-mix audio and JAMS annotations in GuitarSet.

    Args:
        dataset_root: Directory containing ``annotation/`` and ``audio_mono-pickup_mix/``.

    Returns:
        Sorted tuple of ``TrackRecord`` entries.

    Raises:
        DatasetNotFoundError: If the dataset folders or tracks are missing.
    """
    ann_dir = dataset_root / "annotation"
    audio_dir = dataset_root / "audio_mono-pickup_mix"
    if not ann_dir.exists() or not audio_dir.exists():
        raise DatasetNotFoundError(
            f"GuitarSet directories not found under {dataset_root}. "
            "Expected 'annotation/' and 'audio_mono-pickup_mix/'."
        )

    records: list[TrackRecord] = []
    for ann_path in sorted(ann_dir.rglob(f"*{JAMS_EXTENSION}")):
        track_id = ann_path.stem
        audio_path = _find_matching_audio(audio_dir, track_id)
        if audio_path is None:
            continue
        player_id = track_id.split("_", maxsplit=1)[0]
        records.append(
            TrackRecord(
                track_id=track_id,
                player_id=player_id,
                audio_path=audio_path,
                annotation_path=ann_path,
            )
        )

    if not records:
        raise DatasetNotFoundError(f"No matched GuitarSet tracks found in {dataset_root}.")
    return tuple(records)


def _find_matching_audio(audio_dir: Path, track_id: str) -> Path | None:
    direct = audio_dir / f"{track_id}{PICKUP_MIX_SUFFIX}"
    if direct.exists():
        return direct
    matches = list(audio_dir.rglob(f"{track_id}*.wav"))
    return matches[0] if matches else None
