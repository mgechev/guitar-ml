"""EGDB (Electric Guitar Database) raw clean DI discovery and MIDI parsing."""

from __future__ import annotations

from pathlib import Path

import mido

from guitar_ml.config import MAX_FRET, NUM_STRINGS, STANDARD_TUNING_MIDI
from guitar_ml.data.guitarset import NoteEvent, TrackRecord
from guitar_ml.errors import DatasetNotFoundError

EGDB_VAL_START_CLIP: int = 201  # Clips 1..200 train, 201..240 held-out raw DI validation


def parse_egdb_midi(midi_path: Path) -> tuple[NoteEvent, ...]:
    """Parse an EGDB per-string MIDI annotation file into sorted NoteEvents.

    EGDB encodes strings high-to-low on MIDI channels 0..5 (channel 0 = high e,
    channel 5 = low E), which maps to ``string_index = 5 - channel``.
    """
    if not midi_path.exists():
        raise DatasetNotFoundError(f"EGDB MIDI file not found: {midi_path}")

    midi_file = mido.MidiFile(str(midi_path))
    active_onsets: dict[tuple[int, int], float] = {}
    events: list[NoteEvent] = []
    elapsed_sec = 0.0

    for msg in midi_file:
        elapsed_sec += float(msg.time)
        if msg.type not in ("note_on", "note_off"):
            continue

        string_index = (NUM_STRINGS - 1) - int(msg.channel)
        if not 0 <= string_index < NUM_STRINGS:
            continue

        key = (string_index, int(msg.note))
        is_note_on = msg.type == "note_on" and msg.velocity > 0
        if is_note_on:
            active_onsets[key] = elapsed_sec
            continue

        onset = active_onsets.pop(key, None)
        if onset is None or elapsed_sec <= onset:
            continue
        note = _build_egdb_note(string_index, int(msg.note), onset, elapsed_sec)
        if note is not None:
            events.append(note)

    events.sort(key=lambda ev: (ev.onset_sec, ev.string_index))
    return tuple(events)


def _build_egdb_note(
    string_index: int,
    midi_pitch: int,
    onset_sec: float,
    offset_sec: float,
) -> NoteEvent | None:
    fret = midi_pitch - STANDARD_TUNING_MIDI[string_index]
    if fret < 0 or fret > MAX_FRET:
        return None
    return NoteEvent(
        string_index=string_index,
        fret=fret,
        midi_pitch=midi_pitch,
        onset_sec=onset_sec,
        offset_sec=offset_sec,
    )


def discover_egdb_tracks(
    dataset_root: Path,
    val_start_clip: int = EGDB_VAL_START_CLIP,
    audio_subdir: str = "audio_DI",
) -> tuple[TrackRecord, ...]:
    """Discover matched EGDB WAVs from ``audio_subdir`` and ``audio_label`` MIDI files."""
    audio_dir = dataset_root / audio_subdir
    label_dir = dataset_root / "audio_label"
    if not audio_dir.exists() or not label_dir.exists():
        raise DatasetNotFoundError(
            f"EGDB directories not found under {dataset_root}. "
            f"Expected '{audio_subdir}/' and 'audio_label/'."
        )

    prefix = "egdb" if audio_subdir == "audio_DI" else f"egdb_{audio_subdir.removeprefix('audio_').lower()}"
    records: list[TrackRecord] = []
    for wav_path in sorted(audio_dir.glob("*.wav"), key=_numeric_stem):
        midi_path = label_dir / f"{wav_path.stem}.midi"
        if not midi_path.exists():
            continue
        clip_num = _numeric_stem(wav_path)
        split_tag = "egdb_val" if clip_num >= val_start_clip else "egdb_train"
        records.append(
            TrackRecord(
                track_id=f"{prefix}_{wav_path.stem}",
                player_id=split_tag,
                audio_path=wav_path,
                annotation_path=midi_path,
            )
        )

    if not records:
        raise DatasetNotFoundError(f"No matched EGDB tracks found under {audio_dir}.")
    return tuple(records)


def _numeric_stem(path: Path) -> int:
    return int(path.stem) if path.stem.isdigit() else -1
