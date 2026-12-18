"""Guitar-TECHS (ICASSP 2025) multi-perspective electric guitar dataset loader.

Parses 6-string per-channel MIDI tracks (`e, B, G, D, A, E`) into Standard-E NoteEvents
paired with Direct Input (`directinput`), mic'd amplifier (`micamp`), and room mics (`ego`, `exo`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mido

from guitar_ml.config import MAX_FRET, STANDARD_TUNING_MIDI
from guitar_ml.data.guitarset import NoteEvent

# Guitar-TECHS MIDI channels/names: ch0=e(5), ch1=B(4), ch2=G(3), ch3=D(2), ch4=A(1), ch5=E(0)
_TRACK_NAME_TO_STRING: dict[str, int] = {
    "e": 5,
    "b": 4,
    "g": 3,
    "d": 2,
    "a": 1,
    "E": 0,
}


@dataclass(frozen=True)
class GuitarTechsRecord:
    """Single Guitar-TECHS audio perspective paired with its 6-string MIDI tab file."""

    track_id: str
    subset: str
    perspective: str
    audio_path: Path
    midi_path: Path


def _string_index_for_track(track: mido.MidiTrack) -> int | None:
    """Resolve Guitar-TECHS MIDI track name or channel to our 0=LowE..5=HighE string index."""
    name = (track.name or "").strip()
    if name == "E":
        return 0
    if name == "e":
        return 5
    low = name.lower()
    if low in ("a", "d", "g", "b"):
        return _TRACK_NAME_TO_STRING[low]
    for msg in track:
        if hasattr(msg, "channel") and 0 <= msg.channel <= 5:
            return 5 - msg.channel
    return None


def parse_guitartechs_midi(midi_path: Path) -> tuple[NoteEvent, ...]:
    """Parse a 6-string Guitar-TECHS MIDI file into sorted Standard-E NoteEvents."""
    mid = mido.MidiFile(str(midi_path))
    tpb = max(1, mid.ticks_per_beat)
    tempo = 500_000  # Default 120 BPM; update if set_tempo appears in track 0
    tempo_changes: list[tuple[int, int]] = [(0, tempo)]
    if mid.tracks:
        abs_t = 0
        for msg in mid.tracks[0]:
            abs_t += msg.time
            if msg.type == "set_tempo":
                tempo_changes.append((abs_t, msg.tempo))

    def ticks_to_sec(target_tick: int) -> float:
        sec = 0.0
        prev_tick = 0
        cur_tempo = tempo_changes[0][1]
        for ch_tick, ch_tempo in tempo_changes[1:]:
            if ch_tick >= target_tick:
                break
            sec += mido.tick2second(ch_tick - prev_tick, tpb, cur_tempo)
            prev_tick = ch_tick
            cur_tempo = ch_tempo
        sec += mido.tick2second(target_tick - prev_tick, tpb, cur_tempo)
        return float(sec)

    events: list[NoteEvent] = []
    for track in mid.tracks:
        s_idx = _string_index_for_track(track)
        if s_idx is None:
            continue
        open_midi = STANDARD_TUNING_MIDI[s_idx]
        active: dict[int, float] = {}
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                t_sec = ticks_to_sec(abs_tick)
                if msg.note in active:
                    st = active.pop(msg.note)
                    fret = msg.note - open_midi
                    if 0 <= fret <= MAX_FRET and t_sec > st + 0.02:
                        events.append(NoteEvent(s_idx, fret, int(msg.note), st, t_sec))
                active[msg.note] = t_sec
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note in active:
                    st = active.pop(msg.note)
                    en = ticks_to_sec(abs_tick)
                    fret = msg.note - open_midi
                    if 0 <= fret <= MAX_FRET and en > st + 0.02:
                        events.append(NoteEvent(s_idx, fret, int(msg.note), st, en))

    events.sort(key=lambda e: (e.onset_sec, e.string_index, e.fret))
    return tuple(events)


def _match_audio_perspectives(subset_dir: Path, stem_num: str) -> list[tuple[str, Path]]:
    """Find available DI, mic'd amp, and room-mic audio files for a Guitar-TECHS take number."""
    found: list[tuple[str, Path]] = []
    candidates = [
        ("di", subset_dir / "audio" / "directinput" / f"directinput_{stem_num}.wav"),
        ("amp", subset_dir / "audio" / "micamp" / f"micamp_{stem_num}.wav"),
        ("ego", subset_dir / "video" / "ego" / f"ego_{stem_num}.mp3"),
        ("exo", subset_dir / "video" / "exo" / f"exo_{stem_num}.mp3"),
    ]
    for persp, path in candidates:
        if path.exists():
            found.append((persp, path))
    return found


def discover_guitartechs_tracks(
    root_dir: Path,
    perspectives: tuple[str, ...] = ("di", "amp", "exo"),
    subsets: tuple[str, ...] | None = None,
) -> tuple[GuitarTechsRecord, ...]:
    """Discover all valid Guitar-TECHS audio+MIDI pairs across extracted subsets."""
    if not root_dir.exists():
        return ()
    records: list[GuitarTechsRecord] = []
    for subset_dir in sorted(root_dir.iterdir()):
        if not subset_dir.is_dir() or subset_dir.name in ("zips", "__MACOSX"):
            continue
        if subsets is not None and subset_dir.name not in subsets:
            continue
        midi_dir = subset_dir / "midi"
        if not midi_dir.exists():
            continue
        for midi_path in sorted(midi_dir.glob("*.mid")):
            stem = midi_path.stem  # e.g. midi_01 or 01
            num = stem.split("_", 1)[-1] if "_" in stem else stem
            for persp, audio_path in _match_audio_perspectives(subset_dir, num):
                if persp not in perspectives:
                    continue
                tid = f"gtechs_{subset_dir.name}_{num}_{persp}"
                records.append(GuitarTechsRecord(tid, subset_dir.name, persp, audio_path, midi_path))
    return tuple(records)
