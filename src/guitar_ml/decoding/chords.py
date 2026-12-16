"""Guitar chord and interval recognition from 6-string fret positions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from guitar_ml.config import MAX_FRET, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI

PITCH_CLASS_NAMES: tuple[str, ...] = (
    "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"
)

INTERVAL_LABELS: tuple[str, ...] = (
    "R", "b2", "2", "b3", "3", "4", "b5", "5", "#5", "6", "b7", "7"
)

# (suffix, quality, required pitch-class intervals from root, optional/allowed intervals, priority)
_CHORD_TEMPLATES: tuple[tuple[str, str, frozenset[int], frozenset[int], float], ...] = (
    ("", "major", frozenset({0, 4, 7}), frozenset(), 1.00),
    ("m", "minor", frozenset({0, 3, 7}), frozenset(), 1.00),
    ("5", "power", frozenset({0, 7}), frozenset(), 0.96),
    ("7", "dom7", frozenset({0, 4, 10}), frozenset({7}), 0.99),
    ("maj7", "maj7", frozenset({0, 4, 11}), frozenset({7}), 0.99),
    ("m7", "min7", frozenset({0, 3, 10}), frozenset({7}), 0.99),
    ("mMaj7", "minMaj7", frozenset({0, 3, 11}), frozenset({7}), 0.92),
    ("dim", "dim", frozenset({0, 3, 6}), frozenset(), 0.94),
    ("dim7", "dim7", frozenset({0, 3, 6, 9}), frozenset(), 0.95),
    ("m7b5", "half-dim", frozenset({0, 3, 6, 10}), frozenset(), 0.95),
    ("aug", "aug", frozenset({0, 4, 8}), frozenset(), 0.93),
    ("sus2", "sus2", frozenset({0, 2, 7}), frozenset(), 0.95),
    ("sus4", "sus4", frozenset({0, 5, 7}), frozenset(), 0.95),
    ("7sus4", "7sus4", frozenset({0, 5, 10}), frozenset({7}), 0.93),
    ("add9", "add9", frozenset({0, 2, 4, 7}), frozenset(), 0.96),
    ("madd9", "madd9", frozenset({0, 2, 3, 7}), frozenset(), 0.94),
    ("6", "maj6", frozenset({0, 4, 7, 9}), frozenset(), 0.95),
    ("m6", "min6", frozenset({0, 3, 7, 9}), frozenset(), 0.94),
    ("9", "dom9", frozenset({0, 2, 4, 10}), frozenset({7}), 0.94),
    ("maj9", "maj9", frozenset({0, 2, 4, 11}), frozenset({7}), 0.94),
    ("m9", "min9", frozenset({0, 2, 3, 10}), frozenset({7}), 0.94),
)


@dataclass(frozen=True)
class StringNoteInfo:
    """Decoded pitch and harmonic interval role for a single guitar string."""

    string_index: int
    fret: int | None
    midi: int | None
    note_name: str | None
    interval_label: str | None
    is_root: bool


@dataclass(frozen=True)
class ChordAnalysis:
    """Structured chord identification result for a 6-string fretboard snapshot."""

    symbol: str
    root_name: str | None
    quality: str
    bass_name: str | None
    note_names: tuple[str, ...]
    active_strings: int
    hand_span: tuple[int, int] | None
    strings: tuple[StringNoteInfo, ...]


def midi_to_note_name(midi: int, include_octave: bool = False) -> str:
    """Convert a MIDI pitch number to pitch-class name (optionally with octave)."""
    name = PITCH_CLASS_NAMES[midi % 12]
    if not include_octave:
        return name
    octave = (midi // 12) - 1
    return f"{name}{octave}"


def _extract_active_notes(frets: Sequence[int]) -> list[tuple[int, int, int]]:
    """Return (string_index, fret, midi) triples for all sounding strings."""
    if len(frets) != NUM_STRINGS:
        raise ValueError(f"Expected {NUM_STRINGS} string frets, got {len(frets)}.")
    active: list[tuple[int, int, int]] = []
    for s_idx, raw_fret in enumerate(frets):
        fret = int(raw_fret)
        if 0 <= fret <= MAX_FRET and fret != SILENT_CLASS:
            active.append((s_idx, fret, STANDARD_TUNING_MIDI[s_idx] + fret))
    return active


def _compute_hand_span(active: list[tuple[int, int, int]]) -> tuple[int, int] | None:
    fretted = [fret for _, fret, _ in active if fret > 0]
    if not fretted:
        return None
    return (min(fretted), max(fretted))


def _score_candidate(
    root_pc: int,
    bass_pc: int,
    pitch_classes: frozenset[int],
    suffix: str,
    quality: str,
    required: frozenset[int],
    optional: frozenset[int],
    priority: float,
) -> tuple[float, int, str, str] | None:
    rel = frozenset((pc - root_pc) % 12 for pc in pitch_classes)
    if not required.issubset(rel):
        return None

    allowed = required | optional
    extra = len(rel - allowed)
    if extra > 1:
        return None

    # Exact match strongly preferred; bass-as-root gives natural guitar voicing choice.
    score = priority * 10.0 - extra * 3.5 + len(rel & allowed) * 0.6
    if root_pc == bass_pc:
        score += 1.4
    if extra == 0:
        score += 1.2
    return (score, root_pc, suffix, quality)


def _match_chord_template(
    pitch_classes: frozenset[int],
    bass_pc: int,
) -> tuple[int, str, str]:
    best: tuple[float, int, str, str] | None = None
    for root_pc in sorted(pitch_classes):
        for suffix, quality, required, optional, priority in _CHORD_TEMPLATES:
            cand = _score_candidate(
                root_pc, bass_pc, pitch_classes, suffix, quality, required, optional, priority
            )
            if cand is not None and (best is None or cand[0] > best[0]):
                best = cand

    if best is not None:
        _, root_pc, suffix, quality = best
        return root_pc, suffix, quality

    # Fallback for 2-note dyads (major/minor 3rd or 6th) or jazz clusters.
    rel_bass = frozenset((pc - bass_pc) % 12 for pc in pitch_classes)
    if rel_bass == frozenset({0, 4}):
        return bass_pc, "(no5)", "major-dyad"
    if rel_bass == frozenset({0, 3}):
        return bass_pc, "m(no5)", "minor-dyad"
    return bass_pc, "", "cluster"


def _build_string_infos(
    frets: Sequence[int],
    root_pc: int | None,
) -> tuple[StringNoteInfo, ...]:
    infos: list[StringNoteInfo] = []
    for s_idx, raw_fret in enumerate(frets):
        fret = int(raw_fret)
        if 0 <= fret <= MAX_FRET and fret != SILENT_CLASS:
            midi = STANDARD_TUNING_MIDI[s_idx] + fret
            pc = midi % 12
            interval = INTERVAL_LABELS[(pc - root_pc) % 12] if root_pc is not None else "R"
            infos.append(
                StringNoteInfo(
                    string_index=s_idx,
                    fret=fret,
                    midi=midi,
                    note_name=PITCH_CLASS_NAMES[pc],
                    interval_label=interval,
                    is_root=(root_pc is not None and pc == root_pc),
                )
            )
        else:
            infos.append(StringNoteInfo(s_idx, None, None, None, None, False))
    return tuple(infos)


def identify_chord(frets: Sequence[int]) -> ChordAnalysis:
    """Identify the chord symbol, intervals, and hand span for a 6-string fret array."""
    active = _extract_active_notes(frets)
    if not active:
        return ChordAnalysis(
            symbol="—",
            root_name=None,
            quality="silence",
            bass_name=None,
            note_names=(),
            active_strings=0,
            hand_span=None,
            strings=_build_string_infos(frets, root_pc=None),
        )

    active_by_pitch = sorted(active, key=lambda item: item[2])
    bass_midi = active_by_pitch[0][2]
    bass_pc = bass_midi % 12
    bass_name = PITCH_CLASS_NAMES[bass_pc]

    ordered_pcs: list[int] = []
    for _, _, midi in active_by_pitch:
        pc = midi % 12
        if pc not in ordered_pcs:
            ordered_pcs.append(pc)
    note_names = tuple(PITCH_CLASS_NAMES[pc] for pc in ordered_pcs)
    pc_set = frozenset(ordered_pcs)
    span = _compute_hand_span(active)

    if len(pc_set) == 1:
        return ChordAnalysis(
            symbol=bass_name,
            root_name=bass_name,
            quality="note",
            bass_name=bass_name,
            note_names=note_names,
            active_strings=len(active),
            hand_span=span,
            strings=_build_string_infos(frets, root_pc=bass_pc),
        )

    root_pc, suffix, quality = _match_chord_template(pc_set, bass_pc)
    root_name = PITCH_CLASS_NAMES[root_pc]
    slash = f"/{bass_name}" if bass_pc != root_pc else ""
    symbol = f"{root_name}{suffix}{slash}"
    return ChordAnalysis(
        symbol=symbol,
        root_name=root_name,
        quality=quality,
        bass_name=bass_name,
        note_names=note_names,
        active_strings=len(active),
        hand_span=span,
        strings=_build_string_infos(frets, root_pc=root_pc),
    )
