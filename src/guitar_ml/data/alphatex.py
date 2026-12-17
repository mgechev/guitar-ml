"""Fast alphaTex Guitar Pro parser for large-scale symbolic Stage-2 fretboard training."""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from guitar_ml.config import MAX_FRET, NUM_STRINGS, SILENT_CLASS, STANDARD_TUNING_MIDI
from guitar_ml.data.guitarset import NoteEvent

STANDARD_E_TUNINGS: frozenset[str] = frozenset(
    {
        "E5 B4 G4 D4 A3 E3",
        "E4 B3 G3 D3 A2 E2",
    }
)
GUITAR_GM_RANGE: tuple[int, int] = (24, 30)  # Acoustic, Jazz, Clean/Muted/Overdrive/Dist Guitar

_TEMPO_RE = re.compile(r"\\tempo\s+(\d+)")
_INSTR_RE = re.compile(r"\\instrument\s+(\d+)")
_TUNING_RE = re.compile(r"\\tuning\s+([A-Ga-g#b0-9 ]+)")
_TOKEN_RE = re.compile(
    r"(:\d+)|(\([^)]+\)(?:\.\d+)?(?:\{[^}]*\})?)|(?<![A-Za-z\\])([rR](?:\.\d+)?(?:\{[^}]*\})?)(?![A-Za-z])|(\d+\.\d+(?:\.\d+)?(?:\{[^}]*\})?)"
)
_NOTE_PAIR_RE = re.compile(r"(\d+)\.(\d+)")


@dataclass(frozen=True)
class SymbolicTabTrack:
    """Compact parsed standard-tuning guitar track from alphaTex."""

    track_id: str
    instrument: int
    tempo_bpm: int
    notes: tuple[NoteEvent, ...]
    duration_sec: float


def _beat_duration_sec(denom: int, tempo_bpm: int, dotted: bool) -> float:
    base = (60.0 / max(30, min(280, tempo_bpm))) * (4.0 / max(1, denom))
    return base * 1.5 if dotted else base


def _parse_single_note_token(token: str) -> tuple[int, int] | None:
    """Parse ``fret.string`` (alphaTex 1=high e..6=low E) -> (string_index 0..5, fret)."""
    match = _NOTE_PAIR_RE.match(token)
    if match is None:
        return None
    fret = int(match.group(1))
    alpha_string = int(match.group(2))
    if not (1 <= alpha_string <= NUM_STRINGS and 0 <= fret <= MAX_FRET):
        return None
    return NUM_STRINGS - alpha_string, fret


def _parse_override_denom(raw: str, default_denom: int) -> int:
    # Trailing duration override like `(2.4 2.5).8` or `5.3.16` or `r.8`
    cleaned = re.sub(r"\{[^}]*\}", "", raw)
    if cleaned.startswith("("):
        after_paren = cleaned.split(")", 1)[-1]
        if after_paren.startswith(".") and after_paren[1:].isdigit():
            return int(after_paren[1:])
        return default_denom
    parts = cleaned.split(".")
    if cleaned[0].lower() == "r" and len(parts) == 2 and parts[1].isdigit():
        return int(parts[1])
    if len(parts) == 3 and parts[2].isdigit():
        return int(parts[2])
    return default_denom


def parse_alphatex_track(
    track_text: str,
    track_id: str,
    tempo_bpm: int = 120,
    min_notes: int = 24,
    min_duration_sec: float = 4.0,
    max_duration_sec: float = 120.0,
) -> SymbolicTabTrack | None:
    """Parse one ``\\track`` block from an alphaTex file into standard-E NoteEvents."""
    instr_m = _INSTR_RE.search(track_text)
    tuning_m = _TUNING_RE.search(track_text)
    if instr_m is None or tuning_m is None:
        return None

    instrument = int(instr_m.group(1))
    if not (GUITAR_GM_RANGE[0] <= instrument <= GUITAR_GM_RANGE[1]):
        return None
    tuning = " ".join(tuning_m.group(1).strip().split())
    if tuning not in STANDARD_E_TUNINGS:
        return None

    # Strip metadata directive lines (\instrument, \tuning, \frets, \staff, etc.) before parsing.
    body_lines = [ln for ln in track_text.splitlines() if not ln.lstrip().startswith("\\")]
    body = "\n".join(body_lines)

    denom = 4
    cur_sec = 0.0
    notes: list[NoteEvent] = []

    for m in _TOKEN_RE.finditer(body):
        dur_tok, chord_tok, rest_tok, single_tok = m.groups()
        if dur_tok is not None:
            denom = max(1, min(64, int(dur_tok[1:])))
            continue

        raw = chord_tok or rest_tok or single_tok
        if raw is None:
            continue
        dotted = "{d}" in raw or " d " in raw
        step_denom = _parse_override_denom(raw, denom)
        step_sec = _beat_duration_sec(step_denom, tempo_bpm, dotted)

        if chord_tok is not None:
            inner = chord_tok[1 : chord_tok.find(")")]
            used_strings: set[int] = set()
            for part in inner.split():
                parsed = _parse_single_note_token(part)
                if parsed is None or parsed[0] in used_strings:
                    continue
                s_idx, fret = parsed
                used_strings.add(s_idx)
                notes.append(
                    NoteEvent(
                        string_index=s_idx,
                        fret=fret,
                        midi_pitch=STANDARD_TUNING_MIDI[s_idx] + fret,
                        onset_sec=cur_sec,
                        offset_sec=cur_sec + step_sec * 0.92,
                    )
                )
        elif single_tok is not None:
            parsed = _parse_single_note_token(single_tok)
            if parsed is not None:
                s_idx, fret = parsed
                notes.append(
                    NoteEvent(
                        string_index=s_idx,
                        fret=fret,
                        midi_pitch=STANDARD_TUNING_MIDI[s_idx] + fret,
                        onset_sec=cur_sec,
                        offset_sec=cur_sec + step_sec * 0.92,
                    )
                )

        cur_sec += step_sec
        if cur_sec >= max_duration_sec:
            break

    if len(notes) < min_notes or cur_sec < min_duration_sec:
        return None
    return SymbolicTabTrack(
        track_id=track_id,
        instrument=instrument,
        tempo_bpm=tempo_bpm,
        notes=tuple(notes),
        duration_sec=cur_sec,
    )


def load_alphatex_corpus_from_zip(
    zip_path: Path,
    max_tracks: int = 8000,
    min_notes: int = 32,
    prefer_clean: bool = True,
) -> tuple[SymbolicTabTrack, ...]:
    """Stream standard-E guitar tracks directly from Hugging Face ``guitar_tab/data.zip``."""
    tracks: list[SymbolicTabTrack] = []
    seen_hashes: set[tuple[tuple[int, int], ...]] = set()
    # Prefer clean/acoustic/jazz/overdriven (24..29) before distorted (30) when capping size.
    clean_bucket: list[SymbolicTabTrack] = []
    dist_bucket: list[SymbolicTabTrack] = []

    with zipfile.ZipFile(zip_path) as zf:
        tex_names = [n for n in zf.namelist() if n.endswith(".tex")]
        for file_idx, name in enumerate(tex_names):
            if len(clean_bucket) >= max_tracks:
                break
            text = zf.read(name).decode("utf-8", errors="ignore")
            tempo_m = _TEMPO_RE.search(text)
            tempo_bpm = int(tempo_m.group(1)) if tempo_m else 120
            blocks = text.split("\\track")[1:]
            for tr_idx, block in enumerate(blocks):
                parsed = parse_alphatex_track(
                    block,
                    track_id=f"gp_{file_idx}_{tr_idx}",
                    tempo_bpm=tempo_bpm,
                    min_notes=min_notes,
                )
                if parsed is None:
                    continue
                # Deduplicate identical song tabs via first 24 (string, fret) fingerprint.
                sig = tuple((n.string_index, n.fret) for n in parsed.notes[:24])
                if sig in seen_hashes:
                    continue
                seen_hashes.add(sig)
                if parsed.instrument <= 28:
                    clean_bucket.append(parsed)
                else:
                    dist_bucket.append(parsed)

    if prefer_clean:
        tracks = clean_bucket[:max_tracks]
        if len(tracks) < max_tracks:
            tracks.extend(dist_bucket[: max_tracks - len(tracks)])
    else:
        tracks = (clean_bucket + dist_bucket)[:max_tracks]
    return tuple(tracks)


def rasterize_symbolic_window(
    notes: tuple[NoteEvent, ...],
    start_sec: float,
    num_frames: int,
    fps: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize a slice of NoteEvents into [T, 6] int8 fret targets & [T, 6] float32 onsets."""
    targets = np.full((num_frames, NUM_STRINGS), SILENT_CLASS, dtype=np.int8)
    onsets = np.zeros((num_frames, NUM_STRINGS), dtype=np.float32)
    end_sec = start_sec + num_frames / fps

    for n in notes:
        if n.offset_sec <= start_sec or n.onset_sec >= end_sec:
            continue
        f0 = max(0, int(round((n.onset_sec - start_sec) * fps)))
        f1 = min(num_frames, max(f0 + 1, int(round((n.offset_sec - start_sec) * fps))))
        targets[f0:f1, n.string_index] = n.fret
        if 0 <= f0 < num_frames:
            onsets[f0, n.string_index] = 1.0
            if f0 > 0:
                onsets[f0 - 1, n.string_index] = max(onsets[f0 - 1, n.string_index], 0.5)
            if f0 + 1 < num_frames:
                onsets[f0 + 1, n.string_index] = max(onsets[f0 + 1, n.string_index], 0.5)
    return targets, onsets
