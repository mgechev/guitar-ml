"""Accurate MusicXML-to-MIDI tablature aligner for GAPS classical guitar scores.

Handles standard tuning validation via <staff-tuning>, <tie type="stop"> filtering,
mid-measure syncpoint filtering, MusicXML <repeat>/<ending> unrolling, and bar-level
Viterbi matching for untagged D.C./D.S./repeat jumps.
"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

import pretty_midi

STANDARD_OPEN_MIDI: tuple[int, ...] = (40, 45, 50, 55, 59, 64)
DROP_D_OPEN_MIDI: tuple[int, ...] = (38, 45, 50, 55, 59, 64)
STEP_TO_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
STANDARD_STAFF_TUNINGS: frozenset[tuple[tuple[str, int, int], ...]] = frozenset({
    (("E", 4, 0), ("B", 3, 0), ("G", 3, 0), ("D", 3, 0), ("A", 2, 0), ("E", 2, 0)),
    (("E", 5, 0), ("B", 4, 0), ("G", 4, 0), ("D", 4, 0), ("A", 3, 0), ("E", 3, 0)),
})
DROP_D_STAFF_TUNINGS: frozenset[tuple[tuple[str, int, int], ...]] = frozenset({
    (("E", 4, 0), ("B", 3, 0), ("G", 3, 0), ("D", 3, 0), ("A", 2, 0), ("D", 2, 0)),
    (("E", 5, 0), ("B", 4, 0), ("G", 4, 0), ("D", 4, 0), ("A", 3, 0), ("D", 3, 0)),
})


@dataclass(frozen=True)
class XmlTabNote:
    """Single tabbed note inside a written MusicXML measure."""

    onset_frac: float
    midi: int
    string_idx: int
    fret: int


@dataclass(frozen=True)
class WrittenMeasure:
    """Parsed notes and repeat/ending directives for one MusicXML measure."""

    index: int
    notes: tuple[XmlTabNote, ...]
    repeat_forward: bool
    repeat_backward: bool
    endings: tuple[int, ...]


def _extract_staff_tuning(part: ET.Element) -> tuple[tuple[str, int, int], ...] | None:
    """Read 6-string <staff-tuning> from a tablature part if present."""
    tunings = part.findall(".//staff-tuning")
    if len(tunings) != 6:
        return None
    parsed: list[tuple[int, str, int, int]] = []
    for t in tunings:
        line = int(t.get("line", "0"))
        step = (t.findtext("tuning-step") or "").strip().upper()
        octave = int(t.findtext("tuning-octave") or "0")
        alter = int(t.findtext("tuning-alter") or "0")
        parsed.append((line, step, octave, alter))
    # MusicXML staff-tuning lines: line 1 = highest string (E4) or line 6 = highest; sort by MIDI desc
    parsed.sort(key=lambda x: -((x[2] + 1) * 12 + STEP_TO_PC.get(x[1], 0) + x[3]))
    return tuple((s, o, a) for _, s, o, a in parsed)


def _find_tab_part(root: ET.Element) -> ET.Element | None:
    """Select the MusicXML <part> containing the most <string>/<fret> technical annotations."""
    best_part: ET.Element | None = None
    best_count = 0
    for part in root.findall("part"):
        count = sum(1 for n in part.findall(".//note") if n.find("notations/technical/fret") is not None)
        if count > best_count:
            best_part = part
            best_count = count
    return best_part


def _parse_measure_notes(
    meas: ET.Element,
    open_midi: tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> tuple[tuple[XmlTabNote, ...], int, int]:
    """Parse non-tied-stop tabbed notes from one measure, returning (notes, tuning_matches, total_tech)."""
    cur_div, last_onset, meas_len = 0, 0, 0
    raw_items: list[tuple[int, int, int, int]] = []
    std_matches, total_tech = 0, 0

    for elem in meas:
        if elem.tag == "backup":
            cur_div = max(0, cur_div - int(elem.findtext("duration") or "0"))
        elif elem.tag == "forward":
            cur_div += int(elem.findtext("duration") or "0")
        elif elem.tag != "note":
            continue
        else:
            is_grace = elem.find("grace") is not None
            dur = 0 if is_grace else int(elem.findtext("duration") or "0")
            is_chord = elem.find("chord") is not None
            onset = last_onset if is_chord else cur_div
            if not is_chord and not is_grace:
                last_onset = cur_div
                cur_div += dur
                meas_len = max(meas_len, cur_div)

            # Skip continuation halves of tied notes (MIDI holds one note from the tie start)
            ties = {t.get("type") for t in elem.findall("tie")}
            if "stop" in ties and "start" not in ties:
                continue

            pitch_el = elem.find("pitch")
            tech = elem.find("notations/technical")
            if pitch_el is None or tech is None:
                continue
            s_el, f_el = tech.find("string"), tech.find("fret")
            if s_el is None or f_el is None or s_el.text is None or f_el.text is None:
                continue

            step = (pitch_el.findtext("step") or "").strip().upper()
            octv = int(pitch_el.findtext("octave") or "0")
            alter = int(pitch_el.findtext("alter") or "0")
            written_midi = (octv + 1) * 12 + STEP_TO_PC[step] + alter
            s_idx = 6 - int(s_el.text)
            fret = int(f_el.text)
            if 0 <= s_idx < 6 and 0 <= fret <= 19:
                total_tech += 1
                expected = open_midi[s_idx] + fret
                if expected == written_midi or expected == written_midi - 12:
                    std_matches += 1
                    raw_items.append((onset, expected, s_idx, fret))

    denom = max(1, meas_len)
    notes = tuple(XmlTabNote(on / denom, m, s, f) for on, m, s, f in raw_items)
    return notes, std_matches, total_tech


def _parse_written_measures(
    part: ET.Element,
    open_midi: tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> tuple[list[WrittenMeasure], float, int]:
    """Parse all measures from the tab part along with repeat/ending tags and tuning match ratio."""
    measures: list[WrittenMeasure] = []
    tot_std, tot_tech = 0, 0
    for idx, meas in enumerate(part.findall("measure")):
        notes, std_m, tech_m = _parse_measure_notes(meas, open_midi)
        tot_std += std_m
        tot_tech += tech_m
        rep_fwd = any(r.get("direction") == "forward" for r in meas.findall(".//repeat"))
        rep_bwd = any(r.get("direction") == "backward" for r in meas.findall(".//repeat"))
        endings_set: set[int] = set()
        for end_el in meas.findall(".//ending"):
            for tok in (end_el.get("number") or "").replace(" ", "").split(","):
                if tok.isdigit():
                    endings_set.add(int(tok))
        measures.append(WrittenMeasure(idx, notes, rep_fwd, rep_bwd, tuple(sorted(endings_set))))
    return measures, tot_std / max(1, tot_tech), tot_tech


def _extract_bar_starts(syncpoints: list[list[Any]], midi_end: float) -> list[tuple[float, float]]:
    """Extract ordered performed (bar_start_sec, bar_end_sec) spans ignoring mid-measure rows."""
    bar_starts: dict[int, float] = {}
    for row in syncpoints:
        if len(row) == 2:
            bar_idx, t_sec = int(row[0]), float(row[1])
            if bar_idx not in bar_starts:
                bar_starts[bar_idx] = t_sec
    if not bar_starts:
        return []
    ordered = [bar_starts[k] for k in sorted(bar_starts)]
    spans: list[tuple[float, float]] = []
    for i, t0 in enumerate(ordered):
        t1 = ordered[i + 1] if i + 1 < len(ordered) else max(t0 + 0.5, midi_end + 0.25)
        if t1 > t0 + 0.05:
            spans.append((t0, t1))
    return spans


def _unroll_repeats(measures: list[WrittenMeasure], max_bars: int) -> list[int]:
    """Unroll standard MusicXML forward/backward repeats and 1st/2nd volta endings."""
    seq: list[int] = []
    n = len(measures)
    i = 0
    repeat_start = 0
    pass_num = 1
    visited_bwd: dict[int, int] = {}

    while i < n and len(seq) < max_bars + 32:
        m = measures[i]
        if m.repeat_forward:
            repeat_start = i
            pass_num = 1
        if m.endings and pass_num not in m.endings:
            i += 1
            continue
        seq.append(i)
        if m.repeat_backward and visited_bwd.get(i, 0) < 1:
            visited_bwd[i] = visited_bwd.get(i, 0) + 1
            pass_num += 1
            i = repeat_start
            continue
        i += 1
    return seq


def _bar_pitch_similarity(midi_pitches: list[int], xml_notes: tuple[XmlTabNote, ...]) -> float:
    """Compute F1 multiset overlap between performed MIDI pitches and a written measure."""
    if not midi_pitches and not xml_notes:
        return 1.0
    if not midi_pitches or not xml_notes:
        return 0.0
    counts: dict[int, int] = {}
    for p in midi_pitches:
        counts[p] = counts.get(p, 0) + 1
    matches = 0
    for xn in xml_notes:
        if counts.get(xn.midi, 0) > 0:
            counts[xn.midi] -= 1
            matches += 1
    return (2.0 * matches) / (len(midi_pitches) + len(xml_notes))


def _viterbi_match_bars(
    bar_midi: list[list[pretty_midi.Note]],
    measures: list[WrittenMeasure],
) -> list[int]:
    """Align each performed bar to its best written measure via Viterbi (handles any repeat/D.C.)."""
    num_perf = len(bar_midi)
    num_writ = len(measures)
    if num_perf == 0 or num_writ == 0:
        return []

    emit = [
        [_bar_pitch_similarity([n.pitch for n in bar_midi[b]], measures[m].notes) for m in range(num_writ)]
        for b in range(num_perf)
    ]
    dp = [[-1e9] * num_writ for _ in range(num_perf)]
    back = [[0] * num_writ for _ in range(num_perf)]

    for m in range(num_writ):
        # Strongly prefer starting at measure 0 (or 1 for pickup)
        dp[0][m] = emit[0][m] - (0.0 if m == 0 else (0.15 if m == 1 else 0.8))

    for b in range(1, num_perf):
        prev_best_m = max(range(num_writ), key=lambda m: dp[b - 1][m])
        prev_best_v = dp[b - 1][prev_best_m]
        for m in range(num_writ):
            # Default: jump from global best (allows repeats, D.C., D.S., codas)
            best_val = prev_best_v - 0.35
            best_prev = prev_best_m
            # Normal step: m - 1 -> m (preferred!)
            if m > 0 and dp[b - 1][m - 1] > best_val:
                best_val = dp[b - 1][m - 1]
                best_prev = m - 1
            # Skip 1 bar (e.g. 1st ending -> 2nd ending)
            if m > 1 and dp[b - 1][m - 2] - 0.12 > best_val:
                best_val = dp[b - 1][m - 2] - 0.12
                best_prev = m - 2
            dp[b][m] = best_val + emit[b][m]
            back[b][m] = best_prev

    path = [0] * num_perf
    path[-1] = max(range(num_writ), key=lambda m: dp[-1][m])
    for b in range(num_perf - 2, -1, -1):
        path[b] = back[b + 1][path[b + 1]]
    return path


def _match_notes_in_bar(
    midi_notes: list[pretty_midi.Note],
    xml_notes: tuple[XmlTabNote, ...],
    t0: float,
    t1: float,
) -> list[dict[str, Any]]:
    """Greedy pitch-exact timestamp matching inside a single aligned measure."""
    used: set[int] = set()
    matched: list[dict[str, Any]] = []
    span = max(0.05, t1 - t0)
    tol = max(0.45, span * 0.65)
    for mn in midi_notes:
        best_i: int | None = None
        best_dt = tol
        for i, xn in enumerate(xml_notes):
            if i in used or xn.midi != mn.pitch:
                continue
            dt = abs((t0 + xn.onset_frac * span) - mn.start)
            if dt < best_dt:
                best_dt = dt
                best_i = i
        if best_i is not None:
            used.add(best_i)
            xn = xml_notes[best_i]
            matched.append(
                {
                    "start": round(float(mn.start), 4),
                    "end": round(float(mn.end), 4),
                    "string": int(xn.string_idx),
                    "fret": int(xn.fret),
                    "midi": int(xn.midi),
                }
            )
    return matched


def align_gaps_musicxml_to_midi(
    xml_bytes: bytes,
    mid_bytes: bytes,
    syncpoints: list[list[Any]],
    open_midi: tuple[int, ...] = STANDARD_OPEN_MIDI,
    allowed_tunings: frozenset[tuple[tuple[str, int, int], ...]] = STANDARD_STAFF_TUNINGS,
) -> tuple[list[dict[str, Any]], float, float]:
    """Align GAPS MusicXML tabs to performance MIDI for a specified 6-string tuning.

    Returns (aligned_notes, tuning_match_ratio, midi_match_ratio).
    """
    pm = pretty_midi.PrettyMIDI(io.BytesIO(mid_bytes))
    if not pm.instruments:
        return [], 0.0, 0.0
    midi_notes = sorted(pm.instruments[0].notes, key=lambda n: (n.start, n.pitch))
    if not midi_notes:
        return [], 0.0, 0.0

    root = ET.fromstring(xml_bytes)
    part = _find_tab_part(root)
    if part is None:
        return [], 0.0, 0.0

    tuning = _extract_staff_tuning(part)
    if tuning is not None and tuning not in allowed_tunings:
        return [], 0.0, 0.0

    measures, std_ratio, total_tech = _parse_written_measures(part, open_midi)
    if std_ratio < 0.96 or total_tech < 40:
        return [], std_ratio, 0.0

    bar_spans = _extract_bar_starts(syncpoints, pm.get_end_time())
    if not bar_spans:
        return [], std_ratio, 0.0

    # Bucket MIDI notes into their performed bar spans (with slight 60ms boundary grace)
    bar_midi: list[list[pretty_midi.Note]] = [[] for _ in bar_spans]
    for mn in midi_notes:
        placed = False
        for b, (t0, t1) in enumerate(bar_spans):
            if (t0 - 0.06) <= mn.start < (t1 - 0.04) or (b == len(bar_spans) - 1 and mn.start >= t0 - 0.06):
                bar_midi[b].append(mn)
                placed = True
                break
        if not placed and mn.start < bar_spans[0][0]:
            bar_midi[0].append(mn)

    # Compare explicit MusicXML repeat unrolling vs bar-level Viterbi alignment; pick higher match
    candidates: list[list[int]] = [_viterbi_match_bars(bar_midi, measures)]
    unrolled = _unroll_repeats(measures, len(bar_spans))
    if len(unrolled) >= len(bar_spans):
        candidates.append(unrolled[: len(bar_spans)])

    best_aligned: list[dict[str, Any]] = []
    for bar_map in candidates:
        aligned: list[dict[str, Any]] = []
        for b, m_idx in enumerate(bar_map):
            t0, t1 = bar_spans[b]
            aligned.extend(_match_notes_in_bar(bar_midi[b], measures[m_idx].notes, t0, t1))
        if len(aligned) > len(best_aligned):
            best_aligned = aligned

    best_aligned.sort(key=lambda x: (x["start"], x["string"], x["fret"]))
    match_ratio = len(best_aligned) / max(1, len(midi_notes))
    return best_aligned, std_ratio, match_ratio
