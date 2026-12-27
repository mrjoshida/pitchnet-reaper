"""Music theory utilities for PitchNet REAPER orchestration."""

from __future__ import annotations

import re
from dataclasses import dataclass

NOTE_NAMES_SHARP = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
NOTE_NAMES_FLAT = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")

_BASE_LETTER_PC: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

SCALE_PATTERNS: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "ionian": (0, 2, 4, 5, 7, 9, 11),
    "maj": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "natural minor": (0, 2, 3, 5, 7, 8, 10),
    "aeolian": (0, 2, 3, 5, 7, 8, 10),
    "min": (0, 2, 3, 5, 7, 8, 10),
    "harmonic minor": (0, 2, 3, 5, 7, 8, 11),
    "harm minor": (0, 2, 3, 5, 7, 8, 11),
    "melodic minor": (0, 2, 3, 5, 7, 9, 11),
    "mel minor": (0, 2, 3, 5, 7, 9, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "phrygian dominant": (0, 1, 4, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
    "major pentatonic": (0, 2, 4, 7, 9),
    "maj pentatonic": (0, 2, 4, 7, 9),
    "pentatonic major": (0, 2, 4, 7, 9),
    "minor pentatonic": (0, 3, 5, 7, 10),
    "min pentatonic": (0, 3, 5, 7, 10),
    "pentatonic minor": (0, 3, 5, 7, 10),
    "pentatonic": (0, 3, 5, 7, 10),
    "blues": (0, 3, 5, 6, 7, 10),
    "minor blues": (0, 3, 5, 6, 7, 10),
    "whole tone": (0, 2, 4, 6, 8, 10),
    "chromatic": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
}

CHORD_QUALITIES: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7),
    "maj": (0, 4, 7),
    "M": (0, 4, 7),
    "m": (0, 3, 7),
    "min": (0, 3, 7),
    "-": (0, 3, 7),
    "dim": (0, 3, 6),
    "o": (0, 3, 6),
    "°": (0, 3, 6),
    "aug": (0, 4, 8),
    "+": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "sus": (0, 5, 7),
    "5": (0, 7),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "min6": (0, 3, 7, 9),
    "6/9": (0, 4, 7, 9, 14),
    "7": (0, 4, 7, 10),
    "dom7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "M7": (0, 4, 7, 11),
    "Δ7": (0, 4, 7, 11),
    "Δ": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "min7": (0, 3, 7, 10),
    "-7": (0, 3, 7, 10),
    "m7b5": (0, 3, 6, 10),
    "min7b5": (0, 3, 6, 10),
    "m7-5": (0, 3, 6, 10),
    "ø": (0, 3, 6, 10),
    "ø7": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9),
    "o7": (0, 3, 6, 9),
    "°7": (0, 3, 6, 9),
    "mmaj7": (0, 3, 7, 11),
    "m(maj7)": (0, 3, 7, 11),
    "minmaj7": (0, 3, 7, 11),
    "mM7": (0, 3, 7, 11),
    "7sus4": (0, 5, 7, 10),
    "7sus": (0, 5, 7, 10),
    "add9": (0, 4, 7, 14),
    "majadd9": (0, 4, 7, 14),
    "madd9": (0, 3, 7, 14),
    "minadd9": (0, 3, 7, 14),
    "9": (0, 4, 7, 10, 14),
    "maj9": (0, 4, 7, 11, 14),
    "M9": (0, 4, 7, 11, 14),
    "m9": (0, 3, 7, 10, 14),
    "min9": (0, 3, 7, 10, 14),
    "11": (0, 4, 7, 10, 14, 17),
    "m11": (0, 3, 7, 10, 14, 17),
    "13": (0, 4, 7, 10, 14, 21),
    "7b9": (0, 4, 7, 10, 13),
    "7#9": (0, 4, 7, 10, 15),
    "7#5": (0, 4, 8, 10),
    "7b5": (0, 4, 6, 10),
    "aug7": (0, 4, 8, 10),
    "+7": (0, 4, 8, 10),
}

_INTERVAL_WORDS: dict[str, int] = {
    "unison": 1,
    "prime": 1,
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
}

_EXPLICIT_SEMITONE_BADGES: dict[str, int] = {
    "P1": 0,
    "m2": 1,
    "M2": 2,
    "m3": 3,
    "M3": 4,
    "P4": 5,
    "TT": 6,
    "A4": 6,
    "d5": 6,
    "P5": 7,
    "m6": 8,
    "M6": 9,
    "m7": 10,
    "M7": 11,
    "P8": 12,
}

_NOTE_RE = re.compile(r"^([A-Ga-g])(##|bb|x|#|b)?(-?\d+)?$")
_CHORD_RE = re.compile(r"^([A-G](?:##|bb|x|#|b)?)(.*?)(?:/([A-G](?:##|bb|x|#|b)?))?$")


@dataclass(frozen=True)
class Scale:
    """Parsed musical scale with root and pitch classes."""

    name: str
    root_pc: int
    intervals: tuple[int, ...]
    pitch_classes: tuple[int, ...]


@dataclass(frozen=True)
class Chord:
    """Parsed chord symbol with pitch classes and optional slash bass."""

    symbol: str
    root_pc: int
    quality: str
    intervals: tuple[int, ...]
    pitch_classes: tuple[int, ...]
    bass_pc: int | None = None


@dataclass(frozen=True)
class IntervalSpec:
    """Requested harmonic interval, either diatonic steps or fixed semitones."""

    steps: int | None
    semitones: int | None
    raw: str


@dataclass(frozen=True)
class HarmonyResult:
    """Computed harmonic shift for a single note."""

    semitones: int
    target_midi: int
    badge: str
    reason: str


def parse_note_name(name: str) -> int:
    """Parse a note name (e.g. 'C', 'F#', 'Bb') into a pitch class (0..11)."""
    text = name.strip()
    match = _NOTE_RE.match(text)
    if not match:
        raise ValueError(f"Invalid note name: {name!r}")
    letter, accidental, _ = match.groups()
    pc = _BASE_LETTER_PC[letter.upper()]
    if accidental:
        if accidental in ("#",):
            pc += 1
        elif accidental == "b":
            pc -= 1
        elif accidental in ("##", "x"):
            pc += 2
        elif accidental == "bb":
            pc -= 2
    return pc % 12


def pc_to_note_name(pc: int, prefer_flats: bool = False) -> str:
    """Format a pitch class (0..11) as a note name."""
    names = NOTE_NAMES_FLAT if prefer_flats else NOTE_NAMES_SHARP
    return names[pc % 12]


def midi_to_note_name(midi_note: int, prefer_flats: bool = False) -> str:
    """Format a MIDI note number (e.g. 60 -> 'C4')."""
    octave = (midi_note // 12) - 1
    return f"{pc_to_note_name(midi_note % 12, prefer_flats=prefer_flats)}{octave}"


def _prefer_flats_for_root(root_token: str) -> bool:
    return "b" in root_token or root_token.upper() == "F"


def parse_scale(spec: str) -> Scale:
    """Parse a scale specification such as 'G major', 'F# harmonic minor', or 'chromatic'."""
    raw = spec.strip()
    if not raw:
        raise ValueError("Scale specification cannot be empty")
    normalized = re.sub(r"[_-]+", " ", raw).strip()
    lowered = normalized.lower()

    if lowered == "chromatic":
        intervals = SCALE_PATTERNS["chromatic"]
        return Scale(
            name="Chromatic",
            root_pc=0,
            intervals=intervals,
            pitch_classes=intervals,
        )

    parts = normalized.split(None, 1)
    if len(parts) == 1:
        token = parts[0]
        if len(token) >= 2 and token.endswith("m") and not token.lower().endswith("dim"):
            # Shorthand like 'Em', 'F#m', 'Bbm'
            root_str = token[:-1]
            mode_str = "minor"
        else:
            root_str = token
            mode_str = "major"
    else:
        root_str, mode_str = parts[0], parts[1].strip().lower()

    root_pc = parse_note_name(root_str)
    if mode_str not in SCALE_PATTERNS:
        raise ValueError(f"Unknown scale mode {mode_str!r} in {spec!r}")

    intervals = SCALE_PATTERNS[mode_str]
    pcs = tuple((root_pc + iv) % 12 for iv in intervals)
    root_label = pc_to_note_name(root_pc, prefer_flats=_prefer_flats_for_root(root_str))
    return Scale(
        name=f"{root_label} {mode_str}",
        root_pc=root_pc,
        intervals=intervals,
        pitch_classes=pcs,
    )


def parse_scale_from_state(key: str, scale: str) -> Scale:
    """Resolve a Scale from PitchNet /state 'key' and 'scale' fields."""
    key_clean = key.strip()
    scale_clean = scale.strip()
    if key_clean and scale_clean:
        # Handle if key already includes mode (e.g. key='G major', scale='major')
        if len(key_clean.split()) > 1:
            return parse_scale(key_clean)
        return parse_scale(f"{key_clean} {scale_clean}")
    if key_clean:
        return parse_scale(key_clean)
    if scale_clean:
        return parse_scale(scale_clean)
    raise ValueError("Both key and scale are empty in instance state")


def _normalize_chord_quality(quality_raw: str) -> str:
    """Normalize parenthesized alterations and multi-letter chord quality casing."""
    q = quality_raw.strip()
    if q in CHORD_QUALITIES:
        return q
    # Unwrap parenthesized inner tokens such as (b5), (#9), (add9), (maj7)
    q = re.sub(r"\(([^)]+)\)", r"\1", q)
    if q in CHORD_QUALITIES:
        return q
    # Normalize multi-letter words while preserving single-letter 'M' vs 'm'
    q = re.sub(
        r"(maj|min|dim|aug|sus|add|dom)",
        lambda m: m.group(1).lower(),
        q,
        flags=re.IGNORECASE,
    )
    q = re.sub(r"^M(?=maj)", "m", q)
    q = re.sub(r"B(?=\d)", "b", q)
    return q


def parse_chord(symbol: str, *, strict_markers: bool = False) -> Chord:
    """Parse a chord symbol (e.g. 'G', 'Em7', 'D/F#', 'Bm7b5', 'Asus4')."""
    text = symbol.strip()
    if not text:
        raise ValueError("Chord symbol cannot be empty")

    match = _CHORD_RE.match(text)
    if not match:
        raise ValueError(f"Invalid chord symbol: {symbol!r}")

    root_str, quality_raw, bass_str = match.groups()
    root_pc = parse_note_name(root_str)
    quality = _normalize_chord_quality(quality_raw)

    if quality not in CHORD_QUALITIES:
        raise ValueError(f"Unsupported chord quality {quality!r} in {symbol!r}")
    if strict_markers and quality == "o":
        raise ValueError(f"Ambiguous chord marker {symbol!r} in strict marker mode")

    intervals = CHORD_QUALITIES[quality]
    pcs_set: list[int] = []
    for iv in intervals:
        pc = (root_pc + iv) % 12
        if pc not in pcs_set:
            pcs_set.append(pc)

    bass_pc: int | None = None
    if bass_str is not None:
        bass_pc = parse_note_name(bass_str)
        if bass_pc not in pcs_set:
            pcs_set.append(bass_pc)

    return Chord(
        symbol=text,
        root_pc=root_pc,
        quality=quality,
        intervals=intervals,
        pitch_classes=tuple(pcs_set),
        bass_pc=bass_pc,
    )


def try_parse_chord(symbol: str, *, strict_markers: bool = False) -> Chord | None:
    """Attempt to parse a chord symbol, returning None if invalid."""
    try:
        return parse_chord(symbol, strict_markers=strict_markers)
    except ValueError:
        return None


def parse_interval(spec: str) -> IntervalSpec:
    """Parse an interval expression like '3rd', '-3rd', '3rd below', '8ve', or '+4st'."""
    raw = spec.strip()
    if not raw:
        raise ValueError("Interval specification cannot be empty")

    cleaned = re.sub(r"\s+", " ", raw).strip()

    direction = 1
    has_trailing_dir = False
    lowered_cleaned = cleaned.lower()
    if lowered_cleaned.endswith(" below") or lowered_cleaned.endswith(" down"):
        direction = -1
        has_trailing_dir = True
        cleaned = re.sub(r"\s+(?:below|down)$", "", cleaned, flags=re.IGNORECASE).strip()
    elif lowered_cleaned.endswith(" above") or lowered_cleaned.endswith(" up"):
        direction = 1
        has_trailing_dir = True
        cleaned = re.sub(r"\s+(?:above|up)$", "", cleaned, flags=re.IGNORECASE).strip()

    if has_trailing_dir and (cleaned.startswith("+") or cleaned.startswith("-")):
        raise ValueError(
            f"Cannot combine leading sign with trailing direction word in interval {raw!r}"
        )

    # Check explicit badge intervals like M3, m3, P5, P8, -m3, +M3 (including 'M3 below')
    badge_match = re.match(r"^([+-])?(P1|m2|M2|m3|M3|P4|TT|A4|d5|P5|m6|M6|m7|M7|P8)$", cleaned)
    if badge_match:
        sign_str, badge = badge_match.groups()
        sign = -1 if sign_str == "-" else 1
        return IntervalSpec(
            steps=None,
            semitones=direction * sign * _EXPLICIT_SEMITONE_BADGES[badge],
            raw=raw,
        )

    lowered = cleaned.lower()
    has_explicit_sign = lowered.startswith("+") or lowered.startswith("-")
    if lowered.startswith("-"):
        direction = -1
        lowered = lowered[1:].strip()
    elif lowered.startswith("+"):
        lowered = lowered[1:].strip()

    # Chromatic semitones: e.g. '4st', '+1st', '-1st', '1 st', '4 semitones'
    # Bare ordinal '1st'/'21st' without explicit sign or space before 'st' falls through to deg_match.
    st_match = re.match(r"^(\d+)(\s*)(st|semi|semitones?)$", lowered)
    if st_match:
        num_val = int(st_match.group(1))
        ws, unit = st_match.group(2), st_match.group(3)
        is_ordinal_st = (
            unit == "st"
            and not ws
            and not has_explicit_sign
            and (num_val % 10 == 1 and num_val % 100 != 11)
        )
        if not is_ordinal_st:
            return IntervalSpec(steps=None, semitones=direction * num_val, raw=raw)

    # Octave aliases
    if lowered in ("8ve", "8va", "8vb", "octave", "8th"):
        if lowered == "8vb":
            if has_trailing_dir or has_explicit_sign:
                raise ValueError(f"Cannot combine direction with '8vb' in interval {raw!r}")
            direction = -1
        return IntervalSpec(steps=None, semitones=direction * 12, raw=raw)

    # Word intervals like 'third', 'fifth', 'unison'
    if lowered in _INTERVAL_WORDS:
        degree = _INTERVAL_WORDS[lowered]
        steps = direction * (degree - 1)
        return IntervalSpec(steps=steps, semitones=None, raw=raw)

    # Numeric diatonic degrees: '3rd', '3', '5th', '6th', '2nd', '4th', '7th', '1st'
    deg_match = re.match(r"^(\d+)(?:st|nd|rd|th)?$", lowered)
    if deg_match:
        degree = int(deg_match.group(1))
        if degree < 1:
            raise ValueError(f"Interval degree must be >= 1: {spec!r}")
        if degree == 8:
            return IntervalSpec(steps=None, semitones=direction * 12, raw=raw)
        steps = direction * (degree - 1)
        return IntervalSpec(steps=steps, semitones=None, raw=raw)

    raise ValueError(f"Invalid interval specification: {spec!r}")


def interval_badge(semitones: int) -> str:
    """Return a concise harmonic interval badge (e.g. 'M3', '-m3', 'P5', '8ve')."""
    if semitones == 0:
        return "P1"
    prefix = "-" if semitones < 0 else ""
    mag = abs(semitones)
    if mag == 12:
        return f"{prefix}8ve"
    simple_names = {
        1: "m2",
        2: "M2",
        3: "m3",
        4: "M3",
        5: "P4",
        6: "TT",
        7: "P5",
        8: "m6",
        9: "M6",
        10: "m7",
        11: "M7",
    }
    if mag in simple_names:
        return f"{prefix}{simple_names[mag]}"
    compound_names = {
        13: "m9",
        14: "M9",
        15: "m10",
        16: "M10",
        17: "P11",
        18: "TT+8",
        19: "P12",
        20: "m13",
        21: "M13",
        22: "m14",
        23: "M14",
        24: "15ma",
    }
    if mag in compound_names:
        return f"{prefix}{compound_names[mag]}"
    return f"{semitones:+d}st"


def _pick_replaced_scale_pc(
    c_pc: int,
    pcs: set[int],
    chord: Chord,
    scale: Scale,
) -> int | None:
    """Choose which diatonic scale pitch class a non-diatonic chord tone replaces."""
    chord_set = set(chord.pitch_classes)
    root = chord.root_pc

    # Chord-internal alteration pairs (e.g. major 3rd in secondary dominant replaces minor 3rd)
    rel = (c_pc - root) % 12
    chord_alt_map = {
        4: (root + 3) % 12,
        3: (root + 4) % 12,
        10: (root + 11) % 12,
        11: (root + 10) % 12,
        6: (root + 7) % 12,
        8: (root + 7) % 12,
        1: (root + 2) % 12,
    }
    preferred = chord_alt_map.get(rel)
    if preferred is not None and preferred in pcs and preferred not in chord_set:
        return preferred

    # Scale-relative modal interchange pairs (e.g. b7 replaces leading tone, b3 replaces M3)
    scale_rel = (c_pc - scale.root_pc) % 12
    scale_alt_map = {
        10: (scale.root_pc + 11) % 12,
        3: (scale.root_pc + 4) % 12,
        8: (scale.root_pc + 9) % 12,
        1: (scale.root_pc + 2) % 12,
        6: (scale.root_pc + 5) % 12,
    }
    scale_pref = scale_alt_map.get(scale_rel)
    if scale_pref is not None and scale_pref in pcs and scale_pref not in chord_set:
        return scale_pref

    # Fallback: closest 1-semitone neighbor not in the chord
    for neighbor in ((c_pc - 1) % 12, (c_pc + 1) % 12):
        if neighbor in pcs and neighbor not in chord_set:
            return neighbor

    # Final fallback: nearest scale pitch class not in the chord by circular semitone distance,
    # keeping a 7-note scale at 7 notes even for extended chords like Db13 / F#13.
    candidates = [pc for pc in pcs if pc not in chord_set]
    if candidates:
        return min(
            candidates,
            key=lambda pc: (min((pc - c_pc) % 12, (c_pc - pc) % 12), pc),
        )
    return None


def adapt_scale_to_chord(scale: Scale, chord: Chord) -> tuple[int, ...]:
    """Adapt a scale's pitch classes to honor out-of-key chord tones."""
    pcs = set(scale.pitch_classes)
    for c_pc in chord.pitch_classes:
        if c_pc in pcs:
            continue
        if len(pcs) >= 7:
            replaced = _pick_replaced_scale_pc(c_pc, pcs, chord, scale)
            if replaced is not None:
                pcs.remove(replaced)
        pcs.add(c_pc)
    return tuple(sorted(pcs))


def _step_from_pc(source_midi: int, steps: int, sorted_pcs: tuple[int, ...]) -> int:
    """Move `steps` diatonic degrees within `sorted_pcs` from `source_midi`."""
    if steps == 0:
        return source_midi

    src_pc = source_midi % 12
    src_oct = source_midi // 12
    n = len(sorted_pcs)

    if src_pc in sorted_pcs:
        idx = sorted_pcs.index(src_pc)
        target_idx = idx + steps
        oct_delta, mod_idx = divmod(target_idx, n)
        return (src_oct + oct_delta) * 12 + sorted_pcs[mod_idx]

    # Chromatic source note not in active scale: first step snaps to next scale tone in direction
    if steps > 0:
        higher = [i for i, pc in enumerate(sorted_pcs) if pc > src_pc]
        if higher:
            first_idx = higher[0]
            first_oct = src_oct
        else:
            first_idx = 0
            first_oct = src_oct + 1
        target_idx = first_idx + (steps - 1)
        oct_delta, mod_idx = divmod(target_idx, n)
        target_midi = (first_oct + oct_delta) * 12 + sorted_pcs[mod_idx]
        if abs(steps) == 2 and abs(target_midi - source_midi) < 3:
            target_idx += 1
            oct_delta, mod_idx = divmod(target_idx, n)
            target_midi = (first_oct + oct_delta) * 12 + sorted_pcs[mod_idx]
        return target_midi

    lower = [i for i, pc in enumerate(sorted_pcs) if pc < src_pc]
    if lower:
        first_idx = lower[-1]
        first_oct = src_oct
    else:
        first_idx = n - 1
        first_oct = src_oct - 1
    target_idx = first_idx + (steps + 1)
    oct_delta, mod_idx = divmod(target_idx, n)
    target_midi = (first_oct + oct_delta) * 12 + sorted_pcs[mod_idx]
    if abs(steps) == 2 and abs(target_midi - source_midi) < 3:
        target_idx -= 1
        oct_delta, mod_idx = divmod(target_idx, n)
        target_midi = (first_oct + oct_delta) * 12 + sorted_pcs[mod_idx]
    return target_midi


def compute_harmony_shift(
    source_midi: int,
    interval: IntervalSpec | str,
    scale: Scale | str,
    chord: Chord | str | None = None,
) -> HarmonyResult:
    """Compute semitone shift and target MIDI pitch for a source note."""
    iv_spec = parse_interval(interval) if isinstance(interval, str) else interval
    scale_obj = parse_scale(scale) if isinstance(scale, str) else scale
    chord_obj = parse_chord(chord) if isinstance(chord, str) else chord

    if iv_spec.semitones is not None:
        semitones = iv_spec.semitones
        target_midi = source_midi + semitones
        return HarmonyResult(
            semitones=semitones,
            target_midi=target_midi,
            badge=interval_badge(semitones),
            reason=f"fixed {semitones:+d}st",
        )

    if iv_spec.steps is None:
        raise ValueError(f"Invalid interval specification: {iv_spec.raw!r}")
    if iv_spec.steps != 0 and len(scale_obj.pitch_classes) != 7:
        raise ValueError(
            f"Diatonic interval {iv_spec.raw!r} requires a 7-note scale, got "
            f"{len(scale_obj.pitch_classes)}-note scale {scale_obj.name!r}. Pass a 7-note --scale "
            "(e.g. 'G major') or a fixed semitone interval (e.g. '+4st' or 'M3')."
        )

    if chord_obj is not None:
        active_pcs = adapt_scale_to_chord(scale_obj, chord_obj)
        context_label = f"{scale_obj.name} ({chord_obj.symbol})"
    else:
        active_pcs = tuple(sorted(scale_obj.pitch_classes))
        context_label = scale_obj.name

    target_midi = _step_from_pc(source_midi, iv_spec.steps, active_pcs)
    semitones = target_midi - source_midi
    return HarmonyResult(
        semitones=semitones,
        target_midi=target_midi,
        badge=interval_badge(semitones),
        reason=f"diatonic {iv_spec.raw} in {context_label}",
    )
