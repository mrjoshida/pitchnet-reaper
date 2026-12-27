"""Pure-Python REAPER .rpp project parser and JSON chord guide loader."""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pitchnet_reaper.theory import Chord, try_parse_chord


class RppParseError(Exception):
    """Raised when an .rpp or chord guide file cannot be parsed."""


@dataclass(frozen=True)
class MidiNote:
    """MIDI note extracted from a REAPER <SOURCE MIDI> item."""

    pitch: int
    velocity: int
    channel: int
    start_sec: float
    duration_sec: float
    track_index: int
    track_name: str

    @property
    def end_sec(self) -> float:
        return self.start_sec + self.duration_sec


@dataclass(frozen=True)
class RppMarker:
    """REAPER timeline marker, optionally parsed as a chord symbol."""

    marker_id: int
    pos_sec: float
    name: str
    chord: Chord | None = None

    @property
    def is_chord(self) -> bool:
        return self.chord is not None


@dataclass
class RppTrack:
    """REAPER project track with 1-based index, name, and MIDI notes."""

    index: int
    name: str = ""
    midi_notes: list[MidiNote] = field(default_factory=list)


@dataclass
class RppProject:
    """Parsed REAPER .rpp project state."""

    tempo: float = 120.0
    time_sig_num: int = 4
    time_sig_den: int = 4
    tracks: list[RppTrack] = field(default_factory=list)
    markers: list[RppMarker] = field(default_factory=list)

    @property
    def chord_markers(self) -> list[RppMarker]:
        """Return all timeline markers that represent valid chord symbols."""
        return [m for m in self.markers if m.is_chord]

    def find_track(self, name: str) -> RppTrack | None:
        """Find a REAPER track by case-insensitive name."""
        needle = name.strip().lower()
        if not needle:
            return None
        for track in self.tracks:
            if track.name.strip().lower() == needle:
                return track
        return None

    def chord_at(self, time_sec: float) -> RppMarker | None:
        """Return the active chord marker at or immediately before time_sec."""
        chords = sorted(self.chord_markers, key=lambda m: m.pos_sec)
        active: RppMarker | None = None
        for marker in chords:
            if marker.pos_sec <= time_sec + 1e-6:
                active = marker
            else:
                break
        return active

    def midi_notes_at(
        self,
        time_sec: float,
        track_name: str | None = None,
        tolerance_sec: float = 0.02,
    ) -> list[MidiNote]:
        """Return MIDI notes active at time_sec (optionally filtered by track name)."""
        needle = track_name.strip().lower() if track_name else None
        matches: list[MidiNote] = []
        for track in self.tracks:
            if needle is not None and track.name.strip().lower() != needle:
                continue
            for note in track.midi_notes:
                if (note.start_sec - tolerance_sec) <= time_sec <= (note.end_sec + tolerance_sec):
                    matches.append(note)
        matches.sort(key=lambda n: (n.start_sec, n.pitch))
        return matches


@dataclass(frozen=True)
class ChordEvent:
    """Chord entry from a JSON sidecar file."""

    time_sec: float
    chord: Chord


@dataclass
class ChordGuide:
    """Sidecar JSON chord and MIDI guide data."""

    chords: list[ChordEvent] = field(default_factory=list)
    guide_notes: list[MidiNote] = field(default_factory=list)
    scale: str | None = None
    bpm: float | None = None

    def chord_at(self, time_sec: float) -> Chord | None:
        """Return the active chord at or immediately before time_sec."""
        ordered = sorted(self.chords, key=lambda c: c.time_sec)
        active: Chord | None = None
        for entry in ordered:
            if entry.time_sec <= time_sec + 1e-6:
                active = entry.chord
            else:
                break
        return active

    def guide_notes_at(self, time_sec: float, tolerance_sec: float = 0.02) -> list[MidiNote]:
        """Return guide notes active at time_sec."""
        return [
            note
            for note in self.guide_notes
            if (note.start_sec - tolerance_sec) <= time_sec <= (note.end_sec + tolerance_sec)
        ]


def _tokenize_rpp_line(line: str) -> list[str]:
    """Tokenize a single REAPER .rpp line, preserving quoted strings."""
    try:
        lexer = shlex.shlex(line, posix=True)
        lexer.whitespace_split = True
        lexer.quotes = "\"'`"
        lexer.commenters = ""
        return list(lexer)
    except ValueError:
        return line.split()


def _parse_marker_chord(name: str) -> Chord | None:
    """Extract a Chord from a REAPER marker label like 'G', 'CHORD:Am7', or '[D/F#]'."""
    text = name.strip()
    if not text:
        return None
    if text.lower().startswith("chord:"):
        text = text.split(":", 1)[1].strip()
    elif text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    return try_parse_chord(text)


@dataclass
class _MidiItemState:
    position_sec: float = 0.0
    length_sec: float = 0.0
    soffs_sec: float = 0.0
    playrate: float = 1.0
    ppq: int = 960
    cum_ticks: int = 0
    active_notes: dict[tuple[int, int], tuple[float, int]] = field(default_factory=dict)
    completed_notes: list[tuple[int, int, int, float, float]] = field(default_factory=list)


def _ticks_to_timeline_sec(
    cum_ticks: int,
    item: _MidiItemState,
    tempo: float,
) -> float:
    bpm = tempo if tempo > 0 else 120.0
    playrate = item.playrate if item.playrate > 0 else 1.0
    ppq = item.ppq if item.ppq > 0 else 960
    raw_sec = (cum_ticks / ppq) * (60.0 / bpm)
    return item.position_sec + (raw_sec - item.soffs_sec) / playrate


def _finalize_midi_item(item: _MidiItemState, track: RppTrack) -> None:
    item_end = item.position_sec + item.length_sec if item.length_sec > 0 else None
    for (channel, pitch), (start_sec, vel) in item.active_notes.items():
        end_sec = item_end if item_end is not None and item_end > start_sec else start_sec + 0.1
        item.completed_notes.append((pitch, vel, channel, start_sec, end_sec - start_sec))
    item.active_notes.clear()

    for pitch, vel, channel, start_sec, dur_sec in item.completed_notes:
        if dur_sec <= 0:
            continue
        if item_end is not None:
            if start_sec >= item_end or (start_sec + dur_sec) <= item.position_sec:
                continue
            clipped_start = max(start_sec, item.position_sec)
            clipped_end = min(start_sec + dur_sec, item_end)
            dur_sec = clipped_end - clipped_start
            start_sec = clipped_start
            if dur_sec <= 0:
                continue
        track.midi_notes.append(
            MidiNote(
                pitch=pitch,
                velocity=vel,
                channel=channel,
                start_sec=start_sec,
                duration_sec=dur_sec,
                track_index=track.index,
                track_name=track.name,
            )
        )


def parse_rpp_text(content: str) -> RppProject:
    """Parse REAPER .rpp project text into an RppProject object."""
    project = RppProject()
    chunk_stack: list[str] = []
    current_track: RppTrack | None = None
    current_item: _MidiItemState | None = None
    in_midi_source = False

    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        if stripped.startswith("<"):
            tokens = _tokenize_rpp_line(stripped[1:])
            tag = tokens[0].upper() if tokens else ""
            chunk_stack.append(tag)
            if tag == "TRACK" and len(chunk_stack) == 2:
                current_track = RppTrack(index=len(project.tracks) + 1)
                project.tracks.append(current_track)
            elif tag == "ITEM" and current_track is not None:
                current_item = _MidiItemState()
            elif tag == "SOURCE" and len(tokens) >= 2 and tokens[1].upper() == "MIDI":
                if current_item is not None:
                    in_midi_source = True
            continue

        if stripped == ">":
            if not chunk_stack:
                continue
            closed = chunk_stack.pop()
            if closed == "SOURCE" and in_midi_source:
                in_midi_source = False
            elif closed == "ITEM" and current_item is not None and current_track is not None:
                _finalize_midi_item(current_item, current_track)
                current_item = None
            elif closed == "TRACK" and len(chunk_stack) == 1:
                current_track = None
            continue

        tokens = _tokenize_rpp_line(stripped)
        if not tokens:
            continue
        key = tokens[0]
        key_upper = key.upper()

        # Project-level properties (directly under <REAPER_PROJECT>)
        if len(chunk_stack) == 1 and chunk_stack[0] == "REAPER_PROJECT":
            if key_upper == "TEMPO" and len(tokens) >= 2:
                try:
                    project.tempo = float(tokens[1])
                    if len(tokens) >= 4:
                        project.time_sig_num = int(tokens[2])
                        project.time_sig_den = int(tokens[3])
                except ValueError:
                    pass
            elif key_upper == "MARKER" and len(tokens) >= 4:
                try:
                    marker_id = int(tokens[1])
                    pos_sec = float(tokens[2])
                    name = tokens[3]
                except ValueError:
                    continue
                project.markers.append(
                    RppMarker(
                        marker_id=marker_id,
                        pos_sec=pos_sec,
                        name=name,
                        chord=_parse_marker_chord(name),
                    )
                )
            continue

        # Track properties (directly under <TRACK>)
        if current_track is not None and chunk_stack[-1] == "TRACK":
            if key_upper == "NAME" and len(tokens) >= 2:
                current_track.name = tokens[1]
            continue

        # Item properties (directly under <ITEM>)
        if current_item is not None and chunk_stack[-1] == "ITEM":
            if key_upper == "POSITION" and len(tokens) >= 2:
                try:
                    current_item.position_sec = float(tokens[1])
                except ValueError:
                    pass
            elif key_upper == "LENGTH" and len(tokens) >= 2:
                try:
                    current_item.length_sec = float(tokens[1])
                except ValueError:
                    pass
            elif key_upper == "SOFFS" and len(tokens) >= 2:
                try:
                    current_item.soffs_sec = float(tokens[1])
                except ValueError:
                    pass
            elif key_upper == "PLAYRATE" and len(tokens) >= 2:
                try:
                    current_item.playrate = float(tokens[1])
                except ValueError:
                    pass
            continue

        # MIDI events inside <SOURCE MIDI>
        if in_midi_source and current_item is not None and current_track is not None:
            if key_upper == "HASDATA" and len(tokens) >= 3:
                try:
                    current_item.ppq = int(tokens[2])
                except ValueError:
                    pass
            elif key in ("E", "e") and len(tokens) >= 4:
                try:
                    delta_ticks = int(tokens[1])
                    status = int(tokens[2], 16)
                    data1 = int(tokens[3], 16)
                    data2 = int(tokens[4], 16) if len(tokens) >= 5 else 0
                except ValueError:
                    continue

                current_item.cum_ticks += delta_ticks
                ev_sec = _ticks_to_timeline_sec(
                    current_item.cum_ticks, current_item, project.tempo
                )
                msg_type = status & 0xF0
                channel = status & 0x0F

                if msg_type == 0x90 and data2 > 0:
                    key_note = (channel, data1)
                    if key_note in current_item.active_notes:
                        prev_start, prev_vel = current_item.active_notes.pop(key_note)
                        current_item.completed_notes.append(
                            (data1, prev_vel, channel, prev_start, max(0.0, ev_sec - prev_start))
                        )
                    current_item.active_notes[key_note] = (ev_sec, data2)
                elif msg_type == 0x80 or (msg_type == 0x90 and data2 == 0):
                    key_note = (channel, data1)
                    if key_note in current_item.active_notes:
                        start_sec, vel = current_item.active_notes.pop(key_note)
                        current_item.completed_notes.append(
                            (data1, vel, channel, start_sec, max(0.0, ev_sec - start_sec))
                        )

    project.markers.sort(key=lambda m: (m.pos_sec, m.marker_id))
    return project


def parse_rpp(path: Path | str) -> RppProject:
    """Read and parse a REAPER .rpp file from disk."""
    file_path = Path(path)
    try:
        content = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise RppParseError(f"Failed to read RPP file {file_path}: {exc}") from exc
    return parse_rpp_text(content)


def load_chords_json(path: Path | str) -> ChordGuide:
    """Load chord markers and optional MIDI guide notes from a JSON sidecar file."""
    file_path = Path(path)
    try:
        data: Any = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RppParseError(f"Failed to load chord guide JSON {file_path}: {exc}") from exc

    guide = ChordGuide()
    if isinstance(data, list):
        raw_chords = data
        raw_notes: list[Any] = []
    elif isinstance(data, dict):
        raw_chords = data.get("chords", [])
        raw_notes = data.get("guide_notes", [])
        if isinstance(data.get("scale"), str):
            guide.scale = data["scale"]
        if isinstance(data.get("bpm"), (int, float)) and not isinstance(data.get("bpm"), bool):
            guide.bpm = float(data["bpm"])
    else:
        raise RppParseError(f"Chord JSON root must be a list or object: {file_path}")

    if not isinstance(raw_chords, list):
        raise RppParseError(f"'chords' field must be a list in {file_path}")

    for item in raw_chords:
        if not isinstance(item, dict):
            raise RppParseError(f"Chord entry must be an object in {file_path}")
        time_val = item.get("time_sec", item.get("start_sec", item.get("time")))
        symbol = item.get("chord", item.get("symbol", item.get("name")))
        if not isinstance(time_val, (int, float)) or isinstance(time_val, bool):
            raise RppParseError(f"Invalid chord timestamp in {file_path}: {item!r}")
        if not isinstance(symbol, str) or not symbol.strip():
            raise RppParseError(f"Invalid chord symbol in {file_path}: {item!r}")
        chord_obj = try_parse_chord(symbol)
        if chord_obj is None:
            raise RppParseError(f"Unrecognized chord symbol {symbol!r} in {file_path}")
        guide.chords.append(ChordEvent(time_sec=float(time_val), chord=chord_obj))

    if isinstance(raw_notes, list):
        for note_item in raw_notes:
            if not isinstance(note_item, dict):
                continue
            start_val = note_item.get("time_sec", note_item.get("start_sec", 0.0))
            dur_val = note_item.get("duration_sec", 0.5)
            pitch_val = note_item.get("midi_note", note_item.get("pitch"))
            if isinstance(pitch_val, int) and not isinstance(pitch_val, bool):
                guide.guide_notes.append(
                    MidiNote(
                        pitch=pitch_val,
                        velocity=int(note_item.get("velocity", 100)),
                        channel=int(note_item.get("channel", 0)),
                        start_sec=float(start_val),
                        duration_sec=float(dur_val),
                        track_index=0,
                        track_name=str(note_item.get("track_name", "Guide")),
                    )
                )

    guide.chords.sort(key=lambda c: c.time_sec)
    guide.guide_notes.sort(key=lambda n: (n.start_sec, n.pitch))
    return guide
