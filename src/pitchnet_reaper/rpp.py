"""Pure-Python REAPER .rpp project parser and JSON chord guide loader."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pitchnet_reaper.client import parse_finite_float, reject_non_finite_constant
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


@dataclass(frozen=True)
class TempoPoint:
    """REAPER <TEMPOENVEX> tempo envelope point."""

    pos_sec: float
    bpm: float
    shape: int = 1


@dataclass(frozen=True)
class RppRegion:
    """REAPER timeline region (paired MARKER lines with flags & 1)."""

    region_id: int
    start_sec: float
    end_sec: float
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
    regions: list[RppRegion] = field(default_factory=list)
    tempo_points: list[TempoPoint] = field(default_factory=list)

    @property
    def chord_markers(self) -> list[RppMarker]:
        """Return all timeline markers that represent valid chord symbols."""
        return [m for m in self.markers if m.is_chord]

    def _sorted_tempo_points(self) -> list[TempoPoint]:
        pts = self.tempo_points
        if len(pts) <= 1 or all(pts[i].pos_sec <= pts[i + 1].pos_sec for i in range(len(pts) - 1)):
            return pts
        return sorted(pts, key=lambda p: p.pos_sec)

    def bpm_at(self, sec: float) -> float:
        """Return the project BPM at a given timeline timestamp in seconds."""
        pts = self._sorted_tempo_points()
        if not pts:
            return self.tempo if self.tempo > 0 else 120.0
        if sec <= pts[0].pos_sec:
            return pts[0].bpm
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            if sec < p1.pos_sec:
                dt = p1.pos_sec - p0.pos_sec
                if p0.shape == 0 and dt > 0:
                    slope = (p1.bpm - p0.bpm) / dt
                    return p0.bpm + slope * (sec - p0.pos_sec)
                return p0.bpm
        return pts[-1].bpm

    def sec_to_qn(self, sec: float) -> float:
        """Convert timeline seconds to quarter notes (beats) using tempo_points."""
        pts = self._sorted_tempo_points()
        if not pts:
            bpm = self.tempo if self.tempo > 0 else 120.0
            return sec * bpm / 60.0

        p_first = pts[0]
        if sec <= p_first.pos_sec:
            return sec * p_first.bpm / 60.0

        cur_qn = p_first.pos_sec * p_first.bpm / 60.0
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            dt = p1.pos_sec - p0.pos_sec
            if dt <= 0:
                continue
            if sec <= p1.pos_sec:
                t = sec - p0.pos_sec
                if p0.shape == 0:
                    slope = (p1.bpm - p0.bpm) / dt
                    dqn = (p0.bpm * t + 0.5 * slope * t * t) / 60.0
                else:
                    dqn = (p0.bpm * t) / 60.0
                return cur_qn + dqn
            if p0.shape == 0:
                cur_qn += 0.5 * (p0.bpm + p1.bpm) * dt / 60.0
            else:
                cur_qn += p0.bpm * dt / 60.0

        return cur_qn + (pts[-1].bpm * (sec - pts[-1].pos_sec)) / 60.0

    def qn_to_sec(self, qn: float) -> float:
        """Convert quarter notes (beats) to timeline seconds using tempo_points."""
        pts = self._sorted_tempo_points()
        if not pts:
            bpm = self.tempo if self.tempo > 0 else 120.0
            return qn * 60.0 / bpm

        p_first = pts[0]
        cur_qn = p_first.pos_sec * p_first.bpm / 60.0
        if qn <= cur_qn:
            return qn * 60.0 / p_first.bpm

        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            dt = p1.pos_sec - p0.pos_sec
            if dt <= 0:
                continue
            if p0.shape == 0:
                dqn_seg = 0.5 * (p0.bpm + p1.bpm) * dt / 60.0
            else:
                dqn_seg = p0.bpm * dt / 60.0
            if qn <= cur_qn + dqn_seg:
                rem_qn = qn - cur_qn
                if p0.shape == 0:
                    slope = (p1.bpm - p0.bpm) / dt
                    if abs(slope) < 1e-12:
                        t = 60.0 * rem_qn / p0.bpm
                    else:
                        disc = max(0.0, p0.bpm * p0.bpm + 120.0 * slope * rem_qn)
                        t = (-p0.bpm + math.sqrt(disc)) / slope
                else:
                    t = 60.0 * rem_qn / p0.bpm
                return p0.pos_sec + t
            cur_qn += dqn_seg

        return pts[-1].pos_sec + 60.0 * (qn - cur_qn) / pts[-1].bpm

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
        """Return the active chord marker or region at or immediately before time_sec."""
        best_start = float("-inf")
        best_marker: RppMarker | None = None

        for marker in self.chord_markers:
            if marker.pos_sec <= time_sec + 1e-6 and marker.pos_sec >= best_start:
                best_start = marker.pos_sec
                best_marker = marker

        for region in self.regions:
            if (
                region.chord is not None
                and region.start_sec <= time_sec + 1e-6
                and time_sec < region.end_sec - 1e-6
                and region.start_sec >= best_start
            ):
                best_start = region.start_sec
                best_marker = RppMarker(
                    marker_id=region.region_id,
                    pos_sec=region.start_sec,
                    name=region.name,
                    chord=region.chord,
                )

        return best_marker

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
    """Tokenize a single REAPER .rpp line without POSIX backslash escaping."""
    tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch in ('"', "'", "`"):
            quote = ch
            i += 1
            start = i
            while i < n and line[i] != quote:
                i += 1
            tokens.append(line[start:i])
            if i < n and line[i] == quote:
                i += 1
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def _parse_marker_chord(name: str) -> Chord | None:
    """Extract a Chord from a REAPER marker label like 'G', 'CHORD:Am7', or '[D/F#]'."""
    text = name.strip()
    if not text:
        return None
    if text.lower().startswith("chord:"):
        return try_parse_chord(text.split(":", 1)[1].strip(), strict_markers=False)
    if text.startswith("[") and text.endswith("]"):
        return try_parse_chord(text[1:-1].strip(), strict_markers=False)
    return try_parse_chord(text, strict_markers=True)


@dataclass
class _MidiTakeState:
    soffs_sec: float = 0.0
    playrate: float = 1.0
    ppq: int = 960
    cum_ticks: int = 0
    source_length_ticks: int = 0
    has_midi: bool = False
    active_notes: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    raw_notes_ticks: list[tuple[int, int, int, int, int]] = field(default_factory=list)


@dataclass
class _MidiItemState:
    position_sec: float = 0.0
    length_sec: float = 0.0
    loop: bool = True
    takes: list[_MidiTakeState] = field(default_factory=lambda: [_MidiTakeState()])
    selected_take_idx: int = 0
    current_take_idx: int = 0


def _finalize_midi_item(item: _MidiItemState, track: RppTrack, project: RppProject) -> None:
    if not (0 <= item.selected_take_idx < len(item.takes)):
        return
    take = item.takes[item.selected_take_idx]
    if not take.has_midi:
        return

    ppq = take.ppq if take.ppq > 0 else 960
    playrate = take.playrate if take.playrate > 0 else 1.0
    if not math.isfinite(item.position_sec):
        return
    item_end_sec = item.position_sec + item.length_sec if item.length_sec > 0 else None
    if item_end_sec is not None and not math.isfinite(item_end_sec):
        return

    for (channel, pitch), (start_tick, vel) in take.active_notes.items():
        end_tick = max(take.source_length_ticks, start_tick + ppq // 4)
        take.raw_notes_ticks.append((pitch, vel, channel, start_tick, end_tick))
    take.active_notes.clear()

    item_start_qn = project.sec_to_qn(item.position_sec)
    local_bpm = project.bpm_at(item.position_sec)
    soffs_qn = take.soffs_sec * local_bpm / 60.0
    if not (math.isfinite(item_start_qn) and math.isfinite(local_bpm) and math.isfinite(soffs_qn)):
        return

    def _tick_to_sec(tick: int) -> float:
        try:
            raw_qn = tick / ppq
            timeline_qn = item_start_qn + (raw_qn - soffs_qn) / playrate
            return project.qn_to_sec(timeline_qn)
        except OverflowError:
            return float("nan")

    if item.loop and item_end_sec is not None and take.source_length_ticks > 0:
        loop_iterations = 10000
    else:
        loop_iterations = 1

    for k in range(loop_iterations):
        try:
            loop_offset_ticks = k * take.source_length_ticks
        except OverflowError:
            break
        if k > 0 and item_end_sec is not None:
            loop_start_sec = _tick_to_sec(loop_offset_ticks)
            if not math.isfinite(loop_start_sec) or loop_start_sec >= item_end_sec - 1e-9:
                break
        for pitch, vel, channel, start_tick, end_tick in take.raw_notes_ticks:
            try:
                start_sec = _tick_to_sec(start_tick + loop_offset_ticks)
                end_sec = _tick_to_sec(end_tick + loop_offset_ticks)
            except OverflowError:
                continue
            if not (math.isfinite(start_sec) and math.isfinite(end_sec)) or end_sec <= start_sec:
                continue
            if item_end_sec is not None:
                if start_sec >= item_end_sec or end_sec <= item.position_sec:
                    continue
                clipped_start = max(start_sec, item.position_sec)
                clipped_end = min(end_sec, item_end_sec)
            else:
                clipped_start = start_sec
                clipped_end = end_sec
            dur_sec = clipped_end - clipped_start
            if not math.isfinite(dur_sec) or dur_sec <= 1e-9:
                continue
            track.midi_notes.append(
                MidiNote(
                    pitch=pitch,
                    velocity=vel,
                    channel=channel,
                    start_sec=clipped_start,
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
    open_regions: dict[int, tuple[float, str]] = {}

    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        if stripped.startswith("<"):
            tokens = _tokenize_rpp_line(stripped[1:])
            tag = tokens[0].upper() if tokens else ""
            parent_tag = chunk_stack[-1] if chunk_stack else ""
            if tag == "TRACK" and len(chunk_stack) == 1 and parent_tag == "REAPER_PROJECT":
                current_track = RppTrack(index=len(project.tracks) + 1)
                project.tracks.append(current_track)
            elif tag == "ITEM" and current_track is not None and parent_tag == "TRACK":
                current_item = _MidiItemState()
            elif (
                tag == "SOURCE"
                and len(tokens) >= 2
                and tokens[1].upper() == "MIDI"
                and current_item is not None
                and parent_tag == "ITEM"
            ):
                in_midi_source = True
                take = current_item.takes[current_item.current_take_idx]
                take.cum_ticks = 0
                take.active_notes.clear()
                take.raw_notes_ticks.clear()
                take.source_length_ticks = 0
                take.has_midi = True
            elif (
                in_midi_source
                and parent_tag == "SOURCE"
                and tag in ("X", "XM")
                and current_item is not None
                and len(tokens) >= 2
            ):
                try:
                    delta_x = int(tokens[1])
                    if delta_x >= 0:
                        current_item.takes[current_item.current_take_idx].cum_ticks += delta_x
                except ValueError:
                    pass
            chunk_stack.append(tag)
            continue

        if stripped == ">":
            if not chunk_stack:
                continue
            closed = chunk_stack.pop()
            if closed == "SOURCE" and in_midi_source and current_item is not None:
                take = current_item.takes[current_item.current_take_idx]
                if take.source_length_ticks == 0:
                    take.source_length_ticks = take.cum_ticks
                in_midi_source = False
            elif closed == "ITEM" and current_item is not None and current_track is not None:
                _finalize_midi_item(current_item, current_track, project)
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
                    tempo_val = float(tokens[1])
                    if math.isfinite(tempo_val) and tempo_val > 0:
                        project.tempo = tempo_val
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
                if not math.isfinite(pos_sec):
                    continue
                flags = 0
                if len(tokens) >= 5:
                    try:
                        flags = int(tokens[4])
                    except ValueError:
                        flags = 0
                if flags & 1:
                    if marker_id in open_regions:
                        start_sec, start_name = open_regions.pop(marker_id)
                        r_start = min(start_sec, pos_sec)
                        r_end = max(start_sec, pos_sec)
                        project.regions.append(
                            RppRegion(
                                region_id=marker_id,
                                start_sec=r_start,
                                end_sec=r_end,
                                name=start_name,
                                chord=_parse_marker_chord(start_name),
                            )
                        )
                    else:
                        open_regions[marker_id] = (pos_sec, name)
                else:
                    project.markers.append(
                        RppMarker(
                            marker_id=marker_id,
                            pos_sec=pos_sec,
                            name=name,
                            chord=_parse_marker_chord(name),
                        )
                    )
            continue

        # Tempo envelope (<TEMPOENVEX> directly under <REAPER_PROJECT>)
        if len(chunk_stack) == 2 and chunk_stack[0] == "REAPER_PROJECT" and chunk_stack[1] == "TEMPOENVEX":
            if key_upper == "PT" and len(tokens) >= 3:
                try:
                    pos_sec = float(tokens[1])
                    bpm = float(tokens[2])
                    shape = int(tokens[3]) if len(tokens) >= 4 else 1
                except ValueError:
                    continue
                if math.isfinite(pos_sec) and math.isfinite(bpm) and bpm > 0:
                    project.tempo_points.append(TempoPoint(pos_sec=pos_sec, bpm=bpm, shape=shape))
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
                    pos_val = float(tokens[1])
                    if math.isfinite(pos_val):
                        current_item.position_sec = pos_val
                except ValueError:
                    pass
            elif key_upper == "LENGTH" and len(tokens) >= 2:
                try:
                    len_val = float(tokens[1])
                    if math.isfinite(len_val) and len_val >= 0:
                        current_item.length_sec = len_val
                except ValueError:
                    pass
            elif key_upper == "LOOP" and len(tokens) >= 2:
                try:
                    current_item.loop = int(tokens[1]) != 0
                except ValueError:
                    pass
            elif key_upper == "TAKE":
                new_take = _MidiTakeState()
                current_item.takes.append(new_take)
                current_item.current_take_idx = len(current_item.takes) - 1
                if "SEL" in [t.upper() for t in tokens[1:]]:
                    current_item.selected_take_idx = current_item.current_take_idx
            elif key_upper == "SOFFS" and len(tokens) >= 2:
                try:
                    soffs_val = float(tokens[1])
                    if math.isfinite(soffs_val):
                        current_item.takes[current_item.current_take_idx].soffs_sec = soffs_val
                except ValueError:
                    pass
            elif key_upper == "PLAYRATE" and len(tokens) >= 2:
                try:
                    rate_val = float(tokens[1])
                    if math.isfinite(rate_val) and rate_val > 0:
                        current_item.takes[current_item.current_take_idx].playrate = rate_val
                except ValueError:
                    pass
            continue

        # MIDI events directly inside <SOURCE MIDI> (nested chunks like <X> are ignored)
        if (
            in_midi_source
            and current_item is not None
            and current_track is not None
            and chunk_stack
            and chunk_stack[-1] == "SOURCE"
        ):
            take = current_item.takes[current_item.current_take_idx]
            if key_upper == "HASDATA" and len(tokens) >= 3:
                try:
                    ppq_val = int(tokens[2])
                    if ppq_val > 0:
                        take.ppq = ppq_val
                except ValueError:
                    pass
            elif key.lower() == "em" and len(tokens) >= 2:
                try:
                    delta_ticks = int(tokens[1])
                except ValueError:
                    continue
                if delta_ticks < 0:
                    continue
                take.cum_ticks += delta_ticks
            elif key in ("E", "e") and len(tokens) >= 4:
                try:
                    delta_ticks = int(tokens[1])
                    status = int(tokens[2], 16)
                    data1 = int(tokens[3], 16)
                    data2 = int(tokens[4], 16) if len(tokens) >= 5 else 0
                except ValueError:
                    continue
                if (
                    delta_ticks < 0
                    or not (0 <= status <= 0xFF)
                    or not (0 <= data1 <= 127)
                    or not (0 <= data2 <= 127)
                ):
                    continue

                take.cum_ticks += delta_ticks
                msg_type = status & 0xF0
                channel = status & 0x0F

                if msg_type == 0xB0 and data1 == 0x7B:
                    take.source_length_ticks = max(take.source_length_ticks, take.cum_ticks)
                elif msg_type == 0x90 and data2 > 0:
                    key_note = (channel, data1)
                    if key_note in take.active_notes:
                        prev_tick, prev_vel = take.active_notes.pop(key_note)
                        take.raw_notes_ticks.append(
                            (data1, prev_vel, channel, prev_tick, take.cum_ticks)
                        )
                    take.active_notes[key_note] = (take.cum_ticks, data2)
                elif msg_type == 0x80 or (msg_type == 0x90 and data2 == 0):
                    key_note = (channel, data1)
                    if key_note in take.active_notes:
                        start_tick, vel = take.active_notes.pop(key_note)
                        take.raw_notes_ticks.append(
                            (data1, vel, channel, start_tick, take.cum_ticks)
                        )

    for marker_id, (start_sec, start_name) in open_regions.items():
        project.regions.append(
            RppRegion(
                region_id=marker_id,
                start_sec=start_sec,
                end_sec=float("inf"),
                name=start_name,
                chord=_parse_marker_chord(start_name),
            )
        )

    project.markers.sort(key=lambda m: (m.pos_sec, m.marker_id))
    project.regions.sort(key=lambda r: (r.start_sec, r.region_id))
    project.tempo_points.sort(key=lambda p: p.pos_sec)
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
        data: Any = json.loads(
            file_path.read_text(encoding="utf-8"),
            parse_float=parse_finite_float,
            parse_constant=reject_non_finite_constant,
        )
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise RppParseError(f"Failed to load chord guide JSON {file_path}: {exc}") from exc

    guide = ChordGuide()
    if isinstance(data, list):
        raw_chords = data
        raw_notes: list[Any] = []
    elif isinstance(data, dict):
        raw_chords = data.get("chords", [])
        raw_notes = data.get("guide_notes", [])
        if "scale" in data and data["scale"] is not None:
            if not isinstance(data["scale"], str) or not data["scale"].strip():
                raise RppParseError(f"'scale' field must be a non-empty string in {file_path}")
            guide.scale = data["scale"].strip()
        if "bpm" in data and data["bpm"] is not None:
            bpm_raw = data["bpm"]
            if not isinstance(bpm_raw, (int, float)) or isinstance(bpm_raw, bool):
                raise RppParseError(f"'bpm' field must be a positive finite number in {file_path}")
            try:
                bpm_val = float(bpm_raw)
            except (ValueError, OverflowError) as exc:
                raise RppParseError(
                    f"'bpm' field must be a positive finite number in {file_path}"
                ) from exc
            if not math.isfinite(bpm_val) or bpm_val <= 0:
                raise RppParseError(f"'bpm' field must be a positive finite number in {file_path}")
            guide.bpm = bpm_val
    else:
        raise RppParseError(f"Chord JSON root must be a list or object: {file_path}")

    if not isinstance(raw_chords, list):
        raise RppParseError(f"'chords' field must be a list in {file_path}")
    if not isinstance(raw_notes, list):
        raise RppParseError(f"'guide_notes' field must be a list in {file_path}")

    for item in raw_chords:
        if not isinstance(item, dict):
            raise RppParseError(f"Chord entry must be an object in {file_path}")
        time_val = item.get("time_sec", item.get("start_sec", item.get("time")))
        symbol = item.get("chord", item.get("symbol", item.get("name")))
        if not isinstance(time_val, (int, float)) or isinstance(time_val, bool):
            raise RppParseError(f"Invalid chord timestamp in {file_path}: {item!r}")
        try:
            time_sec = float(time_val)
        except (ValueError, OverflowError) as exc:
            raise RppParseError(f"Invalid chord timestamp in {file_path}: {item!r}") from exc
        if not math.isfinite(time_sec):
            raise RppParseError(f"Invalid chord timestamp in {file_path}: {item!r}")
        if not isinstance(symbol, str) or not symbol.strip():
            raise RppParseError(f"Invalid chord symbol in {file_path}: {item!r}")
        chord_obj = try_parse_chord(symbol)
        if chord_obj is None:
            raise RppParseError(f"Unrecognized chord symbol {symbol!r} in {file_path}")
        guide.chords.append(ChordEvent(time_sec=time_sec, chord=chord_obj))

    for note_item in raw_notes:
        if not isinstance(note_item, dict):
            raise RppParseError(f"guide_notes entry must be an object in {file_path}: {note_item!r}")
        start_val = note_item.get("time_sec", note_item.get("start_sec", 0.0))
        dur_val = note_item.get("duration_sec", 0.5)
        pitch_val = note_item.get("midi_note", note_item.get("pitch"))
        if not isinstance(pitch_val, int) or isinstance(pitch_val, bool) or not (0 <= pitch_val <= 127):
            raise RppParseError(
                f"Invalid midi_note/pitch in guide_notes entry in {file_path}: {note_item!r}"
            )
        try:
            if (
                isinstance(start_val, bool)
                or isinstance(dur_val, bool)
                or not isinstance(start_val, (int, float))
                or not isinstance(dur_val, (int, float))
            ):
                raise TypeError("timing fields must be numeric")
            vel_raw = note_item.get("velocity", 100)
            chan_raw = note_item.get("channel", 0)
            if not isinstance(vel_raw, int) or isinstance(vel_raw, bool) or not (0 <= vel_raw <= 127):
                raise ValueError("velocity must be an integer in 0..127")
            if not isinstance(chan_raw, int) or isinstance(chan_raw, bool) or not (0 <= chan_raw <= 15):
                raise ValueError("channel must be an integer in 0..15")
            start_sec = float(start_val)
            dur_sec = float(dur_val)
        except (ValueError, TypeError, OverflowError) as exc:
            raise RppParseError(
                f"Invalid guide_notes entry in {file_path}: {note_item!r}"
            ) from exc
        if (
            not math.isfinite(start_sec)
            or not math.isfinite(dur_sec)
            or not math.isfinite(start_sec + dur_sec)
            or dur_sec < 0
        ):
            raise RppParseError(
                f"Non-finite or negative timing in guide_notes entry in {file_path}: {note_item!r}"
            )
        guide.guide_notes.append(
            MidiNote(
                pitch=pitch_val,
                velocity=vel_raw,
                channel=chan_raw,
                start_sec=start_sec,
                duration_sec=dur_sec,
                track_index=0,
                track_name=str(note_item.get("track_name", "Guide")),
            )
        )

    guide.chords.sort(key=lambda c: c.time_sec)
    guide.guide_notes.sort(key=lambda n: (n.start_sec, n.pitch))
    return guide
