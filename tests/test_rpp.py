"""Tests for pure-Python REAPER .rpp parsing and JSON chord sidecar loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pitchnet_reaper.rpp import RppParseError, load_chords_json, parse_rpp_text

SAMPLE_RPP = """<REAPER_PROJECT 0.1 "7.22" 1734800000
  TEMPO 120 4 4
  MARKER 1 0 "Intro" 0 0 1 R {00000000}
  MARKER 2 0 G 0 0 1 R {00000001}
  MARKER 3 2.0 "Em7" 0 0 1 R {00000002}
  MARKER 4 4.0 "CHORD:D/F#" 0 0 1 R {00000003}
  MARKER 5 6.0 "Chorus" 0 0 1 R {00000004}
  <TRACK {1111}
    NAME "Lead Vox"
    VOLPAN 1 0 -1 -1 1
  >
  <TRACK {2222}
    NAME "Harmony High"
  >
  <TRACK {3333}
    NAME "Guide Piano"
    <ITEM
      POSITION 1.0
      LENGTH 3.0
      SOFFS 0.0
      PLAYRATE 1 1 0 -1 0 0.0025
      <SOURCE MIDI
        HASDATA 1 960 QN
        E 0 90 43 64
        E 960 80 43 00
        e 960 90 47 50
        e 960 90 47 00
      >
    >
  >
>
"""


def test_parse_rpp_tracks_tempo_and_chord_markers() -> None:
    project = parse_rpp_text(SAMPLE_RPP)
    assert project.tempo == 120.0
    assert project.time_sig_num == 4
    assert project.time_sig_den == 4

    assert [(t.index, t.name) for t in project.tracks] == [
        (1, "Lead Vox"),
        (2, "Harmony High"),
        (3, "Guide Piano"),
    ]
    assert project.find_track("guide piano") is project.tracks[2]

    chord_names = [m.chord.symbol for m in project.chord_markers if m.chord is not None]
    assert chord_names == ["G", "Em7", "D/F#"]

    assert project.chord_at(0.5).chord.symbol == "G"
    assert project.chord_at(2.5).chord.symbol == "Em7"
    assert project.chord_at(5.0).chord.symbol == "D/F#"


def test_parse_rpp_midi_item_notes_timing() -> None:
    project = parse_rpp_text(SAMPLE_RPP)
    piano = project.find_track("Guide Piano")
    assert piano is not None
    assert len(piano.midi_notes) == 2

    # At 120 BPM, 960 ticks (1 QN) = 0.5 seconds, offset by item POSITION=1.0
    n1, n2 = piano.midi_notes
    assert n1.pitch == 0x43  # 67 = G4
    assert n1.start_sec == pytest.approx(1.0)
    assert n1.duration_sec == pytest.approx(0.5)

    assert n2.pitch == 0x47  # 71 = B4 (starts at 1.0 + 1.0 = 2.0, ends at 2.5)
    assert n2.start_sec == pytest.approx(2.0)
    assert n2.duration_sec == pytest.approx(0.5)

    active_at_12 = project.midi_notes_at(1.2)
    assert [n.pitch for n in active_at_12] == [67]
    active_at_22 = project.midi_notes_at(2.2)
    assert [n.pitch for n in active_at_22] == [71]


def test_load_chords_json_list_and_dict_formats(tmp_path: Path) -> None:
    list_file = tmp_path / "chords_list.json"
    list_file.write_text(
        json.dumps([{"time_sec": 0.0, "chord": "G"}, {"time_sec": 2.0, "chord": "E7"}]),
        encoding="utf-8",
    )
    guide = load_chords_json(list_file)
    assert guide.chord_at(0.5).symbol == "G"
    assert guide.chord_at(2.5).symbol == "E7"

    dict_file = tmp_path / "chords_dict.json"
    dict_file.write_text(
        json.dumps(
            {
                "scale": "G major",
                "bpm": 110,
                "chords": [{"time": 0.0, "symbol": "Am7"}],
                "guide_notes": [{"time_sec": 0.5, "duration_sec": 1.0, "midi_note": 69}],
            }
        ),
        encoding="utf-8",
    )
    guide2 = load_chords_json(dict_file)
    assert guide2.scale == "G major"
    assert guide2.bpm == 110.0
    assert guide2.chord_at(1.0).symbol == "Am7"
    assert [n.pitch for n in guide2.guide_notes_at(1.0)] == [69]


def test_load_chords_json_rejects_bad_chord(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"time_sec": 0.0, "chord": "NOT_A_CHORD"}]), encoding="utf-8")
    with pytest.raises(RppParseError):
        load_chords_json(bad)
