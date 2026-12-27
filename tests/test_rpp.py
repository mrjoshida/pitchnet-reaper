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
      LOOP 0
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


def test_load_chords_json_rejects_bad_guide_notes(tmp_path: Path) -> None:
    bad_time = tmp_path / "bad_guide_time.json"
    bad_time.write_text(
        json.dumps(
            {
                "chords": [{"time_sec": 0.0, "chord": "G"}],
                "guide_notes": [{"time_sec": "not_a_number", "duration_sec": 0.5, "midi_note": 67}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RppParseError):
        load_chords_json(bad_time)

    bad_vel = tmp_path / "bad_guide_vel.json"
    bad_vel.write_text(
        json.dumps(
            {
                "chords": [{"time_sec": 0.0, "chord": "G"}],
                "guide_notes": [{"time_sec": 0.0, "duration_sec": 0.5, "midi_note": 67, "velocity": "loud"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RppParseError):
        load_chords_json(bad_vel)

    bad_guide_type = tmp_path / "bad_guide_type.json"
    bad_guide_type.write_text(
        json.dumps({"chords": [], "guide_notes": "oops"}),
        encoding="utf-8",
    )
    with pytest.raises(RppParseError):
        load_chords_json(bad_guide_type)

    bad_pitch = tmp_path / "bad_pitch.json"
    bad_pitch.write_text(
        json.dumps({"chords": [], "guide_notes": [{"time_sec": 0.0, "duration_sec": 0.5, "midi_note": 200}]}),
        encoding="utf-8",
    )
    with pytest.raises(RppParseError):
        load_chords_json(bad_pitch)

    bad_bpm = tmp_path / "bad_bpm.json"
    bad_bpm.write_text(json.dumps({"bpm": -120, "chords": []}), encoding="utf-8")
    with pytest.raises(RppParseError):
        load_chords_json(bad_bpm)


def test_parse_rpp_quoting_and_cue_marker_rejection() -> None:
    rpp_text = """<REAPER_PROJECT 0.1 "7.22"
  TEMPO 120 4 4
  MARKER 1 0.0 "a" 0
  MARKER 2 1.0 "b" 0
  MARKER 3 2.0 "am" 0
  MARKER 4 3.0 "Go" 0
  MARKER 5 4.0 "Do" 0
  MARKER 6 5.0 "CHORD:Am" 0
  <TRACK
    NAME O'Connor's
  >
  <TRACK
    NAME Vox\\Harmony
  >
  <TRACK
    NAME 'Lead "A"'
  >
  <TRACK
    NAME `A 'B' "C"`
  >
>
"""
    project = parse_rpp_text(rpp_text)
    assert [t.name for t in project.tracks] == [
        "O'Connor's",
        "Vox\\Harmony",
        'Lead "A"',
        'A \'B\' "C"',
    ]
    assert [m.chord.symbol for m in project.chord_markers if m.chord is not None] == ["Am"]


def test_parse_rpp_tempoenvex_step_and_linear_ramp() -> None:
    rpp_text = """<REAPER_PROJECT 0.1 "7.22"
  TEMPO 120 4 4
  <TEMPOENVEX
    PT 0 120 0
    PT 4 180 1
    PT 6 90 1
  >
  <TRACK
    NAME "Piano"
    <ITEM
      POSITION 4.0
      LENGTH 4.0
      LOOP 0
      <SOURCE MIDI
        HASDATA 1 960 QN
        E 0 90 43 64
        E 960 80 43 00
      >
    >
  >
>
"""
    project = parse_rpp_text(rpp_text)
    # 0..4s linear ramp 120->180 BPM: avg 150 BPM -> 10.0 QN at 4.0s
    assert project.sec_to_qn(0.0) == pytest.approx(0.0)
    assert project.sec_to_qn(2.0) == pytest.approx(4.5)
    assert project.sec_to_qn(4.0) == pytest.approx(10.0)
    # 4..6s step at 180 BPM -> +6.0 QN = 16.0 QN at 6.0s
    assert project.sec_to_qn(6.0) == pytest.approx(16.0)
    # After 6s step at 90 BPM -> +1.5 QN per second
    assert project.sec_to_qn(8.0) == pytest.approx(19.0)

    # Exact inverse round-trip
    for sec in (0.0, 1.0, 2.0, 3.5, 4.0, 5.2, 6.0, 7.5):
        qn = project.sec_to_qn(sec)
        assert project.qn_to_sec(qn) == pytest.approx(sec, abs=1e-9)

    piano = project.find_track("Piano")
    assert piano is not None
    assert len(piano.midi_notes) == 1
    # Note starts at 4.0s (180 BPM -> 1 QN = 1/3 sec)
    assert piano.midi_notes[0].start_sec == pytest.approx(4.0)
    assert piano.midi_notes[0].duration_sec == pytest.approx(1.0 / 3.0)


def test_parse_rpp_muted_events_x_chunks_loop_and_multitake() -> None:
    rpp_text = """<REAPER_PROJECT 0.1 "7.22"
  TEMPO 120 4 4
  <TRACK
    NAME "MutedAndX"
    <ITEM
      POSITION 0.0
      LENGTH 4.0
      LOOP 0
      <SOURCE MIDI
        HASDATA 1 960 QN
        Em 960 90 3C 64
        Em 960 80 3C 00
        <X 960
          E 0 90 3E 64
          E 960 80 3E 00
          FF 03 04 54 65 73 74
        >
        E 0 90 43 64
        E 960 80 43 00
      >
    >
  >
  <TRACK
    NAME "Looped"
    <ITEM
      POSITION 0.0
      LENGTH 2.5
      LOOP 1
      <SOURCE MIDI
        HASDATA 1 960 QN
        E 0 90 40 64
        E 960 80 40 00
        E 960 b0 7b 00
      >
    >
  >
  <TRACK
    NAME "MultiTake"
    <ITEM
      POSITION 0.0
      LENGTH 2.0
      LOOP 0
      SOFFS 0.0
      <SOURCE MIDI
        HASDATA 1 960 QN
        E 0 90 3C 70
        E 960 80 3C 00
      >
      TAKE SEL
      SOFFS 0.5
      <SOURCE MIDI
        HASDATA 1 960 QN
        E 960 90 48 64
        E 960 80 48 00
      >
    >
  >
>
"""
    project = parse_rpp_text(rpp_text)

    # Muted Em (1920 ticks) + <X 960> (960 ticks) = 2880 ticks = 1.5s at 120 BPM
    muted_x = project.find_track("MutedAndX")
    assert muted_x is not None
    assert len(muted_x.midi_notes) == 1
    assert muted_x.midi_notes[0].pitch == 0x43
    assert muted_x.midi_notes[0].start_sec == pytest.approx(1.5)
    assert muted_x.midi_notes[0].duration_sec == pytest.approx(0.5)

    # Looped: 1920-tick (1.0s) source unrolled across 2.5s item -> starts at 0.0, 1.0, 2.0 (clipped to 0.5s)
    looped = project.find_track("Looped")
    assert looped is not None
    assert [(n.start_sec, n.duration_sec) for n in looped.midi_notes] == [
        pytest.approx((0.0, 0.5)),
        pytest.approx((1.0, 0.5)),
        pytest.approx((2.0, 0.5)),
    ]

    # Omitted LOOP line also defaults to LOOP 1 in REAPER
    default_loop_proj = parse_rpp_text(
        """<REAPER_PROJECT 0.1 "7.22"
          TEMPO 120 4 4
          <TRACK
            NAME "DefaultLoop"
            <ITEM
              POSITION 0.0
              LENGTH 2.0
              <SOURCE MIDI
                HASDATA 1 960 QN
                E 0 90 40 64
                E 960 80 40 00
                E 960 b0 7b 00
              >
            >
          >
        >"""
    )
    dl_track = default_loop_proj.find_track("DefaultLoop")
    assert dl_track is not None
    assert [(n.start_sec, n.duration_sec) for n in dl_track.midi_notes] == [
        pytest.approx((0.0, 0.5)),
        pytest.approx((1.0, 0.5)),
    ]

    # MultiTake: Take 2 is SEL with SOFFS=0.5s; note starts at 960 ticks (0.5s) -> timeline 0.0s, pitch 0x48 (72)
    mt = project.find_track("MultiTake")
    assert mt is not None
    assert len(mt.midi_notes) == 1
    assert mt.midi_notes[0].pitch == 72
    assert mt.midi_notes[0].start_sec == pytest.approx(0.0)
    assert mt.midi_notes[0].duration_sec == pytest.approx(0.5)


def test_parse_rpp_regions_and_chord_at() -> None:
    rpp_text = """<REAPER_PROJECT 0.1 "7.22"
  TEMPO 120 4 4
  MARKER 1 0.0 "G" 0
  MARKER 10 2.0 "Em7" 1
  MARKER 10 4.0 "" 1
  MARKER 11 4.0 "Chorus" 1
  MARKER 11 6.0 "" 1
>
"""
    project = parse_rpp_text(rpp_text)
    assert len(project.markers) == 1
    assert len(project.regions) == 2
    assert project.regions[0].name == "Em7"
    assert project.regions[0].start_sec == pytest.approx(2.0)
    assert project.regions[0].end_sec == pytest.approx(4.0)

    assert project.chord_at(1.0).chord.symbol == "G"
    assert project.chord_at(2.5).chord.symbol == "Em7"
    # After Em7 region ends at 4.0, falls back to marker G (Chorus region is non-chord)
    assert project.chord_at(4.5).chord.symbol == "G"


def test_parse_rpp_non_finite_floats_and_empty_chords_scale(tmp_path: Path) -> None:
    rpp_text = """<REAPER_PROJECT 0.1 "7.22"
  TEMPO nan 4 4
  MARKER 1 nan "G" 0
  MARKER 2 0.0 "C" 0
  <TRACK
    NAME "Safe"
    <ITEM
      POSITION inf
      LENGTH inf
      LOOP 1
      SOFFS nan
      PLAYRATE nan
      <SOURCE MIDI
        HASDATA 1 960 QN
        E 0 90 3C 80
        E 960 80 3C 00
        E 960 b0 7b 00
      >
    >
  >
>
"""
    project = parse_rpp_text(rpp_text)
    assert project.tempo == pytest.approx(120.0)
    assert [m.name for m in project.markers] == ["C"]

    empty_scale = tmp_path / "empty_scale.json"
    empty_scale.write_text(json.dumps({"scale": "   ", "chords": []}), encoding="utf-8")
    with pytest.raises(RppParseError, match="non-empty string"):
        load_chords_json(empty_scale)

    deep_chords = tmp_path / "deep_chords.json"
    depth = 1500
    deep_chords.write_text(("[" * depth) + "1" + ("]" * depth), encoding="utf-8")
    with pytest.raises(RppParseError):
        load_chords_json(deep_chords)

    overflow_bpm = tmp_path / "overflow_bpm.json"
    overflow_bpm.write_text('{"bpm": ' + ("9" * 400) + ', "chords": []}', encoding="utf-8")
    with pytest.raises(RppParseError):
        load_chords_json(overflow_bpm)

    # Extreme finite TEMPO / POSITION / SOFFS in .rpp must not produce inf/nan MidiNotes
    extreme_rpp = parse_rpp_text(
        """<REAPER_PROJECT 0.1 "7.22"
  TEMPO 1e308 4 4
  <TRACK
    NAME "Extreme"
    <ITEM
      POSITION 1e308
      LENGTH 1e308
      SOFFS 1e308
      <SOURCE MIDI
        HASDATA 1 960 QN
        E 0 90 3C 80
        E 960 80 3C 00
      >
    >
  >
>
"""
    )
    extreme_track = extreme_rpp.find_track("Extreme")
    assert extreme_track is not None
    assert extreme_track.midi_notes == []

    # 400+ digit MIDI tick delta in .rpp must not raise OverflowError
    huge_tick_rpp = parse_rpp_text(
        "<REAPER_PROJECT 0.1 \"7.22\"\n"
        "  TEMPO 120 4 4\n"
        "  <TRACK\n"
        "    NAME \"HugeTick\"\n"
        "    <ITEM\n"
        "      POSITION 0.0\n"
        "      LENGTH 4.0\n"
        "      <SOURCE MIDI\n"
        "        HASDATA 1 960 QN\n"
        f"        E {'1' + ('0' * 400)} 90 3C 80\n"
        "        E 960 80 3C 00\n"
        "      >\n"
        "    >\n"
        "  >\n"
        ">\n"
    )
    huge_tick_track = huge_tick_rpp.find_track("HugeTick")
    assert huge_tick_track is not None
    assert huge_tick_track.midi_notes == []

    # guide_notes with start_sec=1e308, duration_sec=1e308 (sum -> inf) rejected cleanly
    overflow_span = tmp_path / "overflow_span.json"
    overflow_span.write_text(
        json.dumps(
            {
                "chords": [],
                "guide_notes": [
                    {"start_sec": 1e308, "duration_sec": 1e308, "midi_note": 60}
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RppParseError):
        load_chords_json(overflow_span)

    # Negative delta_ticks and out-of-range MIDI bytes skipped cleanly
    bad_midi_rpp = parse_rpp_text(
        '<REAPER_PROJECT 0.1 "7.22"\n'
        '  TEMPO 120 4 4\n'
        '  <TRACK\n'
        '    NAME "BadMidi"\n'
        '    <ITEM\n'
        '      POSITION 0.0\n'
        '      LENGTH 2.0\n'
        '      LOOP 0\n'
        '      <SOURCE MIDI\n'
        '        HASDATA 1 960 QN\n'
        '        E -10 90 3C 64\n'
        '        E 0 90 123 999\n'
        '        E 0 90 3C 64\n'
        '        E 480 80 3C 00\n'
        '      >\n'
        '    >\n'
        '  >\n'
        '>\n'
    )
    bad_track = bad_midi_rpp.find_track("BadMidi")
    assert bad_track is not None
    assert len(bad_track.midi_notes) == 1
    assert bad_track.midi_notes[0].pitch == 60
    assert bad_track.midi_notes[0].start_sec == pytest.approx(0.0)
