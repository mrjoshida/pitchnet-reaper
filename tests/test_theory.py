"""Tests for music theory helpers: scales, chords, intervals, and chord-aware harmony."""

from __future__ import annotations

import pytest

from pitchnet_reaper.theory import (
    IntervalSpec,
    compute_harmony_shift,
    interval_badge,
    midi_to_note_name,
    parse_chord,
    parse_interval,
    parse_note_name,
    parse_scale,
    parse_scale_from_state,
    try_parse_chord,
)


def test_note_and_midi_names() -> None:
    assert parse_note_name("C") == 0
    assert parse_note_name("F#") == 6
    assert parse_note_name("Bb") == 10
    assert parse_note_name("Cb") == 11
    assert parse_note_name("E#") == 5
    assert midi_to_note_name(60) == "C4"
    assert midi_to_note_name(67) == "G4"


def test_scale_parsing_variants() -> None:
    g_maj = parse_scale("G major")
    assert g_maj.root_pc == 7
    assert g_maj.pitch_classes == (7, 9, 11, 0, 2, 4, 6)

    d_dor = parse_scale("D dorian")
    assert d_dor.pitch_classes == (2, 4, 5, 7, 9, 11, 0)

    f_sharp_harm = parse_scale("F# harmonic minor")
    assert f_sharp_harm.root_pc == 6
    assert 5 in f_sharp_harm.pitch_classes  # E# (pc 5) leading tone

    bb_mix = parse_scale("Bb mixolydian")
    assert bb_mix.root_pc == 10
    assert bb_mix.pitch_classes == (10, 0, 2, 3, 5, 7, 8)

    a_pent = parse_scale("A minor pentatonic")
    assert a_pent.pitch_classes == (9, 0, 2, 4, 7)

    chrom = parse_scale("chromatic")
    assert len(chrom.pitch_classes) == 12

    from_state = parse_scale_from_state("F#", "harmonic_minor")
    assert from_state.pitch_classes == f_sharp_harm.pitch_classes


def test_chord_parsing_and_rejection() -> None:
    assert parse_chord("G").pitch_classes == (7, 11, 2)
    assert parse_chord("Em7").pitch_classes == (4, 7, 11, 2)
    slash = parse_chord("D/F#")
    assert slash.root_pc == 2
    assert slash.bass_pc == 6
    assert 6 in slash.pitch_classes

    assert parse_chord("Bm7b5").pitch_classes == (11, 2, 5, 9)
    assert parse_chord("Asus4").pitch_classes == (9, 2, 4)
    assert parse_chord("Cdim").pitch_classes == (0, 3, 6)
    assert parse_chord("Caug").pitch_classes == (0, 4, 8)
    assert parse_chord("Cadd9").pitch_classes == (0, 4, 7, 2)
    assert parse_chord("CMaj7").pitch_classes == (0, 4, 7, 11)
    assert parse_chord("CMin7").pitch_classes == (0, 3, 7, 10)
    assert parse_chord("Cm7(b5)").pitch_classes == (0, 3, 6, 10)
    assert parse_chord("G7(b9)").pitch_classes == (7, 11, 2, 5, 8)
    assert parse_chord("E7(#9)").pitch_classes == (4, 8, 11, 2, 7)
    assert parse_chord("C(add9)").pitch_classes == (0, 4, 7, 2)
    assert parse_chord("CM").pitch_classes == (0, 4, 7)
    assert parse_chord("CM7").pitch_classes == (0, 4, 7, 11)
    assert parse_chord("Cm").pitch_classes == (0, 3, 7)
    assert parse_chord("CMMaj7").pitch_classes == (0, 3, 7, 11)
    assert parse_chord("C7Sus4").pitch_classes == (0, 5, 7, 10)
    assert parse_chord("C7B9").pitch_classes == (0, 4, 7, 10, 1)

    assert try_parse_chord("Verse 1") is None
    assert try_parse_chord("Bridge") is None
    assert try_parse_chord("Chorus") is None
    assert try_parse_chord("a") is None
    assert try_parse_chord("b") is None
    assert try_parse_chord("am") is None
    assert try_parse_chord("go") is None
    assert try_parse_chord("do") is None
    assert try_parse_chord("Go", strict_markers=True) is None
    assert try_parse_chord("Do", strict_markers=True) is None
    assert try_parse_chord("Go", strict_markers=False) is not None
    assert try_parse_chord("Co7", strict_markers=True) is not None


def test_interval_parsing() -> None:
    assert parse_interval("3rd").steps == 2
    assert parse_interval("+3rd").steps == 2
    assert parse_interval("-3rd").steps == -2
    assert parse_interval("3rd below").steps == -2
    assert parse_interval("5th above").steps == 4
    assert parse_interval("6th").steps == 5
    assert parse_interval("1st").steps == 0
    assert parse_interval("1st").semitones is None
    assert parse_interval("21st").steps == 20
    assert parse_interval("+1st").semitones == 1
    assert parse_interval("-1st").semitones == -1
    assert parse_interval("1 st").semitones == 1
    assert parse_interval("4st").semitones == 4
    assert parse_interval("8ve").semitones == 12
    assert parse_interval("8th").semitones == 12
    assert parse_interval("octave below").semitones == -12
    assert parse_interval("+4st").semitones == 4
    assert parse_interval("-3st").semitones == -3
    assert parse_interval("M3 below").semitones == -4
    assert parse_interval("m3 below").semitones == -3
    assert parse_interval("P5 below").semitones == -7
    assert parse_interval("P8").semitones == 12
    assert parse_interval("P8 below").semitones == -12

    with pytest.raises(ValueError):
        parse_interval("nonsense")


def test_diatonic_harmony_above_and_below() -> None:
    # G4 (67) -> B4 (71) = M3 (+4) in G major
    res1 = compute_harmony_shift(67, "3rd", "G major")
    assert res1.target_midi == 71
    assert res1.semitones == 4
    assert res1.badge == "M3"

    # A4 (69) -> C5 (72) = m3 (+3) in G major
    res2 = compute_harmony_shift(69, "3rd", "G major")
    assert res2.target_midi == 72
    assert res2.semitones == 3
    assert res2.badge == "m3"

    # B4 (71) -> D5 (74) = m3 (+3) wrapping octave in G major
    res3 = compute_harmony_shift(71, "3rd", "G major")
    assert res3.target_midi == 74
    assert res3.semitones == 3

    # G4 (67) -> E4 (64) = -m3 (-3) for 3rd below in G major
    res4 = compute_harmony_shift(67, "3rd below", "G major")
    assert res4.target_midi == 64
    assert res4.semitones == -3
    assert res4.badge == "-m3"

    # 8ve and chromatic
    assert compute_harmony_shift(60, "octave", "C major").semitones == 12
    assert compute_harmony_shift(60, "-3st", "C major").semitones == -3
    assert interval_badge(7) == "P5"


def test_chord_aware_adaptation_for_secondary_dominants_and_borrowed_chords() -> None:
    # Secondary dominant E7 in G major: E4 (64) + 3rd -> G#4 (68, M3) instead of G4 (67)
    res_e7 = compute_harmony_shift(64, "3rd", "G major", chord="E7")
    assert res_e7.target_midi == 68
    assert res_e7.semitones == 4
    assert res_e7.badge == "M3"

    # Secondary dominant A7 in G major: A4 (69) + 3rd -> C#5 (73, M3) instead of C5 (72)
    res_a7 = compute_harmony_shift(69, "3rd", "G major", chord="A7")
    assert res_a7.target_midi == 73
    assert res_a7.semitones == 4

    # Borrowed bVII (F major) in G major: D4 (62) + 3rd -> F4 (65, m3) instead of F#4 (66)
    res_f = compute_harmony_shift(62, "3rd", "G major", chord="F")
    assert res_f.target_midi == 65
    assert res_f.semitones == 3


def test_non_heptatonic_scale_and_chromatic_source_third_guards() -> None:
    for scale_spec in ("chromatic", "A minor pentatonic", "C blues", "C whole tone"):
        with pytest.raises(ValueError, match="7-note scale"):
            compute_harmony_shift(60, "3rd", scale_spec)
        # Fixed semitone and unison remain allowed
        assert compute_harmony_shift(60, "+4st", scale_spec).semitones == 4
        assert compute_harmony_shift(60, "1st", scale_spec).semitones == 0

    # Chromatic source note F4 (65) + 3rd in G major should not collapse to G4 (+2st)
    res_up = compute_harmony_shift(65, "3rd", "G major")
    assert res_up.target_midi == 69  # A4
    assert res_up.semitones >= 3

    # Descending chromatic source note C#4 (61) + -3rd in G major should not collapse to B3 (-2st)
    res_down = compute_harmony_shift(61, "-3rd", "G major")
    assert res_down.target_midi == 57  # A3
    assert abs(res_down.semitones) >= 3

    # Non-7-note scale must still be rejected even with a chord containing out-of-scale tones
    with pytest.raises(ValueError, match="7-note scale"):
        compute_harmony_shift(64, "3rd", "A minor pentatonic", chord="E7")

    # Extended chords on valid 7-note scales must keep 7 notes (never grow to 8 and fail)
    res_db13 = compute_harmony_shift(60, "3rd", "C major", chord="Db13")
    assert isinstance(res_db13.target_midi, int)
    res_fs13 = compute_harmony_shift(60, "3rd", "C major", chord="F#13")
    assert isinstance(res_fs13.target_midi, int)

    # Double-negative / conflicting leading sign + trailing direction word rejected
    with pytest.raises(ValueError, match="Cannot combine leading sign"):
        parse_interval("-M3 below")
    with pytest.raises(ValueError, match="Cannot combine leading sign"):
        parse_interval("-3rd below")
    for bad_8vb in ("8vb above", "8vb below", "-8vb"):
        with pytest.raises(ValueError, match="Cannot combine direction with '8vb'"):
            parse_interval(bad_8vb)

    # Malformed IntervalSpec raises ValueError instead of passing tautological assert
    with pytest.raises(ValueError, match="Invalid interval"):
        compute_harmony_shift(60, IntervalSpec(steps=None, semitones=None, raw="bad"), "C major")
