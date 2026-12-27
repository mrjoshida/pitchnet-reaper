"""Tests for music theory helpers: scales, chords, intervals, and chord-aware harmony."""

from __future__ import annotations

import pytest

from pitchnet_reaper.theory import (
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

    assert try_parse_chord("Verse 1") is None
    assert try_parse_chord("Bridge") is None
    assert try_parse_chord("Chorus") is None


def test_interval_parsing() -> None:
    assert parse_interval("3rd").steps == 2
    assert parse_interval("+3rd").steps == 2
    assert parse_interval("-3rd").steps == -2
    assert parse_interval("3rd below").steps == -2
    assert parse_interval("5th above").steps == 4
    assert parse_interval("6th").steps == 5
    assert parse_interval("8ve").semitones == 12
    assert parse_interval("octave below").semitones == -12
    assert parse_interval("+4st").semitones == 4
    assert parse_interval("-3st").semitones == -3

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
