"""Live end-to-end tests against the compiled C++ Spec 1 HttpControlBridge binary."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from pitchnet_reaper.cli import main
from pitchnet_reaper.theory import parse_scale_from_state

CPP_BRIDGE_BIN = Path(
    os.environ.get(
        "PITCHNET_CPP_BRIDGE_BIN",
        "/Volumes/Media/dev/PitchNet/PitchNet/build/tests/HttpControlBridgeTests",
    )
)


def test_phrygian_dominant_scale_parity() -> None:
    scale = parse_scale_from_state("E", "phrygian_dominant")
    assert scale.root_pc == 4
    assert scale.pitch_classes == (4, 5, 8, 9, 11, 0, 2)


@pytest.mark.skipif(
    not CPP_BRIDGE_BIN.is_file(),
    reason="Compiled C++ HttpControlBridgeTests binary not found",
)
def test_cli_against_live_cpp_bridge(tmp_path: Path) -> None:
    instances_dir = tmp_path / "instances"
    instances_dir.mkdir()

    proc = subprocess.Popen(
        [str(CPP_BRIDGE_BIN), "--serve", str(instances_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        assert ready_line.startswith("READY "), f"Unexpected startup output: {ready_line!r}"

        runner = CliRunner()

        # 1. pitchnet-reaper ls discovers all 4 live C++ instances
        ls_res = runner.invoke(
            main, ["ls", "--instances-dir", str(instances_dir), "--json"]
        )
        assert ls_res.exit_code == 0, ls_res.output
        ls_data = json.loads(ls_res.output)
        tracks = {inst["track_name"] for inst in ls_data["instances"]}
        assert tracks == {"Lead Vox", "Harmony High", "Breath Only", "Pentatonic Track"}

        # 2. pitchnet-reaper inspect reads live state + notes from C++ bridge
        insp_res = runner.invoke(
            main,
            ["inspect", "--track", "Lead Vox", "--instances-dir", str(instances_dir), "--json"],
        )
        assert insp_res.exit_code == 0, insp_res.output
        insp_data = json.loads(insp_res.output)
        assert insp_data["state"]["key"] == "G"
        assert insp_data["state"]["scale"] == "major"
        assert len(insp_data["notes"]) == 4
        assert insp_data["notes"][3]["is_breath_or_sibilant"] is True

        # 3. pitchnet-reaper harmonize pushes real batch POST /notes/edit to Harmony High
        harm_res = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Lead Vox",
                "--dst",
                "Harmony High",
                "--interval",
                "3rd",
                "--scale",
                "G major",
                "--instances-dir",
                str(instances_dir),
                "--json",
            ],
        )
        assert harm_res.exit_code == 0, harm_res.output
        harm_data = json.loads(harm_res.output)
        assert harm_data["response"]["ok"] is True
        assert harm_data["response"]["notes_modified"] == 3  # skips breath note #4

        # Verify Harmony High notes actually shifted in C++ Project: G4->B4 (71), A4->C5 (72), B4->D5 (74)
        # and non-zero cents_offset landed accurately on exact target pitch (within 0.5 cents).
        after_harm = runner.invoke(
            main,
            ["inspect", "--track", "Harmony High", "--instances-dir", str(instances_dir), "--json"],
        )
        assert after_harm.exit_code == 0, after_harm.output
        harm_notes = json.loads(after_harm.output)["notes"]
        assert [n["midi_note"] for n in harm_notes[:3]] == [71, 72, 74]
        for note in harm_notes[:3]:
            assert abs(note["cents_offset"]) < 0.5

        # 3b. pitchnet-reaper harmonize rejects non-heptatonic 'chromatic' scale (explicit & from /state)
        chrom_res = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Lead Vox",
                "--dst",
                "Harmony High",
                "--interval",
                "3rd",
                "--scale",
                "chromatic",
                "--instances-dir",
                str(instances_dir),
                "--json",
            ],
        )
        assert chrom_res.exit_code == 1
        assert "7-note scale" in json.loads(chrom_res.stderr)["error"]

        pent_state_res = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Pentatonic Track",
                "--dst",
                "Pentatonic Track",
                "--interval",
                "3rd",
                "--instances-dir",
                str(instances_dir),
                "--json",
            ],
        )
        assert pent_state_res.exit_code == 1
        assert "7-note scale" in json.loads(pent_state_res.stderr)["error"]

        # 3c. pitchnet-reaper tighten on an all-breath track MUST skip POST /notes/quantize
        breath_tight = runner.invoke(
            main,
            [
                "tighten",
                "--track",
                "Breath Only",
                "--center",
                "100",
                "--drift",
                "80",
                "--instances-dir",
                str(instances_dir),
                "--json",
            ],
        )
        assert breath_tight.exit_code == 0, breath_tight.output
        breath_data = json.loads(breath_tight.output)
        assert breath_data["skipped"] is True
        assert breath_data["response"] is None

        breath_after = runner.invoke(
            main,
            ["inspect", "--track", "Breath Only", "--instances-dir", str(instances_dir), "--json"],
        )
        assert breath_after.exit_code == 0, breath_after.output
        for bnote in json.loads(breath_after.output)["notes"]:
            assert abs(bnote["pitch_drift"] - 1.0) < 0.01

        # 4. pitchnet-reaper tighten (with --note-ids omitted) targets only voiced notes (3, skipping breath #4)
        tight_res = runner.invoke(
            main,
            [
                "tighten",
                "--track",
                "Lead Vox",
                "--center",
                "100",
                "--drift",
                "60",
                "--instances-dir",
                str(instances_dir),
                "--json",
            ],
        )
        assert tight_res.exit_code == 0, tight_res.output
        tight_data = json.loads(tight_res.output)
        assert tight_data["response"]["ok"] is True
        assert tight_data["request"]["note_ids"] == [1, 2, 3]
        assert tight_data["response"]["notes_modified"] == 3

        # Invalid out-of-range --center is rejected before hitting the bridge
        bad_tight = runner.invoke(
            main,
            [
                "tighten",
                "--track",
                "Lead Vox",
                "--center",
                "150",
                "--instances-dir",
                str(instances_dir),
            ],
        )
        assert bad_tight.exit_code != 0

        after_tight = runner.invoke(
            main,
            ["inspect", "--track", "Lead Vox", "--instances-dir", str(instances_dir), "--json"],
        )
        assert after_tight.exit_code == 0, after_tight.output
        tight_notes = json.loads(after_tight.output)["notes"]
        for note in tight_notes[:3]:
            assert abs(note["cents_offset"]) < 0.5
            assert abs(note["pitch_drift"] - 0.4) < 0.02
    finally:
        if proc.stdin is not None:
            try:
                proc.stdin.write("\n")
                proc.stdin.flush()
            except OSError:
                pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    assert proc.returncode == 0
    # Confirm C++ destructor removed all descriptor files cleanly on shutdown
    assert list(instances_dir.glob("*.json")) == []


@pytest.mark.skipif(
    not CPP_BRIDGE_BIN.is_file(),
    reason="Compiled C++ HttpControlBridgeTests binary not found",
)
def test_cli_disambiguates_live_cpp_bridge_with_stub(tmp_path: Path) -> None:
    instances_dir = tmp_path / "instances_stub"
    instances_dir.mkdir()

    proc = subprocess.Popen(
        [str(CPP_BRIDGE_BIN), "--serve", "--with-stub", str(instances_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        assert ready_line.startswith("READY "), f"Unexpected startup output: {ready_line!r}"

        runner = CliRunner()

        # Default ls hides the secondary ARA playback stub
        ls_default = runner.invoke(
            main, ["ls", "--instances-dir", str(instances_dir), "--json"]
        )
        assert ls_default.exit_code == 0, ls_default.output
        default_insts = json.loads(ls_default.output)["instances"]
        assert len([i for i in default_insts if i["track_name"] == "Lead Vox"]) == 1

        # --all reveals the stub too, and --include-stubs + text table include ROLE/full UUID
        ls_all = runner.invoke(
            main, ["ls", "--all", "--instances-dir", str(instances_dir), "--json"]
        )
        assert ls_all.exit_code == 0, ls_all.output
        all_insts = json.loads(ls_all.output)["instances"]
        lead_entries = [i for i in all_insts if i["track_name"] == "Lead Vox"]
        assert len(lead_entries) == 2
        assert {i["role"] for i in lead_entries} == {"primary", "ara_playback_stub"}

        ls_inc_txt = runner.invoke(
            main, ["ls", "--include-stubs", "--instances-dir", str(instances_dir)]
        )
        assert ls_inc_txt.exit_code == 0, ls_inc_txt.output
        assert "ROLE" in ls_inc_txt.output
        assert "ara_playback_stub" in ls_inc_txt.output
        for entry in lead_entries:
            assert entry["uuid"] in ls_inc_txt.output

        # inspect, harmonize, and tighten succeed by bare track name without ambiguity error
        insp = runner.invoke(
            main, ["inspect", "--track", "Lead Vox", "--instances-dir", str(instances_dir), "--json"]
        )
        assert insp.exit_code == 0, insp.output
        assert len(json.loads(insp.output)["notes"]) == 4

        tight = runner.invoke(
            main,
            [
                "tighten",
                "--track",
                "Lead Vox",
                "--center",
                "90",
                "--drift",
                "50",
                "--instances-dir",
                str(instances_dir),
                "--json",
            ],
        )
        assert tight.exit_code == 0, tight.output
        assert json.loads(tight.output)["response"]["ok"] is True

        harm = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Lead Vox",
                "--dst",
                "Harmony High",
                "--interval",
                "3rd",
                "--scale",
                "G major",
                "--instances-dir",
                str(instances_dir),
                "--json",
            ],
        )
        assert harm.exit_code == 0, harm.output
        assert json.loads(harm.output)["response"]["ok"] is True

        cap_res = runner.invoke(
            main,
            [
                "capture",
                "--track",
                "Lead Vox",
                "--start-sec",
                "0.5",
                "--end-sec",
                "1.5",
                "--instances-dir",
                str(instances_dir),
                "--json",
            ],
        )
        assert cap_res.exit_code == 0, cap_res.output
        cap_data = json.loads(cap_res.output)
        assert cap_data["ok"] is True
        assert cap_data["sample_rate"] == 48000.0
        assert cap_data["start_sample"] == 24000
        assert cap_data["end_sample"] == 72000
        assert cap_data["response"]["ok"] is True
        assert isinstance(cap_data["response"]["mode"], str) and cap_data["response"]["mode"]
        assert cap_data["response"]["start_sample"] == 24000
        assert cap_data["response"]["end_sample"] == 72000
        assert cap_data["response"]["region_count"] >= 1

        cap_samp_res = runner.invoke(
            main,
            [
                "capture",
                "--track",
                "Lead Vox",
                "--start-sample",
                "48000",
                "--end-sample",
                "96000",
                "--instances-dir",
                str(instances_dir),
                "--json",
            ],
        )
        assert cap_samp_res.exit_code == 0, cap_samp_res.output
        cap_samp_data = json.loads(cap_samp_res.output)
        assert cap_samp_data["start_sample"] == 48000
        assert cap_samp_data["end_sample"] == 96000
        assert cap_samp_data["response"]["ok"] is True
    finally:
        if proc.stdin is not None:
            try:
                proc.stdin.write("\n")
                proc.stdin.flush()
            except OSError:
                pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    assert proc.returncode == 0
    assert list(instances_dir.glob("*.json")) == []
