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

        # 1. pitchnet-reaper ls discovers both live C++ instances
        ls_res = runner.invoke(
            main, ["ls", "--instances-dir", str(instances_dir), "--json"]
        )
        assert ls_res.exit_code == 0, ls_res.output
        ls_data = json.loads(ls_res.output)
        tracks = {inst["track_name"] for inst in ls_data["instances"]}
        assert tracks == {"Lead Vox", "Harmony High"}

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
        after_harm = runner.invoke(
            main,
            ["inspect", "--track", "Harmony High", "--instances-dir", str(instances_dir), "--json"],
        )
        assert after_harm.exit_code == 0, after_harm.output
        harm_notes = json.loads(after_harm.output)["notes"]
        assert [n["midi_note"] for n in harm_notes[:3]] == [71, 72, 74]

        # 4. pitchnet-reaper tighten pushes real POST /notes/quantize to Lead Vox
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
        assert tight_data["response"]["notes_modified"] == 3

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
            proc.stdin.write("\n")
            proc.stdin.flush()
        proc.wait(timeout=10)

    assert proc.returncode == 0
    # Confirm C++ destructor removed all descriptor files cleanly on shutdown
    assert list(instances_dir.glob("*.json")) == []
