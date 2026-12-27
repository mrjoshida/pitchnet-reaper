"""End-to-end tests for CLI commands and PitchNetClient against a real http.server."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from pitchnet_reaper.cli import main
from pitchnet_reaper.client import BridgeApiError, BridgeConnectionError, PitchNetClient


@dataclass
class MockBridgeState:
    """Mutable state and recorded requests for a mock Spec 1 HTTP bridge."""

    state: dict[str, Any]
    notes: list[dict[str, Any]]
    requests: list[tuple[str, str, Any]] = field(default_factory=list)
    fail_next_status: int | None = None


class _MockPitchNetServer:
    def __init__(self, bridge_state: MockBridgeState) -> None:
        self.bridge_state = bridge_state

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                bridge_state.requests.append(("GET", self.path, None))
                if bridge_state.fail_next_status is not None:
                    code = bridge_state.fail_next_status
                    bridge_state.fail_next_status = None
                    self._send_json(code, {"error": "injected failure"})
                    return
                if self.path == "/state":
                    self._send_json(200, bridge_state.state)
                elif self.path == "/notes":
                    self._send_json(200, bridge_state.notes)
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                payload = json.loads(raw)
                bridge_state.requests.append(("POST", self.path, payload))

                if bridge_state.fail_next_status is not None:
                    code = bridge_state.fail_next_status
                    bridge_state.fail_next_status = None
                    self._send_json(code, {"error": "injected failure"})
                    return

                if self.path == "/notes/edit":
                    ops = payload.get("ops", [])
                    modified_ids: set[int] = set()
                    for op in ops:
                        if op.get("type") == "move_pitch":
                            delta = float(op["value"])
                            for nid in op["ids"]:
                                for note in bridge_state.notes:
                                    if note["id"] == nid:
                                        exact = (
                                            float(note["midi_note"])
                                            + float(note.get("cents_offset", 0.0)) / 100.0
                                            + delta
                                        )
                                        new_midi = round(exact)
                                        note["midi_note"] = new_midi
                                        note["cents_offset"] = round((exact - new_midi) * 100.0, 4)
                                        modified_ids.add(nid)
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "applied_ops": len(ops),
                            "notes_modified": len(modified_ids),
                            "undo_name": "Batch Edit",
                        },
                    )
                elif self.path == "/notes/quantize":
                    note_ids = payload.get("note_ids", [])
                    target_count = (
                        len(bridge_state.notes) if not note_ids else len(note_ids)
                    )
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "notes_modified": target_count,
                            "center_pct": float(payload.get("center_pct", 0.0)),
                            "drift_pct": float(payload.get("drift_pct", 0.0)),
                        },
                    )
                elif self.path == "/capture/regions":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "start_sample": payload.get("start_sample"),
                            "end_sample": payload.get("end_sample"),
                        },
                    )
                else:
                    self._send_json(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _MockPitchNetServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


def _make_note(
    note_id: int,
    start_sec: float,
    duration_sec: float,
    midi_note: int,
    *,
    breath: bool = False,
) -> dict[str, Any]:
    return {
        "id": note_id,
        "start_sec": start_sec,
        "duration_sec": duration_sec,
        "midi_note": midi_note,
        "cents_offset": -8.5,
        "pitch_drift": 12.0,
        "vibrato_depth": 18.0,
        "formant_semitones": 0.0,
        "gain_db": 0.0,
        "is_breath_or_sibilant": breath,
    }


def _write_instance_file(
    instances_dir: Path,
    *,
    uuid: str,
    port: int,
    track_name: str,
    pid: int | None = None,
) -> Path:
    path = instances_dir / f"{uuid}.json"
    path.write_text(
        json.dumps(
            {
                "uuid": uuid,
                "pid": pid if pid is not None else os.getpid(),
                "port": port,
                "track_name": track_name,
                "format": "VST3",
                "sample_rate": 48000.0,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_client_all_five_endpoints_and_errors() -> None:
    bridge = MockBridgeState(
        state={
            "track_name": "Lead Vox",
            "key": "G",
            "scale": "major",
            "bpm": 120.0,
            "playhead_sec": 1.25,
            "region_count": 2,
        },
        notes=[_make_note(1, 0.5, 0.5, 67)],
    )
    with _MockPitchNetServer(bridge) as srv:
        with PitchNetClient(f"http://127.0.0.1:{srv.port}") as client:
            assert client.get_state()["key"] == "G"
            assert client.get_notes()[0]["midi_note"] == 67

            edit_res = client.edit_notes([{"type": "move_pitch", "ids": [1], "value": 4}])
            assert edit_res == {
                "ok": True,
                "applied_ops": 1,
                "notes_modified": 1,
                "undo_name": "Batch Edit",
            }
            assert client.get_notes()[0]["midi_note"] == 71

            q_res = client.quantize_notes([1], [0, 2, 4, 6, 7, 9, 11], 85, 50)
            assert q_res["ok"] is True
            assert q_res["center_pct"] == 85.0

            cap_res = client.capture_regions(0, 480000)
            assert cap_res == {"ok": True, "start_sample": 0, "end_sample": 480000}

            bridge.fail_next_status = 500
            with pytest.raises(BridgeApiError) as exc_info:
                client.get_state()
            assert exc_info.value.status_code == 500

    with PitchNetClient("http://127.0.0.1:1", timeout=0.5) as bad_client:
        with pytest.raises(BridgeConnectionError):
            bad_client.get_state()


def test_cli_ls_inspect_harmonize_and_tighten_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances_dir = tmp_path / "instances"
    instances_dir.mkdir()

    rpp_path = tmp_path / "song.rpp"
    rpp_path.write_text(
        """<REAPER_PROJECT 0.1 "7.22"
  TEMPO 120 4 4
  MARKER 1 0.0 "G" 0
  MARKER 2 2.0 "E7" 0
  <TRACK
    NAME "Lead Vox"
  >
  <TRACK
    NAME "Harmony High"
  >
  <TRACK
    NAME "Guide Piano"
    <ITEM
      POSITION 0.0
      LENGTH 4.0
      <SOURCE MIDI
        HASDATA 1 960 QN
        E 0 90 43 64
        E 1920 80 43 00
      >
    >
  >
>
""",
        encoding="utf-8",
    )

    lead_bridge = MockBridgeState(
        state={
            "track_name": "Lead Vox",
            "key": "G",
            "scale": "major",
            "bpm": 120.0,
            "playhead_sec": 0.0,
            "region_count": 1,
        },
        notes=[
            _make_note(1, 0.2, 0.6, 67),  # G4 under G chord -> +3rd = B4 (+4)
            _make_note(2, 1.0, 0.2, 60, breath=True),  # breath, must be skipped
            _make_note(3, 2.2, 0.6, 64),  # E4 under E7 chord -> +3rd = G#4 (+4)
        ],
    )
    harm_bridge = MockBridgeState(
        state={
            "track_name": "Harmony High",
            "key": "G",
            "scale": "major",
            "bpm": 120.0,
            "playhead_sec": 0.0,
            "region_count": 1,
        },
        notes=[
            _make_note(10, 0.2, 0.6, 67),  # G4 -> target 71 (delta +4)
            _make_note(11, 1.0, 0.2, 60, breath=True),  # breath, skipped
            _make_note(12, 2.2, 0.6, 64),  # E4 -> target 68 (delta +4)
        ],
    )

    runner = CliRunner()
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))

    with _MockPitchNetServer(lead_bridge) as lead_srv, _MockPitchNetServer(harm_bridge) as harm_srv:
        _write_instance_file(
            instances_dir,
            uuid="11111111-1111-1111-1111-111111111111",
            port=lead_srv.port,
            track_name="Lead Vox",
        )
        _write_instance_file(
            instances_dir,
            uuid="22222222-2222-2222-2222-222222222222",
            port=harm_srv.port,
            track_name="Harmony High",
        )
        # Also write one dead descriptor to test --prune-stale
        dead_file = _write_instance_file(
            instances_dir,
            uuid="99999999-9999-9999-9999-999999999999",
            port=59999,
            track_name="Dead Track",
            pid=999997,
        )
        monkeypatch.setattr(
            "pitchnet_reaper.discovery.is_pid_alive",
            lambda pid: pid == os.getpid(),
        )

        # 1. ls --rpp --prune-stale --json
        ls_res = runner.invoke(main, ["ls", "--rpp", str(rpp_path), "--prune-stale", "--json"])
        assert ls_res.exit_code == 0, ls_res.output
        ls_data = json.loads(ls_res.output)
        assert ls_data["pruned_count"] == 1
        assert not dead_file.exists()
        by_name = {inst["track_name"]: inst for inst in ls_data["instances"]}
        assert by_name["Lead Vox"]["rpp_track_index"] == 1
        assert by_name["Harmony High"]["rpp_track_index"] == 2

        # 2. inspect --track "Lead Vox" --rpp ... --json
        insp_res = runner.invoke(
            main, ["inspect", "--track", "Lead Vox", "--rpp", str(rpp_path), "--json"]
        )
        assert insp_res.exit_code == 0, insp_res.output
        insp_data = json.loads(insp_res.output)
        assert insp_data["notes"][0]["chord"] == "G"
        assert insp_data["notes"][0]["guide_notes"][0]["pitch"] == 67
        assert insp_data["notes"][2]["chord"] == "E7"

        # 3. harmonize --dry-run sends NO POST requests
        dry_res = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Lead Vox",
                "--dst",
                "Harmony High",
                "--interval",
                "3rd",
                "--rpp",
                str(rpp_path),
                "--dry-run",
                "--json",
            ],
        )
        assert dry_res.exit_code == 0, dry_res.output
        dry_data = json.loads(dry_res.output)
        assert dry_data["dry_run"] is True
        assert dry_data["response"] is None
        assert not any(method == "POST" for method, _, _ in harm_bridge.requests)

        # 4. harmonize live sends exact POST /notes/edit payload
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
                "--rpp",
                str(rpp_path),
                "--json",
            ],
        )
        assert harm_res.exit_code == 0, harm_res.output
        harm_data = json.loads(harm_res.output)
        assert harm_data["response"]["notes_modified"] == 2
        edit_posts = [
            body for method, path, body in harm_bridge.requests if method == "POST" and path == "/notes/edit"
        ]
        assert len(edit_posts) == 1
        assert edit_posts[0] == {"ops": [{"type": "move_pitch", "ids": [10, 12], "value": 4.085}]}
        assert harm_bridge.notes[0]["midi_note"] == 71  # B4
        assert harm_bridge.notes[0]["cents_offset"] == pytest.approx(0.0)
        assert harm_bridge.notes[2]["midi_note"] == 68  # G#4 (chord-aware E7)
        assert harm_bridge.notes[2]["cents_offset"] == pytest.approx(0.0)

        # 5. tighten sends exact POST /notes/quantize payload
        tight_res = runner.invoke(
            main,
            [
                "tighten",
                "--track",
                "Lead Vox",
                "--center",
                "85",
                "--drift",
                "50",
                "--json",
            ],
        )
        assert tight_res.exit_code == 0, tight_res.output
        tight_data = json.loads(tight_res.output)
        assert tight_data["response"]["notes_modified"] == 2
        q_posts = [
            body
            for method, path, body in lead_bridge.requests
            if method == "POST" and path == "/notes/quantize"
        ]
        assert len(q_posts) == 1
        assert q_posts[0] == {
            "note_ids": [1, 3],
            "scale_pcs": [0, 2, 4, 6, 7, 9, 11],
            "center_pct": 85.0,
            "drift_pct": 50.0,
        }

        # 6. Error handling returns exit_code 1 and JSON error when --json is set
        err_res = runner.invoke(main, ["inspect", "--track", "Missing Track", "--json"])
        assert err_res.exit_code == 1
        err_payload = json.loads(err_res.stderr)
        assert err_payload["ok"] is False
        assert "Missing Track" in err_payload["error"]

        # 7. Same-instance harmonize, tighten --note-ids --dry-run, and text output modes
        ls_txt = runner.invoke(main, ["ls", "--rpp", str(rpp_path)])
        assert ls_txt.exit_code == 0
        assert "Lead Vox" in ls_txt.output
        assert "#1 Lead Vox" in ls_txt.output

        insp_txt = runner.invoke(main, ["inspect", "--track", "Lead Vox", "--rpp", str(rpp_path)])
        assert insp_txt.exit_code == 0
        assert "G4" in insp_txt.output

        self_harm = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Lead Vox",
                "--dst",
                "Lead Vox",
                "--interval",
                "-3rd",
                "--dry-run",
            ],
        )
        assert self_harm.exit_code == 0
        assert "[DRY RUN] Harmonize Lead Vox -> Lead Vox" in self_harm.output
        assert "delta=-2.915st" in self_harm.output

        tight_dry = runner.invoke(
            main,
            [
                "tighten",
                "--track",
                "Lead Vox",
                "--note-ids",
                "1,3",
                "--scale",
                "G major",
                "--dry-run",
                "--json",
            ],
        )
        assert tight_dry.exit_code == 0
        tight_dry_data = json.loads(tight_dry.output)
        assert tight_dry_data["dry_run"] is True
        assert tight_dry_data["request"]["note_ids"] == [1, 3]
        assert tight_dry_data["response"] is None


def test_cli_edge_cases_cents_gap_chromatic_and_tighten_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances_dir = tmp_path / "instances"
    instances_dir.mkdir()
    runner = CliRunner()
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)

    src_note_1 = _make_note(1, 0.0, 0.5, 67)
    src_note_1["cents_offset"] = 12.0
    src_note_2 = _make_note(2, 1.0, 0.5, 67)
    src_note_2["cents_offset"] = -15.0

    src_bridge = MockBridgeState(
        state={
            "track_name": "Lead Vox",
            "key": "",
            "scale": "chromatic",
            "bpm": 120.0,
            "playhead_sec": 0.0,
            "region_count": 1,
        },
        notes=[src_note_1, src_note_2],
    )

    dst_note_1 = _make_note(10, 0.0, 0.5, 66)
    dst_note_1["cents_offset"] = 49.0  # 66.49
    dst_note_2 = _make_note(11, 1.0, 0.5, 66)
    dst_note_2["cents_offset"] = 51.0  # 66.51 (crosses 0.50 rounding boundary!)
    dst_note_far = _make_note(12, 5.0, 0.5, 67)  # gap > 0.25s, must be skipped

    dst_bridge = MockBridgeState(
        state={
            "track_name": "Harmony High",
            "key": "G",
            "scale": "major",
            "bpm": 120.0,
            "playhead_sec": 0.0,
            "region_count": 1,
        },
        notes=[dst_note_1, dst_note_2, dst_note_far],
    )

    breath_bridge = MockBridgeState(
        state={
            "track_name": "Breath Only",
            "key": "G",
            "scale": "major",
            "bpm": 120.0,
            "playhead_sec": 0.0,
            "region_count": 1,
        },
        notes=[_make_note(20, 0.1, 0.2, 60, breath=True)],
    )

    with (
        _MockPitchNetServer(src_bridge) as src_srv,
        _MockPitchNetServer(dst_bridge) as dst_srv,
        _MockPitchNetServer(breath_bridge) as breath_srv,
    ):
        _write_instance_file(
            instances_dir,
            uuid="11111111-1111-1111-1111-111111111111",
            port=src_srv.port,
            track_name="Lead Vox",
        )
        _write_instance_file(
            instances_dir,
            uuid="22222222-2222-2222-2222-222222222222",
            port=dst_srv.port,
            track_name="Harmony High",
        )
        _write_instance_file(
            instances_dir,
            uuid="33333333-3333-3333-3333-333333333333",
            port=breath_srv.port,
            track_name="Breath Only",
        )

        # 1. harmonize rejects default 'chromatic' /state when no --scale is given
        chrom_err = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Lead Vox",
                "--dst",
                "Harmony High",
                "--interval",
                "3rd",
                "--json",
            ],
        )
        assert chrom_err.exit_code == 1
        chrom_payload = json.loads(chrom_err.stderr)
        assert chrom_payload["ok"] is False
        assert "7-note scale" in chrom_payload["error"]

        # 2. harmonize with cents_offset 49.0 vs 51.0 both land cleanly on B4 (71.00) and skip distant note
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
                "--json",
            ],
        )
        assert harm_res.exit_code == 0, harm_res.output
        harm_data = json.loads(harm_res.output)
        assert harm_data["skipped_unaligned"] == [12]
        assert dst_bridge.notes[0]["midi_note"] == 71
        assert dst_bridge.notes[0]["cents_offset"] == pytest.approx(0.0, abs=0.01)
        assert dst_bridge.notes[1]["midi_note"] == 71
        assert dst_bridge.notes[1]["cents_offset"] == pytest.approx(0.0, abs=0.01)
        assert dst_bridge.notes[2]["midi_note"] == 67  # untouched

        # 3. --preserve-src-cents carries source cents onto target pitch
        pres_res = runner.invoke(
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
                "--preserve-src-cents",
                "--json",
            ],
        )
        assert pres_res.exit_code == 0, pres_res.output
        assert dst_bridge.notes[0]["midi_note"] == 71
        assert dst_bridge.notes[0]["cents_offset"] == pytest.approx(12.0, abs=0.01)
        assert dst_bridge.notes[1]["midi_note"] == 71
        assert dst_bridge.notes[1]["cents_offset"] == pytest.approx(-15.0, abs=0.01)

        # 4. tighten on all-breath track does NOT call POST /notes/quantize
        breath_res = runner.invoke(
            main,
            ["tighten", "--track", "Breath Only", "--json"],
        )
        assert breath_res.exit_code == 0, breath_res.output
        breath_data = json.loads(breath_res.output)
        assert breath_data["skipped"] is True
        assert breath_data["response"] is None
        assert not any(
            method == "POST" and path == "/notes/quantize"
            for method, path, _ in breath_bridge.requests
        )

        # 5. tighten --center 500 and NaN values are rejected cleanly
        bad_center = runner.invoke(
            main,
            ["tighten", "--track", "Breath Only", "--center", "500"],
        )
        assert bad_center.exit_code != 0

        nan_center = runner.invoke(
            main,
            ["tighten", "--track", "Breath Only", "--center", "nan", "--json"],
        )
        assert nan_center.exit_code == 1

        nan_gap = runner.invoke(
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
                "--max-gap",
                "nan",
                "--json",
            ],
        )
        assert nan_gap.exit_code == 1

        # 6. inspect --chords error handling returns clean JSON error
        bad_chords = tmp_path / "bad_chords.json"
        bad_chords.write_text("{broken json", encoding="utf-8")
        insp_err = runner.invoke(
            main,
            ["inspect", "--track", "Harmony High", "--chords", str(bad_chords), "--json"],
        )
        assert insp_err.exit_code == 1
        insp_payload = json.loads(insp_err.stderr)
        assert insp_payload["ok"] is False

        # 7. harmonize honors 'scale' from --chords JSON when /state is chromatic and --scale is omitted
        scaled_chords = tmp_path / "scaled_chords.json"
        scaled_chords.write_text(
            json.dumps({"scale": "G major", "chords": [{"time_sec": 0.0, "chord": "G"}]}),
            encoding="utf-8",
        )
        sidecar_res = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Lead Vox",
                "--dst",
                "Harmony High",
                "--interval",
                "3rd",
                "--chords",
                str(scaled_chords),
                "--dry-run",
                "--json",
            ],
        )
        assert sidecar_res.exit_code == 0, sidecar_res.output
        assert json.loads(sidecar_res.output)["scale"] == "G major"

        # 8. --scale overrides guide.scale
        override_res = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Lead Vox",
                "--dst",
                "Harmony High",
                "--interval",
                "3rd",
                "--chords",
                str(scaled_chords),
                "--scale",
                "C major",
                "--dry-run",
                "--json",
            ],
        )
        assert override_res.exit_code == 0, override_res.output
        assert json.loads(override_res.output)["scale"] == "C major"

        # 9. harmonize eagerly rejects non-heptatonic scale even when dst has only breath notes
        empty_dst_res = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Lead Vox",
                "--dst",
                "Breath Only",
                "--interval",
                "3rd",
                "--scale",
                "chromatic",
                "--json",
            ],
        )
        assert empty_dst_res.exit_code == 1
        assert "7-note scale" in json.loads(empty_dst_res.stderr)["error"]


def test_cli_real_http_legacy_stub_disambiguation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify real HTTP /state + /notes probing disambiguates a legacy empty stub sharing PID and track_name."""
    active_state = MockBridgeState(
        state={
            "track_name": "Lead Vox",
            "key": "A#",
            "scale": "minor",
            "bpm": 120.0,
            "playhead_sec": 0.0,
            "region_count": 1,
        },
        notes=[
            {
                "id": 1,
                "start_sec": 0.25,
                "duration_sec": 0.5,
                "midi_note": 58,
                "cents_offset": 0.0,
                "pitch_drift": 1.0,
                "vibrato_depth": 1.0,
                "formant_semitones": 0.0,
                "gain_db": 0.0,
                "is_breath_or_sibilant": False,
            }
        ],
    )
    stub_state = MockBridgeState(
        state={
            "track_name": "Lead Vox",
            "key": "C",
            "scale": "chromatic",
            "bpm": 120.0,
            "playhead_sec": 0.0,
            "region_count": 1,
        },
        notes=[],
    )

    instances_dir = tmp_path / "instances"
    instances_dir.mkdir()
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))

    with _MockPitchNetServer(active_state) as active_srv, _MockPitchNetServer(stub_state) as stub_srv:
        pid = os.getpid()
        (instances_dir / "1111.json").write_text(
            json.dumps(
                {
                    "uuid": "11111111-0000-0000-0000-000000000001",
                    "pid": pid,
                    "port": active_srv.port,
                    "track_name": "Lead Vox",
                    "format": "VST3",
                    "sample_rate": 48000.0,
                }
            ),
            encoding="utf-8",
        )
        (instances_dir / "2222.json").write_text(
            json.dumps(
                {
                    "uuid": "22222222-0000-0000-0000-000000000002",
                    "pid": pid,
                    "port": stub_srv.port,
                    "track_name": "Lead Vox",
                    "format": "VST3",
                    "sample_rate": 48000.0,
                }
            ),
            encoding="utf-8",
        )

        runner = CliRunner()
        res = runner.invoke(main, ["inspect", "--track", "Lead Vox", "--json"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert data["instance"]["port"] == active_srv.port
        assert len(data["notes"]) == 1


def test_cli_disambiguates_unhydrated_playback_archive_shell_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for REAPER 63faa586: playback-only stub with 30-note shell and has_project=False."""
    sample_notes = [
        {
            "id": i,
            "start_sec": 0.25 * i,
            "duration_sec": 0.2,
            "midi_note": 61,
            "cents_offset": 0.0,
            "pitch_drift": 1.0,
            "vibrato_depth": 1.0,
            "formant_semitones": 0.0,
            "gain_db": 0.0,
            "is_breath_or_sibilant": False,
        }
        for i in range(1, 31)
    ]
    primary_state = MockBridgeState(
        state={
            "track_name": "Harmony High",
            "key": "A#",
            "scale": "minor",
            "bpm": 120.0,
            "playhead_sec": 12.0,
            "region_count": 1,
            "role": "primary",
            "ara_bound": True,
            "ara_roles": ["editor_renderer", "editor_view"],
            "has_editor": True,
            "has_project": True,
            "note_count": 30,
        },
        notes=sample_notes,
    )
    stub_state = MockBridgeState(
        state={
            "track_name": "Harmony High",
            "key": "A#",
            "scale": "minor",
            "bpm": 120.0,
            "playhead_sec": 0.0,
            "region_count": 1,
            "role": "primary",
            "ara_bound": True,
            "ara_roles": ["playback"],
            "has_editor": False,
            "has_project": False,
            "note_count": 30,
        },
        notes=sample_notes,
    )

    instances_dir = tmp_path / "instances"
    instances_dir.mkdir()
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))

    with _MockPitchNetServer(primary_state) as primary_srv, _MockPitchNetServer(stub_state) as stub_srv:
        pid = os.getpid()
        (instances_dir / "9a490e15.json").write_text(
            json.dumps(
                {
                    "uuid": "9a490e15-1212-434e-8a6b-500550616b66",
                    "pid": pid,
                    "port": primary_srv.port,
                    "track_name": "Harmony High",
                    "format": "VST3",
                    "sample_rate": 44100.0,
                    "role": "primary",
                    "ara_bound": True,
                    "ara_roles": ["editor_renderer", "editor_view"],
                    "has_editor": True,
                    "has_project": True,
                    "note_count": 30,
                }
            ),
            encoding="utf-8",
        )
        (instances_dir / "63faa586.json").write_text(
            json.dumps(
                {
                    "uuid": "63faa586-000a-4fc5-8f5e-bd8fffbe54d8",
                    "pid": pid,
                    "port": stub_srv.port,
                    "track_name": "Harmony High",
                    "format": "VST3",
                    "sample_rate": 44100.0,
                    "role": "primary",
                    "ara_bound": True,
                    "ara_roles": ["playback"],
                    "has_editor": False,
                    "has_project": False,
                    "note_count": 30,
                }
            ),
            encoding="utf-8",
        )

        runner = CliRunner()
        res = runner.invoke(main, ["inspect", "--track", "Harmony High", "--json"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert data["instance"]["port"] == primary_srv.port
        assert data["instance"]["uuid"] == "9a490e15-1212-434e-8a6b-500550616b66"
