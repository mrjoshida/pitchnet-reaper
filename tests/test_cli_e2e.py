"""End-to-end tests for CLI commands and PitchNetClient against a real http.server."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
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
    unhydrated_stub: bool = False
    capture_error: tuple[int, str] | None = None
    capture_mode: str = "capture_armed"
    capture_raw_response: dict[str, Any] | None = None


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
                    if bridge_state.unhydrated_stub:
                        self._send_json(409, {"error": "unhydrated ARA playback stub"})
                        return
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
                    if bridge_state.unhydrated_stub:
                        self._send_json(409, {"error": "unhydrated ARA playback stub"})
                        return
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
                    if bridge_state.capture_error is not None:
                        status_code, err_msg = bridge_state.capture_error
                        self._send_json(status_code, {"ok": False, "error": err_msg})
                        return
                    s = payload.get("start_sample")
                    e = payload.get("end_sample")
                    if (
                        isinstance(s, bool)
                        or not isinstance(s, int)
                        or isinstance(e, bool)
                        or not isinstance(e, int)
                        or s < 0
                        or e <= s
                    ):
                        self._send_json(400, {"ok": False, "error": "invalid sample range"})
                        return
                    if bridge_state.capture_raw_response is not None:
                        self._send_json(200, bridge_state.capture_raw_response)
                        return
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "mode": bridge_state.capture_mode,
                            "start_sample": s,
                            "end_sample": e,
                            "region_count": 1,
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
    sample_rate: float = 48000.0,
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
                "sample_rate": sample_rate,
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
            assert cap_res == {
                "ok": True,
                "mode": "capture_armed",
                "start_sample": 0,
                "end_sample": 480000,
                "region_count": 1,
            }

            bridge.fail_next_status = 500
            with pytest.raises(BridgeApiError) as exc_info:
                client.get_state()
            assert exc_info.value.status_code == 500

    with PitchNetClient("http://127.0.0.1:1", timeout=0.5) as bad_client:
        with pytest.raises(BridgeConnectionError):
            bad_client.get_state()

    with pytest.raises(BridgeConnectionError):
        with PitchNetClient("http://127.0.0.1:notaport", timeout=0.5) as invalid_url_client:
            invalid_url_client.get_state()

    with PitchNetClient("http://127.0.0.1:1", timeout=0.5) as bad_path_client:
        with pytest.raises(BridgeConnectionError):
            bad_path_client._request("GET", "http://[invalid")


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
    empty_non_ara_state = MockBridgeState(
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
    legacy_stub_state = MockBridgeState(
        state={
            "track_name": "Lead Vox",
            "key": "C",
            "scale": "chromatic",
            "bpm": 120.0,
            "playhead_sec": 0.0,
            "region_count": 0,
        },
        notes=[],
    )

    instances_dir = tmp_path / "instances"
    instances_dir.mkdir()
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))

    with (
        _MockPitchNetServer(active_state) as active_srv,
        _MockPitchNetServer(empty_non_ara_state) as empty_non_ara_srv,
        _MockPitchNetServer(legacy_stub_state) as stub_srv,
    ):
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
        p2 = instances_dir / "2222.json"
        p2.write_text(
            json.dumps(
                {
                    "uuid": "22222222-0000-0000-0000-000000000002",
                    "pid": pid,
                    "port": empty_non_ara_srv.port,
                    "track_name": "Lead Vox",
                    "format": "VST3",
                    "sample_rate": 48000.0,
                }
            ),
            encoding="utf-8",
        )

        runner = CliRunner()
        # Non-ARA track with region_count=1 and C chromatic must NOT be silently dropped as a stub
        ambig = runner.invoke(main, ["inspect", "--track", "Lead Vox", "--json"])
        assert ambig.exit_code == 1
        assert "Multiple live instances" in json.loads(ambig.stderr)["error"]

        # True empty legacy stub (region_count=0, key=C, scale=chromatic) disambiguates cleanly
        p2.write_text(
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
        unhydrated_stub=True,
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
        # ls and ls --json filter out 63faa586 by default
        ls_default_json = runner.invoke(main, ["ls", "--json"])
        assert ls_default_json.exit_code == 0, ls_default_json.output
        assert [i["uuid"] for i in json.loads(ls_default_json.output)["instances"]] == [
            "9a490e15-1212-434e-8a6b-500550616b66"
        ]
        ls_default_txt = runner.invoke(main, ["ls"])
        assert ls_default_txt.exit_code == 0
        assert "ROLE" in ls_default_txt.output
        assert "9a490e15" in ls_default_txt.output
        assert "63faa586" not in ls_default_txt.output

        # --all and --include-stubs reveal 63faa586 with full UUID and 'primary (stub)' in text output
        ls_all_txt = runner.invoke(main, ["ls", "--all"])
        assert ls_all_txt.exit_code == 0
        assert "63faa586-000a-4fc5-8f5e-bd8fffbe54d8" in ls_all_txt.output
        assert "primary (stub)" in ls_all_txt.output
        assert "9a490e15-1212-434e-8a6b-500550616b66" in ls_all_txt.output

        ls_inc_json = runner.invoke(main, ["ls", "--include-stubs", "--json"])
        assert ls_inc_json.exit_code == 0
        assert len(json.loads(ls_inc_json.output)["instances"]) == 2

        # inspect, harmonize, and tighten resolve cleanly to primary
        res = runner.invoke(main, ["inspect", "--track", "Harmony High", "--json"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert data["instance"]["port"] == primary_srv.port
        assert data["instance"]["uuid"] == "9a490e15-1212-434e-8a6b-500550616b66"

        harm = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Harmony High",
                "--dst",
                "Harmony High",
                "--interval",
                "3rd",
                "--dry-run",
                "--json",
            ],
        )
        assert harm.exit_code == 0, harm.output

        tight = runner.invoke(
            main, ["tighten", "--track", "Harmony High", "--dry-run", "--json"]
        )
        assert tight.exit_code == 0, tight.output

        # Exact full UUID reaches stub and warns on stderr in text mode; write endpoints return 409
        stub_insp = runner.invoke(
            main, ["inspect", "--track", "63faa586-000a-4fc5-8f5e-bd8fffbe54d8"]
        )
        assert stub_insp.exit_code == 0
        assert "ARA playback stub" in stub_insp.stderr

        stub_tight = runner.invoke(
            main, ["tighten", "--track", "63faa586-000a-4fc5-8f5e-bd8fffbe54d8", "--json"]
        )
        assert stub_tight.exit_code == 1
        assert "409" in json.loads(stub_tight.stderr)["error"]

        stub_harm = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Harmony High",
                "--dst",
                "63faa586-000a-4fc5-8f5e-bd8fffbe54d8",
                "--interval",
                "3rd",
                "--json",
            ],
        )
        assert stub_harm.exit_code == 1
        assert "409" in json.loads(stub_harm.stderr)["error"]


def test_cli_validation_bool_null_nan_and_single_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances_dir = tmp_path / "instances"
    instances_dir.mkdir()
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)

    bad_bool_bridge = MockBridgeState(
        state={
            "track_name": "Lead Vox",
            "key": None,
            "scale": "major",
            "bpm": 120.0,
            "playhead_sec": True,
            "region_count": 1,
        },
        notes=[_make_note(1, 0.2, 0.5, 67)],
    )
    null_key_bridge = MockBridgeState(
        state={
            "track_name": "Null Key",
            "key": None,
            "scale": "major",
            "bpm": 120.0,
            "playhead_sec": 0.0,
            "region_count": 1,
        },
        notes=[_make_note(1, 0.2, 0.5, 67)],
    )
    empty_key_scale_bridge = MockBridgeState(
        state={
            "track_name": "Null Both",
            "key": None,
            "scale": None,
            "bpm": 120.0,
            "playhead_sec": 0.0,
            "region_count": 1,
        },
        notes=[_make_note(1, 0.2, 0.5, 67)],
    )

    runner = CliRunner()
    with (
        _MockPitchNetServer(bad_bool_bridge) as bad_srv,
        _MockPitchNetServer(null_key_bridge) as null_key_srv,
        _MockPitchNetServer(empty_key_scale_bridge) as null_both_srv,
    ):
        _write_instance_file(
            instances_dir,
            uuid="11111111-0000-0000-0000-000000000001",
            port=bad_srv.port,
            track_name="Lead Vox",
        )
        _write_instance_file(
            instances_dir,
            uuid="22222222-0000-0000-0000-000000000002",
            port=null_key_srv.port,
            track_name="Null Key",
        )
        _write_instance_file(
            instances_dir,
            uuid="33333333-0000-0000-0000-000000000003",
            port=null_both_srv.port,
            track_name="Null Both",
        )

        # Bool playhead_sec rejected in inspect
        res_bool_ph = runner.invoke(main, ["inspect", "--track", "Lead Vox", "--json"])
        assert res_bool_ph.exit_code == 1
        assert "playhead_sec" in json.loads(res_bool_ph.stderr)["error"]

        # Bool note.id and note.midi_note rejected in inspect
        bad_bool_bridge.state["playhead_sec"] = 0.0
        bad_bool_bridge.notes[0]["id"] = True
        res_bool_id = runner.invoke(main, ["inspect", "--track", "Lead Vox", "--json"])
        assert res_bool_id.exit_code == 1
        assert "note.id" in json.loads(res_bool_id.stderr)["error"]

        bad_bool_bridge.notes[0]["id"] = 1
        bad_bool_bridge.notes[0]["midi_note"] = False
        res_bool_midi = runner.invoke(main, ["inspect", "--track", "Lead Vox", "--json"])
        assert res_bool_midi.exit_code == 1
        assert "note.midi_note" in json.loads(res_bool_midi.stderr)["error"]

        # Null key with scale="major" must NOT produce "Invalid note name: 'None'"
        tight_null = runner.invoke(
            main, ["tighten", "--track", "Null Key", "--dry-run", "--json"]
        )
        assert tight_null.exit_code == 1
        assert "Invalid note name: 'major'" in json.loads(tight_null.stderr)["error"]

        # Null key with scale="chromatic" resolves cleanly to Chromatic
        null_key_bridge.state["scale"] = "chromatic"
        tight_chrom = runner.invoke(
            main, ["tighten", "--track", "Null Key", "--dry-run", "--json"]
        )
        assert tight_chrom.exit_code == 0, tight_chrom.output
        assert json.loads(tight_chrom.output)["scale"] == "Chromatic"

        # Valid key with null scale resolves cleanly to G major
        null_key_bridge.state["key"] = "G"
        null_key_bridge.state["scale"] = None
        tight_null_scale = runner.invoke(
            main, ["tighten", "--track", "Null Key", "--dry-run", "--json"]
        )
        assert tight_null_scale.exit_code == 0, tight_null_scale.output
        assert json.loads(tight_null_scale.output)["scale"] == "G major"

        # Null key and null scale gives clean empty-state error
        tight_both_null = runner.invoke(
            main, ["tighten", "--track", "Null Both", "--dry-run", "--json"]
        )
        assert tight_both_null.exit_code == 1
        assert "Both key and scale are empty" in json.loads(tight_both_null.stderr)["error"]

        # Non-finite JSON value caught cleanly via allow_nan=False
        monkeypatch.setattr(
            PitchNetClient,
            "get_state",
            lambda self: {
                "track_name": "Null Key",
                "key": "C",
                "scale": "major",
                "bpm": float("nan"),
                "playhead_sec": 0.0,
                "region_count": 1,
            },
        )
        nan_res = runner.invoke(main, ["inspect", "--track", "Null Key", "--json"])
        assert nan_res.exit_code == 1
        assert json.loads(nan_res.stderr)["ok"] is False

    # src == dst in harmonize resolves only once
    monkeypatch.undo()
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    resolve_calls: list[str] = []
    real_resolve = __import__(
        "pitchnet_reaper.discovery", fromlist=["resolve_instance"]
    ).resolve_instance

    def tracked_resolve(ident: str, *args: object, **kwargs: object) -> object:
        resolve_calls.append(ident)
        return real_resolve(ident, *args, **kwargs)

    monkeypatch.setattr("pitchnet_reaper.cli.resolve_instance", tracked_resolve)
    with _MockPitchNetServer(null_key_bridge) as srv:
        _write_instance_file(
            instances_dir,
            uuid="44444444-0000-0000-0000-000000000004",
            port=srv.port,
            track_name="Solo Vox",
        )
        self_res = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Solo Vox",
                "--dst",
                "solo vox",
                "--interval",
                "3rd",
                "--dry-run",
                "--json",
            ],
        )
        assert self_res.exit_code == 0, self_res.output
        assert resolve_calls == ["Solo Vox"]

    # ls_cmd catches ValueError cleanly
    monkeypatch.setattr(
        "pitchnet_reaper.cli.discover_instances",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("bad discovery value")),
    )
    ls_err = runner.invoke(main, ["ls", "--json"])
    assert ls_err.exit_code == 1
    assert "bad discovery value" in json.loads(ls_err.stderr)["error"]


def test_client_rejects_non_finite_json_3xx_size_cap_and_cli_timing_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Raw HTTP JSON NaN / Infinity / 1e500 / -1e500 / 302 / >16 MiB streaming cap / StreamError / GET /notes non-dict
    def make_client(resp: httpx.Response) -> PitchNetClient:
        transport = httpx.MockTransport(lambda request: resp)
        return PitchNetClient("http://127.0.0.1:55555", transport=transport)

    for bad_body in (
        b'{"bpm": NaN}',
        b'{"bpm": Infinity}',
        b'{"bpm": -Infinity}',
        b'{"bpm": 1e500}',
        b'{"bpm": -1e500}',
    ):
        with make_client(httpx.Response(200, content=bad_body)) as cli:
            with pytest.raises(BridgeApiError, match="invalid JSON"):
                cli.get_state()

    with make_client(httpx.Response(302, headers={"Location": "http://127.0.0.1/other"})) as cli:
        with pytest.raises(BridgeApiError, match="302"):
            cli.get_state()

    class _LargeStream(httpx.SyncByteStream):
        def __iter__(self):
            chunk = b"a" * (1024 * 1024)
            for _ in range(17):
                yield chunk

    with make_client(httpx.Response(200, stream=_LargeStream())) as cli:
        with pytest.raises(BridgeApiError, match="exceeded"):
            cli.get_state()

    for bad_notes in (b"[null]", b"[123]"):
        with make_client(httpx.Response(200, content=bad_notes)) as cli:
            with pytest.raises(BridgeApiError, match="array of objects"):
                cli.get_notes()

    class _BrokenStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b'{"ok":'
            raise httpx.ReadError("stream dropped")

    with make_client(httpx.Response(200, stream=_BrokenStream())) as cli:
        with pytest.raises(BridgeConnectionError):
            cli.get_state()

    with make_client(httpx.Response(200, json={"ok": True})) as cli:
        with pytest.raises(BridgeApiError, match="Invalid outgoing JSON"):
            cli.edit_notes([{"type": "move_pitch", "ids": [1], "value": float("nan")}])

    # Bool in duration_sec / src_note timings and 10**400 float overflow in CLI
    instances_dir = tmp_path / "instances"
    instances_dir.mkdir()
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status", lambda port, timeout=0.15: "open"
    )

    runner = CliRunner()
    _write_instance_file(
        instances_dir,
        uuid="11111111-0000-0000-0000-000000000001",
        port=57001,
        track_name="Lead Vox",
    )
    _write_instance_file(
        instances_dir,
        uuid="22222222-0000-0000-0000-000000000002",
        port=57002,
        track_name="Harmony High",
    )

    def raw_handler_factory(
        lead_notes: list[dict[str, Any]],
        harm_notes: list[dict[str, Any]],
        lead_state_bytes: bytes | None = None,
    ) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            port = request.url.port
            if request.url.path == "/state":
                if port == 57001 and lead_state_bytes is not None:
                    return httpx.Response(200, content=lead_state_bytes)
                return httpx.Response(
                    200,
                    json={
                        "track_name": "Lead Vox" if port == 57001 else "Harmony High",
                        "key": "G",
                        "scale": "major",
                        "bpm": 120.0,
                        "playhead_sec": 0.0,
                        "region_count": 1,
                    },
                )
            if request.url.path == "/notes":
                return httpx.Response(200, json=lead_notes if port == 57001 else harm_notes)
            return httpx.Response(404)

        return httpx.MockTransport(handler)

    # 10**400 playhead_sec -> OverflowError -> clean JSON error
    over_transport = raw_handler_factory(
        [_make_note(1, 0.0, 0.5, 67)],
        [_make_note(2, 0.0, 0.5, 67)],
        lead_state_bytes=(
            b'{"track_name":"Lead Vox","key":"G","scale":"major","bpm":120.0,"playhead_sec":'
            + (b"9" * 400)
            + b',"region_count":1}'
        ),
    )
    monkeypatch.setattr(
        "pitchnet_reaper.cli.PitchNetClient",
        lambda base_url, timeout=10.0: PitchNetClient(
            base_url, timeout=timeout, transport=over_transport
        ),
    )
    over_res = runner.invoke(main, ["inspect", "--track", "Lead Vox", "--json"])
    assert over_res.exit_code == 1
    assert "Numeric overflow" in json.loads(over_res.stderr)["error"]

    # Bool in src_note duration_sec during harmonize
    bad_src = _make_note(1, 0.0, 0.5, 67)
    bad_src["duration_sec"] = True
    bool_transport = raw_handler_factory([bad_src], [_make_note(2, 0.0, 0.5, 67)])
    monkeypatch.setattr(
        "pitchnet_reaper.cli.PitchNetClient",
        lambda base_url, timeout=10.0: PitchNetClient(
            base_url, timeout=timeout, transport=bool_transport
        ),
    )
    bool_harm = runner.invoke(
        main,
        [
            "harmonize",
            "--src",
            "Lead Vox",
            "--dst",
            "Harmony High",
            "--interval",
            "3rd",
            "--dry-run",
            "--json",
        ],
    )
    assert bool_harm.exit_code == 1
    assert "src_note.duration_sec" in json.loads(bool_harm.stderr)["error"]

    # harmonize text mode (non-JSON) end-to-end
    monkeypatch.undo()
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    lead_b = MockBridgeState(
        state={"track_name": "Lead Vox", "key": "G", "scale": "major", "bpm": 120.0},
        notes=[_make_note(1, 0.0, 0.5, 67)],
    )
    harm_b = MockBridgeState(
        state={"track_name": "Harmony High", "key": "G", "scale": "major", "bpm": 120.0},
        notes=[_make_note(2, 0.0, 0.5, 67)],
    )
    with _MockPitchNetServer(lead_b) as ls, _MockPitchNetServer(harm_b) as hs:
        _write_instance_file(
            instances_dir,
            uuid="11111111-0000-0000-0000-000000000001",
            port=ls.port,
            track_name="Lead Vox",
        )
        _write_instance_file(
            instances_dir,
            uuid="22222222-0000-0000-0000-000000000002",
            port=hs.port,
            track_name="Harmony High",
        )
        harm_txt = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Lead Vox",
                "--dst",
                "Harmony High",
                "--interval",
                "3rd",
            ],
        )
        assert harm_txt.exit_code == 0, harm_txt.output
        assert "[APPLIED] Harmonize Lead Vox -> Harmony High" in harm_txt.output
        assert "Committed 1 op(s)" in harm_txt.output

    # Negative duration_sec, extreme 1e308 timing overflow, and 10**400 midi_note/cents_offset OverflowError
    _write_instance_file(
        instances_dir,
        uuid="11111111-0000-0000-0000-000000000001",
        port=57001,
        track_name="Lead Vox",
    )
    _write_instance_file(
        instances_dir,
        uuid="22222222-0000-0000-0000-000000000002",
        port=57002,
        track_name="Harmony High",
    )
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status", lambda port, timeout=0.15: "open"
    )
    for bad_note, expected_err in [
        ({**_make_note(1, 0.0, -0.1, 67)}, "Negative duration"),
        ({**_make_note(1, 1e308, 1e308, 67)}, "Non-finite timing span"),
    ]:
        t = raw_handler_factory([bad_note], [_make_note(2, 0.0, 0.5, 67)])
        monkeypatch.setattr(
            "pitchnet_reaper.cli.PitchNetClient",
            lambda base_url, timeout=10.0, _t=t: PitchNetClient(
                base_url, timeout=timeout, transport=_t
            ),
        )
        insp_bad = runner.invoke(main, ["inspect", "--track", "Lead Vox", "--json"])
        assert insp_bad.exit_code == 1
        assert expected_err in json.loads(insp_bad.stderr)["error"]

        harm_bad = runner.invoke(
            main,
            [
                "harmonize",
                "--src",
                "Lead Vox",
                "--dst",
                "Harmony High",
                "--interval",
                "3rd",
                "--dry-run",
                "--json",
            ],
        )
        assert harm_bad.exit_code == 1
        assert expected_err in json.loads(harm_bad.stderr)["error"]

    huge_midi_bytes = (
        b'[{"id":1,"start_sec":0.0,"duration_sec":0.5,"midi_note":'
        + (b"1" + b"0" * 400)
        + b',"cents_offset":0.0,"is_breath_or_sibilant":false}]'
    )

    def huge_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/state":
            return httpx.Response(
                200,
                json={"track_name": "Lead Vox", "key": "G", "scale": "major", "bpm": 120.0},
            )
        return httpx.Response(200, content=huge_midi_bytes)

    huge_transport = httpx.MockTransport(huge_handler)
    monkeypatch.setattr(
        "pitchnet_reaper.cli.PitchNetClient",
        lambda base_url, timeout=10.0: PitchNetClient(
            base_url, timeout=timeout, transport=huge_transport
        ),
    )
    huge_harm = runner.invoke(
        main,
        [
            "harmonize",
            "--src",
            "Lead Vox",
            "--dst",
            "Lead Vox",
            "--interval",
            "3rd",
            "--dry-run",
            "--json",
        ],
    )
    assert huge_harm.exit_code == 1
    assert json.loads(huge_harm.stderr)["ok"] is False

    # ls --prune-stale probes each instance only once (single pass)
    monkeypatch.undo()
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    probe_counts: dict[int, int] = {}

    def counting_probe(port: int, timeout: float = 0.15) -> str:
        probe_counts[port] = probe_counts.get(port, 0) + 1
        return "open"

    monkeypatch.setattr("pitchnet_reaper.discovery.probe_port_status", counting_probe)
    ls_single_pass = runner.invoke(main, ["ls", "--prune-stale", "--json"])
    assert ls_single_pass.exit_code == 0, ls_single_pass.output
    assert probe_counts == {57001: 1, 57002: 1}

    # Accept-Encoding: identity header sent and Content-Encoding: gzip rejected before reading body
    seen_accept_encodings: list[str] = []
    body_iterated = False

    class _UnreadGzipStream(httpx.SyncByteStream):
        def __iter__(self):
            nonlocal body_iterated
            body_iterated = True
            yield b"should-never-be-read"

    def gzip_handler(request: httpx.Request) -> httpx.Response:
        seen_accept_encodings.append(request.headers.get("accept-encoding", ""))
        return httpx.Response(
            200,
            headers={"Content-Encoding": "gzip"},
            stream=_UnreadGzipStream(),
        )

    with PitchNetClient("http://127.0.0.1:57001", transport=httpx.MockTransport(gzip_handler)) as gz_cli:
        with pytest.raises(BridgeApiError, match="Content-Encoding"):
            gz_cli.get_state()
    assert seen_accept_encodings == ["identity"]
    assert body_iterated is False

    # Explicit empty/whitespace --instances-dir rejected cleanly
    for bad_dir in ("", "   "):
        empty_dir_res = runner.invoke(main, ["ls", "--instances-dir", bad_dir, "--json"])
        assert empty_dir_res.exit_code == 1
        assert "cannot be empty" in json.loads(empty_dir_res.stderr)["error"]

    # Invalid --note-ids fails BEFORE resolve_instance / probing
    monkeypatch.setattr(
        "pitchnet_reaper.cli.resolve_instance",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not resolve")),
    )
    bad_ids_res = runner.invoke(
        main, ["tighten", "--track", "Lead Vox", "--note-ids", "abc", "--json"]
    )
    assert bad_ids_res.exit_code == 1
    assert json.loads(bad_ids_res.stderr)["ok"] is False
    monkeypatch.undo()

    # Non-string key/scale, non-bool is_breath_or_sibilant, and HTTP 200 ok=false
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status", lambda port, timeout=0.15: "open"
    )
    bad_state_t = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"track_name": "Lead Vox", "key": 0, "scale": []})
    )
    monkeypatch.setattr(
        "pitchnet_reaper.cli.PitchNetClient",
        lambda base_url, timeout=10.0: PitchNetClient(
            base_url, timeout=timeout, transport=bad_state_t
        ),
    )
    bad_ks_res = runner.invoke(main, ["tighten", "--track", "Lead Vox", "--dry-run", "--json"])
    assert bad_ks_res.exit_code == 1
    assert "state.key" in json.loads(bad_ks_res.stderr)["error"]

    bad_breath_t = httpx.MockTransport(
        lambda req: (
            httpx.Response(200, json={"track_name": "Lead Vox", "key": "G", "scale": "major"})
            if req.url.path == "/state"
            else httpx.Response(
                200,
                json=[{**_make_note(1, 0.0, 0.5, 67), "is_breath_or_sibilant": "false"}],
            )
        )
    )
    monkeypatch.setattr(
        "pitchnet_reaper.cli.PitchNetClient",
        lambda base_url, timeout=10.0: PitchNetClient(
            base_url, timeout=timeout, transport=bad_breath_t
        ),
    )
    bad_br_res = runner.invoke(main, ["inspect", "--track", "Lead Vox", "--json"])
    assert bad_br_res.exit_code == 1
    assert "is_breath_or_sibilant" in json.loads(bad_br_res.stderr)["error"]

    ok_false_t = httpx.MockTransport(
        lambda req: (
            httpx.Response(200, json={"track_name": "Lead Vox", "key": "G", "scale": "major"})
            if req.url.path == "/state"
            else (
                httpx.Response(200, json=[_make_note(1, 0.0, 0.5, 67)])
                if req.url.path == "/notes"
                else httpx.Response(200, json={"ok": False, "error": "bridge rejected"})
            )
        )
    )
    monkeypatch.setattr(
        "pitchnet_reaper.cli.PitchNetClient",
        lambda base_url, timeout=10.0: PitchNetClient(
            base_url, timeout=timeout, transport=ok_false_t
        ),
    )
    for cmd_args in (
        ["tighten", "--track", "Lead Vox", "--json"],
        [
            "harmonize",
            "--src",
            "Lead Vox",
            "--dst",
            "Lead Vox",
            "--interval",
            "3rd",
            "--json",
        ],
    ):
        ok_false_res = runner.invoke(main, cmd_args)
        assert ok_false_res.exit_code == 1
        assert "bridge rejected" in json.loads(ok_false_res.stderr)["error"]


def test_audit4_inspect_state_validation_empty_notes_whitespace_dir_and_tighten_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressions for inspect /state validation, empty notes text output, whitespace --instances-dir, and early tighten --scale."""
    instances_dir = tmp_path / "instances"
    instances_dir.mkdir(0o700)
    (instances_dir / "lead.json").write_text(
        json.dumps(
            {
                "uuid": "audit4-cli-0000-0000-000000000001",
                "pid": os.getpid(),
                "port": 56401,
                "track_name": "Lead Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status", lambda port, timeout=0.15: "open"
    )
    runner = CliRunner()

    # Non-string track_name, key, or scale in GET /state fails cleanly in both text and --json modes
    for bad_state in (
        {"track_name": 123, "key": "G", "scale": "major", "playhead_sec": 0.0},
        {"track_name": "Lead Vox", "key": 0, "scale": "major", "playhead_sec": 0.0},
        {"track_name": "Lead Vox", "key": "G", "scale": [], "playhead_sec": 0.0},
    ):
        bad_t = httpx.MockTransport(
            lambda req, payload=bad_state: (
                httpx.Response(200, json=payload)
                if req.url.path == "/state"
                else httpx.Response(200, json=[])
            )
        )
        monkeypatch.setattr(
            "pitchnet_reaper.cli.PitchNetClient",
            lambda base_url, timeout=10.0, tr=bad_t: PitchNetClient(
                base_url, timeout=timeout, transport=tr
            ),
        )
        for extra in ([], ["--json"]):
            res = runner.invoke(main, ["inspect", "--track", "Lead Vox", *extra])
            assert res.exit_code == 1
            if extra:
                assert json.loads(res.stderr)["ok"] is False
            else:
                assert "Error:" in res.stderr

    # Empty notes text mode succeeds without UnboundLocalError
    empty_t = httpx.MockTransport(
        lambda req: (
            httpx.Response(
                200,
                json={"track_name": "Lead Vox", "key": "G", "scale": "major", "bpm": 120.0, "playhead_sec": 0.0},
            )
            if req.url.path == "/state"
            else httpx.Response(200, json=[])
        )
    )
    monkeypatch.setattr(
        "pitchnet_reaper.cli.PitchNetClient",
        lambda base_url, timeout=10.0: PitchNetClient(
            base_url, timeout=timeout, transport=empty_t
        ),
    )
    empty_res = runner.invoke(main, ["inspect", "--track", "Lead Vox"])
    assert empty_res.exit_code == 0, empty_res.output
    assert "Track: Lead Vox | Key: G major" in empty_res.output
    assert "No notes detected." in empty_res.output

    # Whitespace-padded --instances-dir resolves cleanly
    ws_res = runner.invoke(
        main, ["ls", "--instances-dir", f"  {instances_dir}  ", "--json"]
    )
    assert ws_res.exit_code == 0, ws_res.output
    assert len(json.loads(ws_res.output)["instances"]) == 1

    # Invalid tighten --scale fails before resolve_instance is invoked
    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("resolve_instance must not run for invalid --scale")

    monkeypatch.setattr("pitchnet_reaper.cli.resolve_instance", _boom)
    bad_scale_res = runner.invoke(
        main, ["tighten", "--track", "Lead Vox", "--scale", "not-a-scale", "--json"]
    )
    assert bad_scale_res.exit_code == 1
    assert json.loads(bad_scale_res.stderr)["ok"] is False


def test_audit5_client_deadline_and_harmonize_midi_clamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressions for total wall-clock timeout in PitchNetClient and harmonize [24, 96] clamp / delta > 120 guard."""
    import time as time_mod
    from pitchnet_reaper.client import BridgeConnectionError

    with pytest.raises(ValueError, match="positive finite"):
        PitchNetClient("http://127.0.0.1:1", timeout=0.0)

    class SlowStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"{"
            time_mod.sleep(0.08)
            yield b"}"

    slow_t = httpx.MockTransport(
        lambda req: httpx.Response(200, stream=SlowStream())
    )
    with PitchNetClient("http://127.0.0.1:1", timeout=0.03, transport=slow_t) as client:
        with pytest.raises(BridgeConnectionError, match="total timeout"):
            client.get_state()

    instances_dir = tmp_path / "instances"
    instances_dir.mkdir(0o700)
    (instances_dir / "lead.json").write_text(
        json.dumps(
            {
                "uuid": "audit5-cli-0000-0000-000000000001",
                "pid": os.getpid(),
                "port": 56501,
                "track_name": "Lead Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status", lambda port, timeout=0.15: "open"
    )
    high_note_t = httpx.MockTransport(
        lambda req: (
            httpx.Response(200, json={"track_name": "Lead Vox", "key": "C", "scale": "major"})
            if req.url.path == "/state"
            else httpx.Response(200, json=[_make_note(1, 0.0, 0.5, 93)])
        )
    )
    monkeypatch.setattr(
        "pitchnet_reaper.cli.PitchNetClient",
        lambda base_url, timeout=10.0: PitchNetClient(
            base_url, timeout=timeout, transport=high_note_t
        ),
    )
    runner = CliRunner()
    clamp_res = runner.invoke(
        main,
        [
            "harmonize",
            "--src",
            "Lead Vox",
            "--dst",
            "Lead Vox",
            "--interval",
            "8ve",
            "--scale",
            "C major",
            "--dry-run",
            "--json",
        ],
    )
    assert clamp_res.exit_code == 0, clamp_res.output
    planned = json.loads(clamp_res.output)["notes"]
    assert planned[0]["target_midi"] == 96
    assert planned[0]["target_note"] == "C7"
    assert planned[0]["target_exact"] == pytest.approx(96.0)

    # Abs delta > 120 fails before --dry-run output
    over_note_t = httpx.MockTransport(
        lambda req: (
            httpx.Response(200, json={"track_name": "Lead Vox", "key": "C", "scale": "major"})
            if req.url.path == "/state"
            else httpx.Response(200, json=[_make_note(1, 0.0, 0.5, 250)])
        )
    )
    monkeypatch.setattr(
        "pitchnet_reaper.cli.PitchNetClient",
        lambda base_url, timeout=10.0: PitchNetClient(
            base_url, timeout=timeout, transport=over_note_t
        ),
    )
    over_res = runner.invoke(
        main,
        [
            "harmonize",
            "--src",
            "Lead Vox",
            "--dst",
            "Lead Vox",
            "--interval",
            "+150st",
            "--scale",
            "C major",
            "--dry-run",
            "--json",
        ],
    )
    assert over_res.exit_code == 1
    assert "[-120, 120]" in json.loads(over_res.stderr)["error"]


def test_capture_command_seconds_samples_dry_run_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances_dir = tmp_path / "instances_cap"
    instances_dir.mkdir()
    bridge = MockBridgeState(
        state={
            "track_name": "Non-ARA Capture",
            "key": "C",
            "scale": "chromatic",
            "bpm": 120.0,
            "playhead_sec": 0.0,
            "region_count": 0,
        },
        notes=[],
    )
    runner = CliRunner()
    monkeypatch.setenv("PITCHNET_IPC_DIR", str(instances_dir))
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.is_pid_alive",
        lambda pid: pid == os.getpid(),
    )

    with _MockPitchNetServer(bridge) as srv:
        _write_instance_file(
            instances_dir,
            uuid="33333333-3333-3333-3333-333333333333",
            port=srv.port,
            track_name="Non-ARA Capture",
            sample_rate=48000.0,
        )

        # Seconds conversion using descriptor sample_rate + exact wire payload assertion
        res_sec = runner.invoke(
            main,
            ["capture", "--track", "Non-ARA Capture", "--start-sec", "0.5", "--end-sec", "2.0", "--json"],
        )
        assert res_sec.exit_code == 0, res_sec.output
        data_sec = json.loads(res_sec.output)
        assert data_sec["start_sample"] == 24000
        assert data_sec["end_sample"] == 96000
        assert data_sec["sample_rate"] == 48000.0
        assert data_sec["response"]["mode"] == "capture_armed"
        post_reqs = [(p, body) for m, p, body in bridge.requests if m == "POST"]
        assert post_reqs[-1] == ("/capture/regions", {"start_sample": 24000, "end_sample": 96000})

        # -0.0 is normalized to 0.0 and succeeds
        res_neg_zero = runner.invoke(
            main,
            ["capture", "--track", "Non-ARA Capture", "--start-sec=-0.0", "--end-sec", "1.0", "--json"],
        )
        assert res_neg_zero.exit_code == 0, res_neg_zero.output
        nz_data = json.loads(res_neg_zero.output)
        assert nz_data["start_sec"] == 0.0
        assert nz_data["start_sample"] == 0
        post_reqs = [(p, body) for m, p, body in bridge.requests if m == "POST"]
        assert post_reqs[-1] == ("/capture/regions", {"start_sample": 0, "end_sample": 48000})

        # Explicit sample args and human-readable output
        res_samp = runner.invoke(
            main,
            ["capture", "--track", "Non-ARA Capture", "--start-sample", "48000", "--end-sample", "96000"],
        )
        assert res_samp.exit_code == 0, res_samp.output
        assert "[capture_armed]" in res_samp.output
        assert "regions=1" in res_samp.output
        post_reqs = [(p, body) for m, p, body in bridge.requests if m == "POST"]
        assert post_reqs[-1] == ("/capture/regions", {"start_sample": 48000, "end_sample": 96000})

        # --sample-rate override
        res_sr = runner.invoke(
            main,
            [
                "capture",
                "--track",
                "Non-ARA Capture",
                "--start-sec",
                "1.0",
                "--end-sec",
                "2.0",
                "--sample-rate",
                "44100",
                "--json",
            ],
        )
        assert res_sr.exit_code == 0, res_sr.output
        data_sr = json.loads(res_sr.output)
        assert data_sr["start_sample"] == 44100
        assert data_sr["end_sample"] == 88200
        post_reqs = [(p, body) for m, p, body in bridge.requests if m == "POST"]
        assert post_reqs[-1] == ("/capture/regions", {"start_sample": 44100, "end_sample": 88200})

        # --dry-run sends no POST and reports response=null in JSON and [DRY RUN] in text
        post_count_before = sum(1 for m, _, _ in bridge.requests if m == "POST")
        res_dry = runner.invoke(
            main,
            [
                "capture",
                "--track",
                "Non-ARA Capture",
                "--start-sec",
                "3.0",
                "--end-sec",
                "4.0",
                "--dry-run",
                "--json",
            ],
        )
        assert res_dry.exit_code == 0, res_dry.output
        dry_json = json.loads(res_dry.output)
        assert dry_json["dry_run"] is True
        assert dry_json["response"] is None
        res_dry_txt = runner.invoke(
            main,
            [
                "capture",
                "--track",
                "Non-ARA Capture",
                "--start-sec",
                "3.0",
                "--end-sec",
                "4.0",
                "--dry-run",
            ],
        )
        assert res_dry_txt.exit_code == 0, res_dry_txt.output
        assert "[DRY RUN]" in res_dry_txt.output
        assert sum(1 for m, _, _ in bridge.requests if m == "POST") == post_count_before

        # HTTP 409 error in JSON and text modes
        bridge.capture_error = (409, "Requested sample range exceeds maximum capture length.")
        res_409 = runner.invoke(
            main,
            ["capture", "--track", "Non-ARA Capture", "--start-sec", "0", "--end-sec", "400", "--json"],
        )
        assert res_409.exit_code == 1
        err_409 = json.loads(res_409.stderr)
        assert err_409["ok"] is False
        assert "maximum capture length" in err_409["error"]
        res_409_txt = runner.invoke(
            main,
            ["capture", "--track", "Non-ARA Capture", "--start-sec", "0", "--end-sec", "400"],
        )
        assert res_409_txt.exit_code == 1
        assert "Error:" in res_409_txt.stderr
        bridge.capture_error = None

        # HTTP 200 with ok=False, missing ok, whitespace/negative fields, or echoed range mismatch fail cleanly
        for bad_raw in (
            {"ok": False, "error": "busy"},
            {"ok": False, "error": "   "},
            {"mode": "capture_armed"},
            {"ok": "true", "mode": "capture_armed"},
            {"ok": True, "start_sample": 1, "end_sample": 48000},
            {"ok": True, "start_sample": 0, "end_sample": 999},
            {"ok": True, "start_sample": "bad", "end_sample": 48000},
            {"ok": True, "mode": 123, "region_count": 1},
            {"ok": True, "mode": "capture_armed", "region_count": -1},
            {"ok": True, "mode": "capture_armed", "region_count": True},
        ):
            bridge.capture_raw_response = bad_raw
            res_bad_ok = runner.invoke(
                main,
                ["capture", "--track", "Non-ARA Capture", "--start-sec", "0", "--end-sec", "1", "--json"],
            )
            assert res_bad_ok.exit_code == 1, f"Expected failure for {bad_raw}"
            assert json.loads(res_bad_ok.stderr)["ok"] is False

        # Minimal {"ok": true} and whitespace mode fall back to [OK]
        bridge.capture_raw_response = {"ok": True, "mode": "   "}
        res_min_ok = runner.invoke(
            main,
            ["capture", "--track", "Non-ARA Capture", "--start-sec", "0", "--end-sec", "1"],
        )
        assert res_min_ok.exit_code == 0, res_min_ok.output
        assert "[OK]" in res_min_ok.output
        bridge.capture_raw_response = None

        # Valid INT64_MAX dry-run succeeds cleanly
        res_max_i64 = runner.invoke(
            main,
            [
                "capture",
                "--track",
                "Non-ARA Capture",
                "--start-sample",
                "0",
                "--end-sample",
                str((1 << 63) - 1),
                "--sample-rate",
                "48000",
                "--dry-run",
                "--json",
            ],
        )
        assert res_max_i64.exit_code == 0, res_max_i64.output
        assert json.loads(res_max_i64.output)["end_sample"] == (1 << 63) - 1

        # Subnormal --sample-rate causing float(sample) / sr overflow must fail BEFORE discovery & POST
        post_count_pre_ovf = sum(1 for m, _, _ in bridge.requests if m == "POST")
        res_subnormal = runner.invoke(
            main,
            [
                "capture",
                "--track",
                "DoesNotExist",
                "--start-sample",
                "0",
                "--end-sample",
                "1000000",
                "--sample-rate",
                "1e-307",
                "--json",
            ],
        )
        assert res_subnormal.exit_code == 1
        assert "overflow" in json.loads(res_subnormal.stderr)["error"].lower()
        assert sum(1 for m, _, _ in bridge.requests if m == "POST") == post_count_pre_ovf

        # Explicit --sample-rate runs empty/overflow checks BEFORE instance discovery
        res_pre_empty = runner.invoke(
            main,
            [
                "capture",
                "--track",
                "DoesNotExist",
                "--start-sec",
                "0.0",
                "--end-sec",
                "0.000001",
                "--sample-rate",
                "1000",
                "--json",
            ],
        )
        assert res_pre_empty.exit_code == 1
        assert "empty" in json.loads(res_pre_empty.stderr)["error"].lower()

        # Range validation fails BEFORE instance discovery
        res_pre_disc = runner.invoke(
            main,
            ["capture", "--track", "DoesNotExist", "--start-sec", "2.0", "--end-sec", "1.0", "--json"],
        )
        assert res_pre_disc.exit_code == 1
        assert "0 <= --start-sec < --end-sec" in json.loads(res_pre_disc.stderr)["error"]

        # Invalid argument combinations & numeric overflow edge matrix (zero POSTs + error substrings)
        post_count_matrix = sum(1 for m, _, _ in bridge.requests if m == "POST")
        int64_over = str(1 << 63)
        bad_invocations = [
            (["capture", "--track", "Non-ARA Capture"], "provide either"),
            (["capture", "--track", "Non-ARA Capture", "--start-sec", "0.5"], "required together"),
            (["capture", "--track", "Non-ARA Capture", "--end-sec", "1.5"], "required together"),
            (["capture", "--track", "Non-ARA Capture", "--start-sample", "0"], "required together"),
            (["capture", "--track", "Non-ARA Capture", "--end-sample", "100"], "required together"),
            (["capture", "--track", "Non-ARA Capture", "--start-sec", "0.5", "--end-sample", "48000"], "not both"),
            (["capture", "--track", "Non-ARA Capture", "--start-sample", "0", "--end-sec", "1.0"], "not both"),
            (["capture", "--track", "Non-ARA Capture", "--start-sec", "2.0", "--end-sec", "1.0"], "0 <="),
            (["capture", "--track", "Non-ARA Capture", "--start-sec", "1.0", "--end-sec", "1.0"], "0 <="),
            (["capture", "--track", "Non-ARA Capture", "--start-sec", "-0.1", "--end-sec", "1.0"], "0 <="),
            (["capture", "--track", "Non-ARA Capture", "--start-sample", "-1", "--end-sample", "100"], "0 <="),
            (["capture", "--track", "Non-ARA Capture", "--start-sample", "100", "--end-sample", "100"], "0 <="),
            (["capture", "--track", "Non-ARA Capture", "--start-sample", "0", "--end-sample", int64_over], "<="),
            (["capture", "--track", "Non-ARA Capture", "--start-sec", "nan", "--end-sec", "1.0"], "non-finite"),
            (["capture", "--track", "Non-ARA Capture", "--start-sec", "0.0", "--end-sec", "inf"], "non-finite"),
            (["capture", "--track", "Non-ARA Capture", "--start-sec", "0.0", "--end-sec", "1e308"], "overflow"),
            (["capture", "--track", "Non-ARA Capture", "--start-sec", "0.0", "--end-sec", "1e12"], "float64"),
            (["capture", "--track", "Non-ARA Capture", "--start-sec", "0.0", "--end-sec", "1.0", "--sample-rate", "0"], "> 0"),
            (["capture", "--track", "Non-ARA Capture", "--start-sec", "0.0", "--end-sec", "1.0", "--sample-rate", "nan"], "non-finite"),
            (["capture", "--track", "Non-ARA Capture", "--start-sec", "0.0", "--end-sec", "1.0", "--sample-rate", "-48000"], "> 0"),
        ]
        for argv, expected_sub in bad_invocations:
            res_bad = runner.invoke(main, argv + ["--json"])
            assert res_bad.exit_code == 1, f"Expected failure for {argv}: {res_bad.output}"
            err_obj = json.loads(res_bad.stderr)
            assert err_obj["ok"] is False
            assert expected_sub in err_obj["error"].lower(), f"{expected_sub!r} not in {err_obj['error']!r}"
        assert sum(1 for m, _, _ in bridge.requests if m == "POST") == post_count_matrix

        # Rounding produces empty sample range
        res_empty = runner.invoke(
            main,
            [
                "capture",
                "--track",
                "Non-ARA Capture",
                "--start-sec",
                "0.0",
                "--end-sec",
                "0.000001",
                "--sample-rate",
                "1000",
                "--json",
            ],
        )
        assert res_empty.exit_code == 1
        assert "empty" in json.loads(res_empty.stderr)["error"]

        # Invalid descriptor sample_rate without --sample-rate fails cleanly (discovery rejects <= 0,
        # and cli.py also guards against a <= 0 sample_rate from resolve_instance).
        _write_instance_file(
            instances_dir,
            uuid="44444444-4444-4444-4444-444444444444",
            port=srv.port,
            track_name="Bad Rate Track",
            sample_rate=0.0,
        )
        res_bad_inst_sr = runner.invoke(
            main,
            ["capture", "--track", "Bad Rate Track", "--start-sec", "0.0", "--end-sec", "1.0", "--json"],
        )
        assert res_bad_inst_sr.exit_code == 1
        assert "no live pitchnet instance" in json.loads(res_bad_inst_sr.stderr)["error"].lower()

        from pitchnet_reaper.discovery import InstanceDescriptor

        bad_desc = InstanceDescriptor(
            uuid="55555555-5555-5555-5555-555555555555",
            pid=os.getpid(),
            port=srv.port,
            track_name="Bad Rate Direct",
            format="VST3",
            sample_rate=0.0,
            path=instances_dir / "5555.json",
            alive=True,
        )
        monkeypatch.setattr("pitchnet_reaper.cli.resolve_instance", lambda *args, **kwargs: bad_desc)
        res_bad_cli_sr = runner.invoke(
            main,
            ["capture", "--track", "Bad Rate Direct", "--start-sec", "0.0", "--end-sec", "1.0", "--json"],
        )
        assert res_bad_cli_sr.exit_code == 1
        assert "sample rate" in json.loads(res_bad_cli_sr.stderr)["error"].lower()
