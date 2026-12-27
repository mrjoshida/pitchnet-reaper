"""Tests for PitchNet instance descriptor discovery and REAPER track matching."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from pitchnet_reaper.discovery import (
    ENV_IPC_DIR,
    InstanceAmbiguousError,
    InstanceNotFoundError,
    discover_instances,
    get_instances_dir,
    is_pid_alive,
    is_port_reachable,
    load_descriptor,
    match_instances_to_rpp,
    probe_port_status,
    prune_stale_descriptors,
    resolve_instance,
)
from pitchnet_reaper.rpp import parse_rpp_text


def _write_descriptor(
    directory: Path,
    filename: str,
    *,
    uuid: str,
    pid: int,
    port: int,
    track_name: str,
    fmt: str = "VST3",
    sample_rate: float = 48000.0,
) -> Path:
    path = directory / filename
    payload = {
        "uuid": uuid,
        "pid": pid,
        "port": port,
        "track_name": track_name,
        "format": fmt,
        "sample_rate": sample_rate,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_get_instances_dir_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_IPC_DIR, str(tmp_path))
    assert get_instances_dir() == tmp_path
    explicit = tmp_path / "custom"
    assert get_instances_dir(explicit) == explicit


def test_is_pid_alive_handles_permission_and_lookup_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    assert is_pid_alive(os.getpid()) is True
    assert is_pid_alive(0) is False
    assert is_pid_alive(-10) is False

    def raise_lookup(pid: int, sig: int) -> None:
        raise ProcessLookupError

    def raise_perm(pid: int, sig: int) -> None:
        raise PermissionError

    monkeypatch.setattr(os, "kill", raise_lookup)
    assert is_pid_alive(99999) is False

    monkeypatch.setattr(os, "kill", raise_perm)
    assert is_pid_alive(12345) is True


def test_load_descriptor_rejects_malformed_and_invalid_schemas(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert load_descriptor(bad_json) is None

    bool_pid = tmp_path / "bool_pid.json"
    bool_pid.write_text(
        json.dumps(
            {
                "uuid": "abc",
                "pid": True,
                "port": 50000,
                "track_name": "Vox",
                "format": "VST3",
                "sample_rate": 48000,
            }
        ),
        encoding="utf-8",
    )
    assert load_descriptor(bool_pid) is None

    bad_port = tmp_path / "bad_port.json"
    bad_port.write_text(
        json.dumps(
            {
                "uuid": "abc",
                "pid": os.getpid(),
                "port": 70000,
                "track_name": "Vox",
                "format": "VST3",
                "sample_rate": 48000,
            }
        ),
        encoding="utf-8",
    )
    assert load_descriptor(bad_port) is None

    nan_sr = tmp_path / "nan_sr.json"
    nan_sr.write_text(
        '{"uuid": "abc", "pid": 123, "port": 50000, "track_name": "Vox", "format": "VST3", "sample_rate": NaN}',
        encoding="utf-8",
    )
    assert load_descriptor(nan_sr) is None

    inf_sr = tmp_path / "inf_sr.json"
    inf_sr.write_text(
        '{"uuid": "abc", "pid": 123, "port": 50000, "track_name": "Vox", "format": "VST3", "sample_rate": Infinity}',
        encoding="utf-8",
    )
    assert load_descriptor(inf_sr) is None


def test_discover_filters_and_prunes_stale_descriptors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_pid = os.getpid()
    dead_pid = 999998

    monkeypatch.setattr(
        "pitchnet_reaper.discovery.is_pid_alive",
        lambda pid: pid == live_pid,
    )
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status",
        lambda port, timeout=0.15: "open" if port == 54321 else "refused",
    )

    live_file = _write_descriptor(
        tmp_path,
        "1111.json",
        uuid="11111111-0000-0000-0000-000000000001",
        pid=live_pid,
        port=54321,
        track_name="Lead Vox",
    )
    dead_file = _write_descriptor(
        tmp_path,
        "2222.json",
        uuid="22222222-0000-0000-0000-000000000002",
        pid=dead_pid,
        port=54322,
        track_name="Old Vox",
    )
    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{broken", encoding="utf-8")

    live_only = discover_instances(tmp_path)
    assert [inst.track_name for inst in live_only] == ["Lead Vox"]
    assert dead_file.exists()

    with_stale = discover_instances(tmp_path, include_stale=True)
    assert len(with_stale) == 2

    removed = prune_stale_descriptors(tmp_path)
    assert removed == [dead_file, corrupt_file]
    assert not dead_file.exists()
    assert not corrupt_file.exists()
    assert live_file.exists()


def test_discover_excludes_and_prunes_zombie_closed_port_descriptors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_pid = os.getpid()
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status",
        lambda port, timeout=0.15: "open" if port == 54321 else "refused",
    )

    live_file = _write_descriptor(
        tmp_path,
        "live.json",
        uuid="11111111-0000-0000-0000-000000000001",
        pid=live_pid,
        port=54321,
        track_name="Lead Vox",
    )
    zombie_file = _write_descriptor(
        tmp_path,
        "zombie.json",
        uuid="22222222-0000-0000-0000-000000000002",
        pid=live_pid,
        port=59998,
        track_name="Zombie Vox",
    )
    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("not json", encoding="utf-8")

    live_only = discover_instances(tmp_path)
    assert [inst.track_name for inst in live_only] == ["Lead Vox"]

    with_stale = discover_instances(tmp_path, include_stale=True)
    by_name = {inst.track_name: inst for inst in with_stale}
    assert by_name["Lead Vox"].alive is True
    assert by_name["Zombie Vox"].alive is False

    pruned_via_discover = discover_instances(tmp_path, prune_stale=True)
    assert [inst.track_name for inst in pruned_via_discover] == ["Lead Vox"]
    assert live_file.exists()
    assert not zombie_file.exists()
    assert not corrupt_file.exists()
    assert is_port_reachable(0) is False


def test_transient_port_timeout_does_not_unlink_live_descriptor_and_dir_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_pid = os.getpid()
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status",
        lambda port, timeout=0.15: "transient",
    )

    live_file = _write_descriptor(
        tmp_path,
        "busy.json",
        uuid="33333333-0000-0000-0000-000000000003",
        pid=live_pid,
        port=54325,
        track_name="Busy Vox",
    )
    # A directory named *.json must be safely ignored (no IsADirectoryError)
    fake_dir = tmp_path / "weird.json"
    fake_dir.mkdir()

    assert discover_instances(tmp_path, prune_stale=True) == []
    assert live_file.exists()
    assert fake_dir.exists()

    removed = prune_stale_descriptors(tmp_path)
    assert removed == []
    assert live_file.exists()
    assert fake_dir.exists()


def test_resolve_instance_by_track_and_uuid_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_pid = os.getpid()
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status",
        lambda port, timeout=0.15: "open",
    )

    _write_descriptor(
        tmp_path,
        "a.json",
        uuid="aaaa1111-0000-0000-0000-000000000001",
        pid=live_pid,
        port=51001,
        track_name="Lead Vox",
    )
    _write_descriptor(
        tmp_path,
        "b.json",
        uuid="aaab2222-0000-0000-0000-000000000002",
        pid=live_pid,
        port=51002,
        track_name="Harmony High",
    )

    assert resolve_instance("lead vox", tmp_path).port == 51001
    assert resolve_instance("AAAB2222", tmp_path).track_name == "Harmony High"

    with pytest.raises(InstanceAmbiguousError):
        resolve_instance("aaa", tmp_path)

    with pytest.raises(InstanceNotFoundError):
        resolve_instance("Drums", tmp_path)


def test_match_instances_to_rpp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status",
        lambda port, timeout=0.15: "open",
    )
    _write_descriptor(
        tmp_path,
        "a.json",
        uuid="1111-uuid",
        pid=os.getpid(),
        port=51001,
        track_name="Lead Vox",
    )
    _write_descriptor(
        tmp_path,
        "b.json",
        uuid="2222-uuid",
        pid=os.getpid(),
        port=51002,
        track_name="Unmatched Track",
    )

    rpp = parse_rpp_text(
        """
        <REAPER_PROJECT 0.1 "7.0"
          <TRACK
            NAME "Guide Piano"
          >
          <TRACK
            NAME "lead vox"
          >
        >
        """
    )
    instances = discover_instances(tmp_path)
    matched = match_instances_to_rpp(instances, rpp)
    by_name = {item["track_name"]: item for item in matched}

    assert by_name["Lead Vox"]["rpp_track_index"] == 2
    assert by_name["Lead Vox"]["rpp_track_name"] == "lead vox"
    assert by_name["Unmatched Track"]["rpp_track_index"] is None
    assert probe_port_status(True) == "refused"


def test_discover_and_resolve_filter_explicit_ara_stubs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_pid = os.getpid()
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status",
        lambda port, timeout=0.15: "open",
    )

    primary_path = _write_descriptor(
        tmp_path,
        "primary.json",
        uuid="aaaa1111-0000-0000-0000-000000000001",
        pid=live_pid,
        port=52001,
        track_name="Lead Vox",
    )
    primary_payload = json.loads(primary_path.read_text(encoding="utf-8"))
    primary_payload.update(
        {
            "role": "primary",
            "ara_bound": True,
            "ara_roles": ["playback", "editor_view"],
            "has_editor": True,
            "has_project": True,
            "note_count": 30,
        }
    )
    primary_path.write_text(json.dumps(primary_payload), encoding="utf-8")

    stub_path = _write_descriptor(
        tmp_path,
        "stub.json",
        uuid="bbbb2222-0000-0000-0000-000000000002",
        pid=live_pid,
        port=52002,
        track_name="Lead Vox",
    )
    stub_payload = json.loads(stub_path.read_text(encoding="utf-8"))
    stub_payload.update(
        {
            "role": "ara_playback_stub",
            "ara_bound": True,
            "ara_roles": ["playback"],
            "has_editor": False,
            "has_project": False,
            "note_count": 0,
        }
    )
    stub_path.write_text(json.dumps(stub_payload), encoding="utf-8")

    filtered = discover_instances(tmp_path)
    assert [i.uuid for i in filtered] == ["aaaa1111-0000-0000-0000-000000000001"]
    assert filtered[0].ara_roles == ("playback", "editor_view")
    assert filtered[0].note_count == 30

    with_stubs = discover_instances(tmp_path, include_stubs=True)
    assert len(with_stubs) == 2
    assert any(i.is_ara_stub for i in with_stubs)

    # Bare track name resolves cleanly to primary; exact UUID can still reach the stub.
    assert resolve_instance("Lead Vox", tmp_path, probe_state=False).port == 52001
    assert (
        resolve_instance("bbbb2222-0000-0000-0000-000000000002", tmp_path, probe_state=False).port
        == 52002
    )


def test_resolve_legacy_same_pid_disambiguation_and_ambiguity_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status",
        lambda port, timeout=0.15: "open",
    )

    _write_descriptor(
        tmp_path,
        "a.json",
        uuid="aaaa1111-0000-0000-0000-000000000001",
        pid=4242,
        port=53001,
        track_name="Lead Vox",
    )
    _write_descriptor(
        tmp_path,
        "b.json",
        uuid="bbbb2222-0000-0000-0000-000000000002",
        pid=4242,
        port=53002,
        track_name="Lead Vox",
    )

    # Case 1: 1 active + 1 empty stub on same PID -> resolves to active
    monkeypatch.setattr(
        "pitchnet_reaper.discovery._probe_candidate_activity",
        lambda inst, timeout=1.5: "active" if inst.port == 53001 else "stub",
    )
    assert resolve_instance("Lead Vox", tmp_path).port == 53001

    # Case 2: 2 active tracks with same name -> still ambiguous
    monkeypatch.setattr(
        "pitchnet_reaper.discovery._probe_candidate_activity",
        lambda inst, timeout=1.5: "active",
    )
    with pytest.raises(InstanceAmbiguousError):
        resolve_instance("Lead Vox", tmp_path)

    # Case 3: 2 empty tracks with same name -> still ambiguous
    monkeypatch.setattr(
        "pitchnet_reaper.discovery._probe_candidate_activity",
        lambda inst, timeout=1.5: "stub",
    )
    with pytest.raises(InstanceAmbiguousError):
        resolve_instance("Lead Vox", tmp_path)

    # Case 4: 1 active + 1 empty stub on DIFFERENT PIDs -> still ambiguous
    diff_pid_dir = tmp_path / "diff_pid"
    diff_pid_dir.mkdir()
    _write_descriptor(
        diff_pid_dir,
        "a.json",
        uuid="aaaa1111-0000-0000-0000-000000000001",
        pid=4242,
        port=53001,
        track_name="Lead Vox",
    )
    _write_descriptor(
        diff_pid_dir,
        "b.json",
        uuid="bbbb2222-0000-0000-0000-000000000002",
        pid=9999,
        port=53002,
        track_name="Lead Vox",
    )
    monkeypatch.setattr(
        "pitchnet_reaper.discovery._probe_candidate_activity",
        lambda inst, timeout=1.5: "active" if inst.port == 53001 else "stub",
    )
    with pytest.raises(InstanceAmbiguousError):
        resolve_instance("Lead Vox", diff_pid_dir)


def test_load_descriptor_tolerates_malformed_optional_fields(tmp_path: Path) -> None:
    path = tmp_path / "partial.json"
    path.write_text(
        json.dumps(
            {
                "uuid": "cccc3333",
                "pid": os.getpid(),
                "port": 54001,
                "track_name": "Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
                "role": "",
                "ara_bound": "yes",
                "ara_roles": ["playback", 123, " "],
                "has_editor": 1,
                "has_project": "true",
                "note_count": True,
            }
        ),
        encoding="utf-8",
    )
    desc = load_descriptor(path)
    assert desc is not None
    assert desc.role == "primary"
    assert desc.ara_bound is False
    assert desc.ara_roles == ("playback",)
    assert desc.has_editor is False
    assert desc.has_project is None
    assert desc.note_count is None
