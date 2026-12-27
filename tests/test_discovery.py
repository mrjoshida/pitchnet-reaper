"""Tests for PitchNet instance descriptor discovery and REAPER track matching."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest

from pitchnet_reaper.discovery import (
    ENV_IPC_DIR,
    InstanceAmbiguousError,
    InstanceDescriptor,
    InstanceNotFoundError,
    _probe_candidate_activity,
    _safe_unlink,
    discover_instances,
    find_exact_uuid_instance,
    get_instances_dir,
    is_pid_alive,
    is_playback_only_ara_stub,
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
    assert desc.ara_roles_valid is False
    assert desc.has_editor is None
    assert desc.has_project is None
    assert desc.note_count is None

    # Invalid ara_roles (["playback", 123, " "] or ["playback", None]) or omitted/malformed has_editor
    # must prevent is_ara_stub from classifying as a stub
    invalid_roles_stub = tmp_path / "invalid_roles_stub.json"
    invalid_roles_stub.write_text(
        json.dumps(
            {
                "uuid": "inv-roles-1",
                "pid": os.getpid(),
                "port": 54003,
                "track_name": "Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
                "role": "primary",
                "ara_bound": True,
                "ara_roles": ["playback", 123, " "],
                "has_editor": False,
                "has_project": False,
            }
        ),
        encoding="utf-8",
    )
    inv_desc = load_descriptor(invalid_roles_stub)
    assert inv_desc is not None
    assert inv_desc.ara_roles_valid is False
    assert inv_desc.is_ara_stub is False

    for idx, bad_editor in enumerate([None, "true", 1]):
        payload = {
            "uuid": f"bad-ed-{idx}",
            "pid": os.getpid(),
            "port": 54004,
            "track_name": "Vox",
            "format": "VST3",
            "sample_rate": 48000.0,
            "role": "primary",
            "ara_bound": True,
            "ara_roles": ["playback"],
            "has_project": False,
        }
        if bad_editor is not None:
            payload["has_editor"] = bad_editor
        p = tmp_path / f"bad_editor_{idx}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        d = load_descriptor(p)
        assert d is not None
        assert d.has_editor is None
        assert d.is_ara_stub is False


def test_load_descriptor_hardening_and_to_dict_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert is_pid_alive(True) is False  # type: ignore[arg-type]
    assert is_pid_alive(10**20) is False

    # pid > INT32_MAX
    big_pid = tmp_path / "big_pid.json"
    big_pid.write_text(
        json.dumps(
            {
                "uuid": "pid-big",
                "pid": 10**20,
                "port": 54001,
                "track_name": "Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
            }
        ),
        encoding="utf-8",
    )
    assert load_descriptor(big_pid) is None

    # 400-digit integer sample_rate triggers OverflowError in float()
    big_sr = tmp_path / "big_sr.json"
    big_sr.write_text(
        '{"uuid":"sr-big","pid":123,"port":54001,"track_name":"Vox","format":"VST3","sample_rate":'
        + ("9" * 400)
        + "}",
        encoding="utf-8",
    )
    assert load_descriptor(big_sr) is None

    # >4300-digit integer triggers ValueError in json.loads()
    huge_int = tmp_path / "huge_int.json"
    huge_int.write_text(
        '{"uuid":"huge","pid":' + ("1" * 4500) + ',"port":54001,"track_name":"Vox","format":"VST3","sample_rate":48000}',
        encoding="utf-8",
    )
    assert load_descriptor(huge_int) is None

    # >1 MiB descriptor file rejected
    oversized = tmp_path / "oversized.json"
    oversized.write_text(
        json.dumps(
            {
                "uuid": "big",
                "pid": os.getpid(),
                "port": 54001,
                "track_name": "A" * (1_048_576 + 100),
                "format": "VST3",
                "sample_rate": 48000.0,
            }
        ),
        encoding="utf-8",
    )
    assert load_descriptor(oversized) is None

    # Whitespace-padded role and invalid negative/float/string note_count
    for idx, bad_nc in enumerate([-1, 1.5, "5"]):
        p = tmp_path / f"bad_nc_{idx}.json"
        p.write_text(
            json.dumps(
                {
                    "uuid": f"nc-{idx}",
                    "pid": os.getpid(),
                    "port": 54001,
                    "track_name": "Vox",
                    "format": "VST3",
                    "sample_rate": 48000.0,
                    "role": "  ara_playback_stub  ",
                    "note_count": bad_nc,
                }
            ),
            encoding="utf-8",
        )
        d = load_descriptor(p)
        assert d is not None
        assert d.role == "ara_playback_stub"
        assert d.is_ara_stub is True
        assert d.note_count is None

    # Legacy 6-field descriptor defaults in to_dict()
    legacy = _write_descriptor(
        tmp_path,
        "legacy.json",
        uuid="legacy-1111",
        pid=os.getpid(),
        port=54002,
        track_name="Legacy Vox",
    )
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    legacy_desc = load_descriptor(legacy)
    assert legacy_desc is not None
    assert legacy_desc.to_dict() == {
        "uuid": "legacy-1111",
        "pid": os.getpid(),
        "port": 54002,
        "track_name": "Legacy Vox",
        "format": "VST3",
        "sample_rate": 48000.0,
        "base_url": "http://127.0.0.1:54002",
        "alive": True,
        "path": str(legacy),
        "role": "primary",
        "ara_bound": False,
        "ara_roles": [],
        "has_editor": None,
        "has_project": None,
        "note_count": None,
    }

    # Deeply nested JSON triggers RecursionError -> returns None cleanly
    nested_json = tmp_path / "deep.json"
    depth = 1500
    nested_json.write_text(("[" * depth) + "1" + ("]" * depth), encoding="utf-8")
    assert load_descriptor(nested_json) is None

    # FIFO descriptor must not hang and must return None
    if hasattr(os, "mkfifo"):
        fifo_path = tmp_path / "pipe.json"
        os.mkfifo(fifo_path)
        assert load_descriptor(fifo_path) is None

    # POSIX uid/mode check, custom 0o777 dir, pitchnet parent check, and safe prune guards
    if os.name == "posix":
        monkeypatch.setattr("os.geteuid", lambda: os.getuid() + 1)
        assert load_descriptor(legacy) is None
        monkeypatch.undo()

        # Group/world-writable descriptor must NOT be loaded or unlinked by prune_stale_descriptors
        perm_dir = tmp_path / "perm_dir"
        perm_dir.mkdir(0o700)
        writable_desc = perm_dir / "writable.json"
        writable_desc.write_text("{broken", encoding="utf-8")
        writable_desc.chmod(0o666)
        assert load_descriptor(writable_desc) is None
        assert prune_stale_descriptors(perm_dir, probe_port=False) == []
        assert writable_desc.exists()

        # Oversized (>1 MiB) and OSError (EACCES) descriptors must NOT be unlinked by prune_stale
        over_in_dir = perm_dir / "oversized.json"
        over_in_dir.write_text("{" + (" " * (1_048_576 + 10)) + "}", encoding="utf-8")
        no_read = perm_dir / "noread.json"
        no_read.write_text("{broken", encoding="utf-8")
        no_read.chmod(0o000)
        assert prune_stale_descriptors(perm_dir, probe_port=False) == []
        assert over_in_dir.exists()
        assert no_read.exists()
        assert writable_desc.exists()
        writable_desc.chmod(0o600)
        no_read.chmod(0o600)

        # Foreign-owned descriptor must NOT be unlinked by prune_stale_descriptors
        monkeypatch.setattr("os.geteuid", lambda: os.getuid() + 1)
        assert prune_stale_descriptors(perm_dir, probe_port=False) == []
        assert over_in_dir.exists()
        monkeypatch.undo()

        # Custom 0o777 PITCHNET_IPC_DIR rejected unconditionally
        custom_unsafe = tmp_path / "custom_unsafe"
        custom_unsafe.mkdir()
        custom_unsafe.chmod(0o777)
        _write_descriptor(
            custom_unsafe,
            "1111.json",
            uuid="shared-1",
            pid=os.getpid(),
            port=54009,
            track_name="Shared",
        )
        assert discover_instances(custom_unsafe, probe_port=False) == []
        assert prune_stale_descriptors(custom_unsafe, probe_port=False) == []
        custom_unsafe.chmod(0o700)

        # Writable pitchnet parent dir rejected
        pitchnet_parent = tmp_path / "pitchnet"
        pitchnet_parent.mkdir()
        pitchnet_instances = pitchnet_parent / "instances"
        pitchnet_instances.mkdir(0o700)
        _write_descriptor(
            pitchnet_instances,
            "1111.json",
            uuid="parent-1",
            pid=os.getpid(),
            port=54010,
            track_name="Parent",
        )
        pitchnet_parent.chmod(0o777)
        assert discover_instances(pitchnet_instances, probe_port=False) == []
        assert prune_stale_descriptors(pitchnet_instances, probe_port=False) == []
        pitchnet_parent.chmod(0o700)
        assert len(discover_instances(pitchnet_instances, probe_port=False)) == 1


def test_symlinks_duplicate_uuids_and_dead_stubs_in_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_pid = os.getpid()
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: pid == live_pid)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status",
        lambda port, timeout=0.15: "open" if port == 54101 else "refused",
    )

    outside_target = tmp_path / "outside_target.txt"
    outside_target.write_text(
        json.dumps(
            {
                "uuid": "sym-uuid",
                "pid": live_pid,
                "port": 54101,
                "track_name": "Symlink Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
            }
        ),
        encoding="utf-8",
    )
    inst_dir = tmp_path / "instances"
    inst_dir.mkdir()
    valid_link = inst_dir / "valid_link.json"
    valid_link.symlink_to(outside_target)
    broken_link = inst_dir / "broken_link.json"
    broken_link.symlink_to(tmp_path / "nonexistent.json")

    assert load_descriptor(valid_link) is None
    assert load_descriptor(broken_link) is None
    assert discover_instances(inst_dir) == []
    assert prune_stale_descriptors(inst_dir) == []
    assert valid_link.is_symlink()
    assert broken_link.is_symlink()
    assert outside_target.exists()

    # Dead/refused ARA stub must stay hidden when include_stale=True, include_stubs=False
    dead_stub = inst_dir / "dead_stub.json"
    dead_stub.write_text(
        json.dumps(
            {
                "uuid": "dead-stub-0000",
                "pid": 999991,
                "port": 54199,
                "track_name": "Lead Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
                "role": "ara_playback_stub",
                "ara_bound": True,
                "ara_roles": ["playback"],
                "has_editor": False,
                "has_project": False,
            }
        ),
        encoding="utf-8",
    )
    assert discover_instances(inst_dir, include_stale=True, include_stubs=False) == []
    assert len(discover_instances(inst_dir, include_stale=True, include_stubs=True)) == 1

    # Duplicate UUID across two files deduplicates deterministically, preferring live over stale
    # and non-stub over stub even when the stub sorts first
    dup_stale = _write_descriptor(
        inst_dir,
        "a_stale.json",
        uuid="dup-uuid-1111",
        pid=999991,
        port=54101,
        track_name="Lead Vox",
    )
    dup_live = _write_descriptor(
        inst_dir,
        "b_live.json",
        uuid="dup-uuid-1111",
        pid=live_pid,
        port=54101,
        track_name="Lead Vox",
    )
    assert dup_stale.exists() and dup_live.exists()
    deduped = discover_instances(inst_dir, include_stale=True, include_stubs=False)
    assert len(deduped) == 1
    assert deduped[0].alive is True
    assert deduped[0].path == dup_live

    dup_dir = tmp_path / "dup_stub_vs_primary"
    dup_dir.mkdir()
    stub_first = dup_dir / "a_stub.json"
    stub_first.write_text(
        json.dumps(
            {
                "uuid": "dup-2222-0000-0000-000000000002",
                "pid": live_pid,
                "port": 54101,
                "track_name": "Lead Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
                "role": "ara_playback_stub",
                "ara_bound": True,
                "ara_roles": ["playback"],
                "has_editor": False,
                "has_project": False,
            }
        ),
        encoding="utf-8",
    )
    primary_second = dup_dir / "b_primary.json"
    primary_second.write_text(
        json.dumps(
            {
                "uuid": "dup-2222-0000-0000-000000000002",
                "pid": live_pid,
                "port": 54101,
                "track_name": "Lead Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
                "role": "primary",
                "ara_bound": True,
                "ara_roles": ["playback", "editor_view"],
                "has_editor": True,
                "has_project": True,
            }
        ),
        encoding="utf-8",
    )
    assert stub_first.exists() and primary_second.exists()
    all_deduped = discover_instances(dup_dir, include_stubs=True)
    assert len(all_deduped) == 1
    assert all_deduped[0].path == primary_second
    assert all_deduped[0].is_ara_stub is False

    exact_found = find_exact_uuid_instance("dup-2222-0000-0000-000000000002", dup_dir)
    assert exact_found is not None
    assert exact_found.path == primary_second

    # Short-circuit: when include_stubs=False and prune_stale=False, stub ports are not TCP-probed
    probed_ports: list[int] = []
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status",
        lambda port, timeout=0.15: probed_ports.append(port) or "open",
    )
    assert discover_instances(dup_dir, include_stubs=False, prune_stale=False) == [all_deduped[0]]
    assert probed_ports == [54101]


def test_stub_filtering_in_track_and_uuid_prefix_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status",
        lambda port, timeout=0.15: "open",
    )

    stub_only_dir = tmp_path / "stub_only"
    stub_only_dir.mkdir()
    stub_path = stub_only_dir / "stub.json"
    stub_path.write_text(
        json.dumps(
            {
                "uuid": "aaab2222-0000-0000-0000-000000000002",
                "pid": os.getpid(),
                "port": 52102,
                "track_name": "Lead Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
                "role": "ara_playback_stub",
                "ara_bound": True,
                "ara_roles": ["playback"],
                "has_editor": False,
                "has_project": False,
            }
        ),
        encoding="utf-8",
    )

    # Lone stub rejected by track name or prefix unless include_stubs=True or exact full UUID
    with pytest.raises(InstanceNotFoundError):
        resolve_instance("Lead Vox", stub_only_dir, probe_state=False)
    with pytest.raises(InstanceNotFoundError):
        resolve_instance("aaab", stub_only_dir, probe_state=False)
    assert (
        resolve_instance("Lead Vox", stub_only_dir, probe_state=False, include_stubs=True).port
        == 52102
    )
    assert (
        resolve_instance(
            "aaab2222-0000-0000-0000-000000000002", stub_only_dir, probe_state=False
        ).port
        == 52102
    )

    # Prefix collision between primary (aaaa1111) and stub (aaab2222) resolves cleanly to primary
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    (mixed_dir / "primary.json").write_text(
        json.dumps(
            {
                "uuid": "aaaa1111-0000-0000-0000-000000000001",
                "pid": os.getpid(),
                "port": 52101,
                "track_name": "Lead Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
                "role": "primary",
                "ara_bound": True,
                "ara_roles": ["playback", "editor_view"],
                "has_editor": True,
                "has_project": True,
            }
        ),
        encoding="utf-8",
    )
    (mixed_dir / "stub.json").write_text(stub_path.read_text(encoding="utf-8"), encoding="utf-8")

    assert resolve_instance("aa", mixed_dir, probe_state=False).port == 52101
    with pytest.raises(InstanceNotFoundError):
        resolve_instance("aaab", mixed_dir, probe_state=False)
    assert resolve_instance("aaab", mixed_dir, probe_state=False, include_stubs=True).port == 52102
    assert (
        resolve_instance("aaab2222-0000-0000-0000-000000000002", mixed_dir, probe_state=False).port
        == 52102
    )


def test_probe_candidate_activity_matrix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pitchnet_reaper.client import PitchNetClient

    inst = InstanceDescriptor(
        uuid="probe-1",
        pid=os.getpid(),
        port=55555,
        track_name="Lead Vox",
        format="VST3",
        sample_rate=48000.0,
        path=tmp_path / "probe.json",
        alive=True,
        has_project=True,
        note_count=30,
    )

    def run_probe(
        state_payload: dict[str, object] | Exception,
        notes_payload: list[dict[str, object]] | None = None,
        *,
        status: int = 200,
    ) -> str:
        def handler(request: httpx.Request) -> httpx.Response:
            if isinstance(state_payload, Exception):
                raise state_payload
            if status >= 400:
                return httpx.Response(status, json={"error": "boom"})
            if request.url.path == "/state":
                return httpx.Response(200, json=state_payload)
            if request.url.path == "/notes":
                return httpx.Response(200, json=notes_payload if notes_payload is not None else [])
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            "pitchnet_reaper.client.PitchNetClient",
            lambda base_url, timeout=1.5: PitchNetClient(
                base_url, timeout=timeout, transport=transport
            ),
        )
        return _probe_candidate_activity(inst)

    # Non-ARA empty track -> unknown (not stub!)
    assert run_probe({"ara_bound": False, "has_project": False}) == "unknown"
    # editor_renderer / editor_view / empty / malformed ara_roles with has_project=False -> unknown
    assert (
        run_probe({"ara_bound": True, "ara_roles": ["playback", "editor_renderer"], "has_project": False})
        == "unknown"
    )
    assert (
        run_probe({"ara_bound": True, "ara_roles": ["editor_renderer"], "has_project": False})
        == "unknown"
    )
    assert run_probe({"ara_bound": True, "ara_roles": [], "has_project": False}) == "unknown"
    assert (
        run_probe({"ara_bound": True, "ara_roles": [123, " "], "has_project": False}) == "unknown"
    )
    assert (
        run_probe(
            {
                "ara_bound": True,
                "ara_roles": ["editor_renderer", " editor_view "],
                "has_project": False,
            }
        )
        == "unknown"
    )
    # Unhydrated primary -> unknown
    assert (
        run_probe(
            {
                "role": "primary",
                "ara_bound": True,
                "ara_roles": ["editor_renderer", "editor_view"],
                "has_editor": False,
                "has_project": False,
            }
        )
        == "unknown"
    )
    # Real unhydrated archive-shell playback stub -> stub
    assert (
        run_probe(
            {
                "role": "primary",
                "ara_bound": True,
                "ara_roles": ["playback"],
                "has_editor": False,
                "has_project": False,
                "note_count": 30,
            }
        )
        == "stub"
    )
    # Contradictory role="ara_playback_stub" with has_project=True -> active
    assert run_probe({"role": "ara_playback_stub", "has_project": True}) == "active"
    # Case/whitespace padded role with has_project=False -> stub
    assert run_probe({"role": "  ARA_Playback_Stub  ", "has_project": False}) == "stub"

    # Omitted has_project with note_count=30 -> active; malformed non-bool has_project -> unknown
    assert (
        run_probe({"ara_bound": True, "ara_roles": ["playback"], "note_count": 30}) == "active"
    )
    assert (
        run_probe(
            {"ara_bound": True, "ara_roles": ["playback"], "has_project": "true", "note_count": 30}
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"ara_bound": True, "ara_roles": ["playback"], "has_project": 1, "note_count": 30}
        )
        == "unknown"
    )

    # Stale descriptor note_count/has_project ignored when live /state returns note_count=0 & empty /notes
    assert (
        run_probe({"note_count": 0, "region_count": 0, "key": "C", "scale": "chromatic"}, [])
        == "stub"
    )
    # Non-ARA region_count=1 C chromatic is unknown, not stub
    assert (
        run_probe({"note_count": 0, "region_count": 1, "key": "C", "scale": "chromatic"}, [])
        == "unknown"
    )
    # Omitted region_count -> unknown
    assert run_probe({"key": "C", "scale": "chromatic"}, []) == "unknown"
    # Non-default key with region_count=0 -> unknown
    assert run_probe({"region_count": 0, "key": "G", "scale": "major"}, []) == "unknown"
    # Explicit ara_bound=False never stub in legacy path
    assert (
        run_probe({"ara_bound": False, "region_count": 0, "key": "C", "scale": "chromatic"}, [])
        == "unknown"
    )
    # Legacy ara_bound=True playback-only with empty live notes -> stub
    assert (
        run_probe(
            {"ara_bound": True, "ara_roles": ["playback"], "has_editor": False, "region_count": 1},
            [],
        )
        == "stub"
    )
    # Legacy region_count=0 C chromatic with has_editor=True, non-playback roles, or malformed roles -> unknown
    assert (
        run_probe(
            {"region_count": 0, "key": "C", "scale": "chromatic", "has_editor": True},
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"region_count": 0, "key": "C", "scale": "chromatic", "ara_roles": ["editor_view"]},
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"region_count": 0, "key": "C", "scale": "chromatic", "ara_roles": ["editor_renderer"]},
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {
                "ara_bound": True,
                "ara_roles": ["playback", 123],
                "has_editor": False,
                "region_count": 0,
                "key": "C",
                "scale": "chromatic",
            },
            [],
        )
        == "unknown"
    )
    # Omitted or malformed has_editor with ara_roles=["playback"], has_project=False -> unknown
    for bad_ed in (None, "true", 1):
        payload: dict[str, object] = {
            "role": "primary",
            "ara_bound": True,
            "ara_roles": ["playback"],
            "has_project": False,
        }
        if bad_ed is not None:
            payload["has_editor"] = bad_ed
        assert run_probe(payload, []) == "unknown"

    # Legacy malformed ara_roles (omitted ara_bound), non-bool ara_bound, and invalid/non-primary role -> unknown
    assert (
        run_probe(
            {"ara_roles": ["playback", 123], "region_count": 0, "key": "C", "scale": "chromatic"},
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"ara_bound": "true", "region_count": 0, "key": "C", "scale": "chromatic"},
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"role": "editor", "region_count": 0, "key": "C", "scale": "chromatic"},
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"role": 123, "region_count": 0, "key": "C", "scale": "chromatic"},
            [],
        )
        == "unknown"
    )

    # Bool note_count must not be treated as 1 > 0
    assert run_probe({"note_count": True}, []) == "unknown"

    # HTTP 500 and timeout -> unknown
    assert run_probe({}, status=500) == "unknown"
    assert run_probe(httpx.ReadTimeout("timed out")) == "unknown"
    assert is_playback_only_ara_stub("ara_playback_stub", False, (), False, True) is False
    assert is_playback_only_ara_stub("ara_playback_stub", False, (), None, None) is False
    assert is_playback_only_ara_stub("ara_playback_stub", None, (), None, None) is True
    assert is_playback_only_ara_stub("ara_playback_stub", True, ("playback",), True, False) is False
    assert is_playback_only_ara_stub("ara_playback_stub", True, ("editor_view",), False, False) is False
    assert is_playback_only_ara_stub("ara_playback_stub", True, None, False, False) is False
    assert is_playback_only_ara_stub("ara_playback_stub", True, ("playback",), False, "false") is False

    # Explicit JSON null / contradictory fields in _probe_candidate_activity -> unknown
    assert (
        run_probe(
            {"role": "ara_playback_stub", "ara_roles": None, "has_project": False},
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"role": "ara_playback_stub", "has_editor": None, "has_project": False},
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"role": "ara_playback_stub", "has_project": None},
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"role": "ara_playback_stub", "ara_bound": False, "has_project": False},
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"ara_bound": False, "ara_roles": ["playback"]},
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"note_count": -1, "region_count": 0, "key": "C", "scale": "chromatic"},
            [],
        )
        == "unknown"
    )
    # M3: explicit role='primary' without has_editor must not use legacy stub fallback
    assert (
        run_probe(
            {"role": "primary", "region_count": 0, "key": "C", "scale": "chromatic"},
            [],
        )
        == "unknown"
    )

    # resolve_instance deduplicates same-UUID candidates preferring primary over stub
    dup_stub = InstanceDescriptor(
        uuid="same-uuid-9999",
        pid=os.getpid(),
        port=56991,
        track_name="Lead Vox",
        format="VST3",
        sample_rate=48000.0,
        path=tmp_path / "a_stub.json",
        alive=True,
        role="ara_playback_stub",
        ara_bound=True,
        ara_roles=("playback",),
        has_editor=False,
        has_project=False,
    )
    dup_primary = InstanceDescriptor(
        uuid="same-uuid-9999",
        pid=os.getpid(),
        port=56992,
        track_name="Lead Vox",
        format="VST3",
        sample_rate=48000.0,
        path=tmp_path / "b_primary.json",
        alive=True,
        role="primary",
        ara_bound=True,
        ara_roles=("playback", "editor_view"),
        has_editor=True,
        has_project=True,
    )
    assert resolve_instance("same-uuid-9999", instances=[dup_stub, dup_primary]).port == 56992


def test_resolve_three_way_pool_short_circuit_and_multiple_explicit_stubs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = os.getpid()

    def make_inst(uuid: str, port: int, role: str = "primary") -> InstanceDescriptor:
        return InstanceDescriptor(
            uuid=uuid,
            pid=pid,
            port=port,
            track_name="Lead Vox",
            format="VST3",
            sample_rate=48000.0,
            path=tmp_path / f"{uuid}.json",
            alive=True,
            role=role,
        )

    i1, i2, i3 = make_inst("1111", 56001), make_inst("2222", 56002), make_inst("3333", 56003)

    # 1 unknown + 1 active + 1 stub -> breaks on unknown, does not probe remaining candidates
    unknown_probed: list[int] = []

    def probe_unknown_first(inst: InstanceDescriptor, timeout: float = 1.5) -> str:
        unknown_probed.append(inst.port)
        return {56001: "unknown", 56002: "active", 56003: "stub"}[inst.port]

    monkeypatch.setattr("pitchnet_reaper.discovery._probe_candidate_activity", probe_unknown_first)
    with pytest.raises(InstanceAmbiguousError):
        resolve_instance("Lead Vox", instances=[i1, i2, i3])
    assert unknown_probed == [56001]

    # 1 active + 2 stubs -> resolves to active
    monkeypatch.setattr(
        "pitchnet_reaper.discovery._probe_candidate_activity",
        lambda inst, timeout=1.5: "active" if inst.port == 56001 else "stub",
    )
    assert resolve_instance("Lead Vox", instances=[i1, i2, i3]).port == 56001

    # 2 active + 1 stub -> short-circuits after 2nd active (3rd never probed)
    probed: list[int] = []

    def probe_two_active(inst: InstanceDescriptor, timeout: float = 1.5) -> str:
        probed.append(inst.port)
        return "active" if inst.port in (56001, 56002) else "stub"

    monkeypatch.setattr("pitchnet_reaper.discovery._probe_candidate_activity", probe_two_active)
    with pytest.raises(InstanceAmbiguousError):
        resolve_instance("Lead Vox", instances=[i1, i2, i3])
    assert probed == [56001, 56002]

    # 2 explicit ara_playback_stub instances with same name/PID -> zero HTTP probes, ambiguous
    s1 = make_inst("stub-1", 56011, role="ara_playback_stub")
    s2 = make_inst("stub-2", 56012, role="ara_playback_stub")
    stub_probed: list[int] = []
    monkeypatch.setattr(
        "pitchnet_reaper.discovery._probe_candidate_activity",
        lambda inst, timeout=1.5: stub_probed.append(inst.port) or "stub",
    )
    with pytest.raises(InstanceAmbiguousError):
        resolve_instance("Lead Vox", instances=[s1, s2], include_stubs=True)
    assert stub_probed == []


def test_explicit_null_descriptors_parent_traversal_safe_unlink_and_live_uuid_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_pid = os.getpid()

    # Explicit JSON null and contradictory fields in load_descriptor mark validity flags False
    null_desc_path = tmp_path / "explicit_nulls.json"
    null_desc_path.write_text(
        json.dumps(
            {
                "uuid": "null-1111",
                "pid": live_pid,
                "port": 56100,
                "track_name": "Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
                "role": "ara_playback_stub",
                "ara_bound": False,
                "ara_roles": None,
                "has_editor": None,
                "has_project": None,
            }
        ),
        encoding="utf-8",
    )
    null_desc = load_descriptor(null_desc_path)
    assert null_desc is not None
    assert null_desc.ara_roles_valid is False
    assert null_desc.has_editor_valid is False
    assert null_desc.has_project_valid is False
    assert null_desc.ara_bound_present is True
    assert null_desc.is_ara_stub is False

    bad_role_path = tmp_path / "bad_role.json"
    bad_role_path.write_text(
        json.dumps(
            {
                "uuid": "bad-role-1",
                "pid": live_pid,
                "port": 56101,
                "track_name": "Vox",
                "format": "VST3",
                "sample_rate": 48000.0,
                "role": "editor",
                "ara_bound": True,
                "ara_roles": ["playback"],
                "has_editor": False,
                "has_project": False,
            }
        ),
        encoding="utf-8",
    )
    bad_role_desc = load_descriptor(bad_role_path)
    assert bad_role_desc is not None
    assert bad_role_desc.role_valid is False
    assert bad_role_desc.is_ara_stub is False

    # _safe_unlink inode mismatch, 0o666 mode rejection, and FileNotFoundError -> False
    unlink_target = tmp_path / "unlink_target.json"
    unlink_target.write_text("{}", encoding="utf-8")
    st = os.lstat(unlink_target)
    assert _safe_unlink(unlink_target, expected_dev_ino=(st.st_dev, st.st_ino + 99999)) is False
    assert unlink_target.exists()
    if os.name == "posix":
        unlink_target.chmod(0o666)
        assert _safe_unlink(unlink_target) is False
        assert unlink_target.exists()
        unlink_target.chmod(0o600)
    assert _safe_unlink(unlink_target, expected_dev_ino=(st.st_dev, st.st_ino)) is True
    assert _safe_unlink(unlink_target) is False

    # Parent bypass via pitchnet/instances/../instances when pitchnet is 0o777
    if os.name == "posix":
        monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
        pitchnet_dir = tmp_path / "pitchnet"
        pitchnet_dir.mkdir()
        inst_dir = pitchnet_dir / "instances"
        inst_dir.mkdir(0o700)
        _write_descriptor(
            inst_dir,
            "a.json",
            uuid="trav-1",
            pid=live_pid,
            port=56105,
            track_name="Vox",
        )
        pitchnet_dir.chmod(0o777)
        traversal_path = inst_dir / ".." / "instances"
        assert discover_instances(traversal_path, probe_port=False) == []
        pitchnet_dir.chmod(0o700)

    # Duplicate live non-stub UUIDs on different ports are preserved and raise InstanceAmbiguousError
    monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.probe_port_status", lambda port, timeout=0.15: "open"
    )
    dup_live_dir = tmp_path / "dup_live"
    dup_live_dir.mkdir(0o700)
    _write_descriptor(
        dup_live_dir,
        "a.json",
        uuid="coll-1111-0000-0000-000000000001",
        pid=live_pid,
        port=56201,
        track_name="Vox",
    )
    _write_descriptor(
        dup_live_dir,
        "b.json",
        uuid="coll-1111-0000-0000-000000000001",
        pid=live_pid,
        port=56202,
        track_name="Vox",
    )
    found_both = discover_instances(dup_live_dir)
    assert [i.port for i in found_both] == [56201, 56202]
    with pytest.raises(InstanceAmbiguousError):
        find_exact_uuid_instance("coll-1111-0000-0000-000000000001", dup_live_dir)
    with pytest.raises(InstanceAmbiguousError):
        resolve_instance("coll-1111-0000-0000-000000000001", dup_live_dir)


def test_audit4_parent_symlink_stub_probe_and_direct_helper_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressions for symlinked pitchnet parent, null/malformed has_project, legacy fallback, and direct ara_bound."""
    from pitchnet_reaper.discovery import _probe_candidate_activity

    live_pid = os.getpid()
    if os.name == "posix":
        monkeypatch.setattr("pitchnet_reaper.discovery.is_pid_alive", lambda pid: True)
        shared_dir = tmp_path / "shared_dir"
        shared_dir.mkdir(0o777)
        shared_instances = shared_dir / "instances"
        shared_instances.mkdir(0o700)
        _write_descriptor(
            shared_instances,
            "a.json",
            uuid="symp-1",
            pid=live_pid,
            port=56301,
            track_name="Vox",
        )
        sym_parent = tmp_path / "pitchnet"
        sym_parent.symlink_to(shared_dir)
        assert discover_instances(sym_parent / "instances", probe_port=False) == []

    def run_probe(state_payload: dict[str, object], notes_payload: list[dict[str, object]]) -> str:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/state":
                return httpx.Response(200, json=state_payload)
            return httpx.Response(200, json=notes_payload)

        real_client = httpx.Client

        def fake_client(*args: object, **kwargs: object) -> httpx.Client:
            kwargs["transport"] = httpx.MockTransport(handler)
            return real_client(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr("pitchnet_reaper.client.httpx.Client", fake_client)
        inst = InstanceDescriptor(
            uuid="audit4-probe",
            pid=live_pid,
            port=56302,
            track_name="Lead Vox",
            format="VST3",
            sample_rate=48000.0,
            path=tmp_path / "p.json",
            alive=True,
        )
        return _probe_candidate_activity(inst)

    non_empty_notes = [{"id": 1, "midi_note": 60}]
    assert (
        run_probe(
            {"role": "ara_playback_stub", "has_project": None, "note_count": 30},
            non_empty_notes,
        )
        == "unknown"
    )
    assert (
        run_probe(
            {
                "role": "primary",
                "ara_bound": True,
                "ara_roles": ["playback"],
                "has_editor": False,
                "has_project": "false",
                "note_count": 30,
            },
            non_empty_notes,
        )
        == "unknown"
    )
    assert (
        run_probe(
            {
                "role": "primary",
                "has_editor": False,
                "region_count": 0,
                "key": "C",
                "scale": "chromatic",
            },
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"role": "", "region_count": 0, "key": "C", "scale": "chromatic"},
            [],
        )
        == "unknown"
    )
    assert (
        run_probe(
            {"ara_roles": [], "region_count": 0, "key": "C", "scale": "chromatic"},
            [],
        )
        == "unknown"
    )
    assert is_playback_only_ara_stub("ara_playback_stub", "yes", (), False, False) is False


def test_audit5_windows_pid_check_and_vanishing_scandir_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressions for Windows is_pid_alive (no os.kill(0)) and vanishing entries in _iter_json_entry_names."""
    import ctypes
    from pitchnet_reaper.discovery import _iter_json_entry_names

    closed: list[int] = []
    last_err = {"val": 0}

    class FakeKernel32:
        def __init__(self, exit_code: int, handle: int = 42, err: int = 0) -> None:
            self._exit_code = exit_code
            self._handle = handle
            self._err = err

        def OpenProcess(self, access: int, inherit: int, pid: int) -> int:
            last_err["val"] = self._err
            return self._handle

        def GetExitCodeProcess(self, handle: int, out_ptr: object) -> int:
            last_err["val"] = self._err
            out_ptr._obj.value = self._exit_code  # type: ignore[attr-defined]
            return 1

        def CloseHandle(self, handle: int) -> int:
            closed.append(handle)
            return 1

    monkeypatch.setattr("pitchnet_reaper.discovery.os.name", "nt")
    monkeypatch.setattr(
        "pitchnet_reaper.discovery.os.kill",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("os.kill must not run on Windows")),
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: last_err["val"], raising=False)
    monkeypatch.setattr("pitchnet_reaper.discovery._get_win32_kernel32", lambda: FakeKernel32(259))
    assert is_pid_alive(1234) is True
    assert closed == [42]

    monkeypatch.setattr("pitchnet_reaper.discovery._get_win32_kernel32", lambda: FakeKernel32(0))
    assert is_pid_alive(1234) is False
    monkeypatch.setattr(
        "pitchnet_reaper.discovery._get_win32_kernel32",
        lambda: FakeKernel32(0, handle=0, err=5),  # ERROR_ACCESS_DENIED
    )
    assert is_pid_alive(1234) is True

    monkeypatch.undo()

    # Vanishing entry during os.scandir() is skipped cleanly instead of raising
    class FakeEntry:
        def __init__(self, name: str, vanish: bool) -> None:
            self.name = name
            self._vanish = vanish

        def is_symlink(self) -> bool:
            if self._vanish:
                raise FileNotFoundError(self.name)
            return False

        def is_file(self, *, follow_symlinks: bool = False) -> bool:
            return True

    class FakeScan:
        def __enter__(self) -> list[FakeEntry]:
            return [FakeEntry("gone.json", True), FakeEntry("keep.json", False)]

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("pitchnet_reaper.discovery.os.scandir", lambda target: FakeScan())
    assert _iter_json_entry_names(None, tmp_path) == ["keep.json"]
