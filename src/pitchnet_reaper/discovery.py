"""Discovery and lifecycle management for PitchNet HTTP instance descriptors."""

from __future__ import annotations

import errno
import json
import math
import os
import socket
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pitchnet_reaper.client import parse_finite_float, reject_non_finite_constant

if TYPE_CHECKING:
    from pitchnet_reaper.rpp import RppProject

DEFAULT_INSTANCES_DIR = Path("/tmp/pitchnet/instances")
ENV_IPC_DIR = "PITCHNET_IPC_DIR"
MAX_DESCRIPTOR_BYTES = 1_048_576
_MAX_INT32_PID = 0x7FFFFFFF


class DiscoveryError(Exception):
    """Base error for instance discovery and resolution."""


class InstanceNotFoundError(DiscoveryError):
    """Raised when no matching live PitchNet instance is found."""


class InstanceAmbiguousError(DiscoveryError):
    """Raised when an identifier matches multiple live PitchNet instances."""


@dataclass(frozen=True)
class InstanceDescriptor:
    """Validated PitchNet IPC instance descriptor."""

    uuid: str
    pid: int
    port: int
    track_name: str
    format: str
    sample_rate: float
    path: Path
    alive: bool
    role: str = "primary"
    ara_bound: bool = False
    ara_roles: tuple[str, ...] = ()
    has_editor: bool | None = None
    has_project: bool | None = None
    note_count: int | None = None
    ara_roles_valid: bool = True

    @property
    def is_ara_stub(self) -> bool:
        """Return True when this instance is an empty or unhydrated ARA playback stub."""
        return is_playback_only_ara_stub(
            self.role,
            self.ara_bound,
            self.ara_roles if self.ara_roles_valid else None,
            self.has_editor,
            self.has_project,
        )

    @property
    def base_url(self) -> str:
        """Return the localhost HTTP base URL for this plugin instance."""
        return f"http://127.0.0.1:{self.port}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize descriptor metadata to a JSON-compatible dictionary."""
        return {
            "uuid": self.uuid,
            "pid": self.pid,
            "port": self.port,
            "track_name": self.track_name,
            "format": self.format,
            "sample_rate": self.sample_rate,
            "base_url": self.base_url,
            "alive": self.alive,
            "path": str(self.path),
            "role": self.role,
            "ara_bound": self.ara_bound,
            "ara_roles": list(self.ara_roles),
            "has_editor": self.has_editor,
            "has_project": self.has_project,
            "note_count": self.note_count,
        }


def get_instances_dir(instances_dir: Path | str | None = None) -> Path:
    """Resolve the PitchNet instances directory from argument, env var, or default."""
    if instances_dir is not None:
        return Path(instances_dir)
    env_val = os.environ.get(ENV_IPC_DIR, "").strip()
    if env_val:
        return Path(env_val)
    return DEFAULT_INSTANCES_DIR


def is_pid_alive(pid: int) -> bool:
    """Check whether a process ID is alive using os.kill(pid, 0)."""
    if not _is_int(pid) or pid <= 0 or pid > _MAX_INT32_PID:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, OverflowError, ValueError):
        return False
    return True


def _safe_unlink(path: Path) -> bool:
    try:
        lst = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        return False
    if os.name == "posix" and lst.st_uid != os.geteuid():
        return False
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _is_safe_instances_dir(dir_path: Path) -> bool:
    try:
        lst = os.lstat(dir_path)
    except OSError:
        return False
    if not stat.S_ISDIR(lst.st_mode):
        return False
    if os.name == "posix":
        euid = os.geteuid()
        if lst.st_uid != euid or (lst.st_mode & 0o022) != 0:
            return False
        parent = dir_path.parent
        if parent.name == "pitchnet":
            try:
                p_lst = os.lstat(parent)
            except OSError:
                return False
            if (
                not stat.S_ISDIR(p_lst.st_mode)
                or p_lst.st_uid != euid
                or (p_lst.st_mode & 0o022) != 0
            ):
                return False
    return True


def probe_port_status(port: int, timeout: float = 0.15) -> str:
    """Probe localhost TCP port: returns 'open', 'refused', or 'transient'."""
    if not _is_int(port) or not (1 <= port <= 65535):
        return "refused"
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return "open"
    except ConnectionRefusedError:
        return "refused"
    except OSError as exc:
        if exc.errno == errno.ECONNREFUSED:
            return "refused"
        return "transient"


def is_port_reachable(port: int, timeout: float = 0.15) -> bool:
    """Check whether a localhost TCP port is accepting connections."""
    return probe_port_status(port, timeout=timeout) == "open"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _normalize_ara_roles(raw: Any, *, strict: bool = False) -> tuple[str, ...] | None:
    """Normalize an ARA roles sequence, returning None when malformed."""
    if not isinstance(raw, (list, tuple)):
        return None
    normalized: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            if strict:
                return None
            continue
        cleaned = item.strip()
        normalized.append(cleaned.lower() if strict else cleaned)
    return tuple(normalized)


def is_playback_only_ara_stub(
    role: Any,
    ara_bound: Any,
    ara_roles: Any,
    has_editor: Any,
    has_project: Any,
) -> bool:
    """Return True only for confirmed secondary or unhydrated ARA playback stubs."""
    if type(has_project) is bool and has_project is True:
        return False
    role_norm = role.strip().lower() if isinstance(role, str) else ""
    if role_norm == "ara_playback_stub":
        if has_project is not None and type(has_project) is not bool:
            return False
        if has_editor is True or (has_editor is not None and type(has_editor) is not bool):
            return False
        if ara_roles is None:
            return False
        roles_norm = _normalize_ara_roles(ara_roles, strict=True)
        if roles_norm is None:
            return False
        if roles_norm and any(r != "playback" for r in roles_norm):
            return False
        return True
    roles_norm = _normalize_ara_roles(ara_roles, strict=True)
    if roles_norm is None:
        return False
    return bool(
        type(ara_bound) is bool
        and ara_bound is True
        and roles_norm == ("playback",)
        and type(has_editor) is bool
        and has_editor is False
        and type(has_project) is bool
        and has_project is False
    )


def _load_descriptor_status(path: Path) -> tuple[InstanceDescriptor | None, str]:
    """Load and validate an instance descriptor file with status classification."""
    if path.is_symlink():
        return None, "skip"
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno in (getattr(errno, "ELOOP", -1), getattr(errno, "EISDIR", -1)):
            return None, "skip"
        return None, "io_error"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, "skip"
        if os.name == "posix" and (st.st_uid != os.geteuid() or (st.st_mode & 0o022) != 0):
            return None, "unowned"
        if st.st_size > MAX_DESCRIPTOR_BYTES:
            return None, "skip"
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            raw_bytes = handle.read(MAX_DESCRIPTOR_BYTES + 1)
    except OSError:
        return None, "io_error"
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

    if len(raw_bytes) > MAX_DESCRIPTOR_BYTES:
        return None, "skip"

    try:
        raw_text = raw_bytes.decode("utf-8")
        data = json.loads(
            raw_text,
            parse_float=parse_finite_float,
            parse_constant=reject_non_finite_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OverflowError, RecursionError):
        return None, "corrupt"

    if not isinstance(data, dict):
        return None, "corrupt"

    uuid = data.get("uuid")
    pid = data.get("pid")
    port = data.get("port")
    track_name = data.get("track_name")
    fmt = data.get("format")
    sample_rate = data.get("sample_rate")

    if not isinstance(uuid, str) or not uuid.strip():
        return None, "corrupt"
    if not _is_int(pid) or pid <= 0 or pid > _MAX_INT32_PID:
        return None, "corrupt"
    if not _is_int(port) or not (1 <= port <= 65535):
        return None, "corrupt"
    if not isinstance(track_name, str):
        return None, "corrupt"
    if not isinstance(fmt, str):
        return None, "corrupt"
    if not _is_number(sample_rate):
        return None, "corrupt"
    try:
        sample_rate_val = float(sample_rate)
    except (ValueError, OverflowError):
        return None, "corrupt"
    if not math.isfinite(sample_rate_val) or sample_rate_val <= 0:
        return None, "corrupt"

    raw_role = data.get("role")
    role = raw_role.strip() if isinstance(raw_role, str) and raw_role.strip() else "primary"

    raw_ara_bound = data.get("ara_bound")
    ara_bound = raw_ara_bound if isinstance(raw_ara_bound, bool) else False

    raw_ara_roles = data.get("ara_roles")
    if raw_ara_roles is None:
        ara_roles_valid = True
        ara_roles: tuple[str, ...] = ()
    else:
        strict_ara_roles = _normalize_ara_roles(raw_ara_roles, strict=True)
        ara_roles_valid = strict_ara_roles is not None
        ara_roles = _normalize_ara_roles(raw_ara_roles, strict=False) or ()

    raw_has_editor = data.get("has_editor")
    has_editor = raw_has_editor if type(raw_has_editor) is bool else None

    raw_has_project = data.get("has_project")
    has_project = raw_has_project if isinstance(raw_has_project, bool) else None

    raw_note_count = data.get("note_count")
    note_count = raw_note_count if _is_int(raw_note_count) and raw_note_count >= 0 else None

    return (
        InstanceDescriptor(
            uuid=uuid.strip(),
            pid=pid,
            port=port,
            track_name=track_name,
            format=fmt,
            sample_rate=sample_rate_val,
            path=path,
            alive=is_pid_alive(pid),
            role=role,
            ara_bound=ara_bound,
            ara_roles=ara_roles,
            has_editor=has_editor,
            has_project=has_project,
            note_count=note_count,
            ara_roles_valid=ara_roles_valid,
        ),
        "ok",
    )


def load_descriptor(path: Path) -> InstanceDescriptor | None:
    """Load and validate an instance descriptor JSON file, returning None if invalid."""
    desc, status = _load_descriptor_status(path)
    return desc if status == "ok" else None


def discover_instances(
    instances_dir: Path | str | None = None,
    *,
    include_stale: bool = False,
    prune_stale: bool = False,
    probe_port: bool = True,
    include_stubs: bool = False,
    pruned_out: list[Path] | None = None,
) -> list[InstanceDescriptor]:
    """Discover PitchNet instance descriptors, filtering or pruning dead/unreachable instances."""
    dir_path = get_instances_dir(instances_dir)
    if not _is_safe_instances_dir(dir_path):
        return []

    by_uuid: dict[str, InstanceDescriptor] = {}
    for json_path in sorted(dir_path.glob("*.json")):
        if json_path.is_symlink() or not json_path.is_file():
            continue
        desc, status = _load_descriptor_status(json_path)
        if status != "ok" or desc is None:
            if prune_stale and status == "corrupt" and _safe_unlink(json_path):
                if pruned_out is not None:
                    pruned_out.append(json_path)
            continue
        if not include_stubs and not prune_stale and desc.is_ara_stub:
            continue

        candidate: InstanceDescriptor | None = None
        if not desc.alive:
            if prune_stale:
                if _safe_unlink(json_path) and pruned_out is not None:
                    pruned_out.append(json_path)
            elif include_stale and (include_stubs or not desc.is_ara_stub):
                candidate = replace(desc, alive=False)
        elif probe_port and (port_status := probe_port_status(desc.port)) != "open":
            if prune_stale and port_status == "refused":
                if _safe_unlink(json_path) and pruned_out is not None:
                    pruned_out.append(json_path)
            elif include_stale and (include_stubs or not desc.is_ara_stub):
                candidate = replace(desc, alive=False)
        elif include_stubs or not desc.is_ara_stub:
            candidate = desc

        if candidate is None:
            continue

        uuid_key = candidate.uuid.lower()
        existing = by_uuid.get(uuid_key)
        candidate_rank = (candidate.alive, not candidate.is_ara_stub)
        if existing is None or candidate_rank > (existing.alive, not existing.is_ara_stub):
            by_uuid[uuid_key] = candidate

    results = list(by_uuid.values())
    results.sort(key=lambda item: (item.track_name.lower(), item.uuid))
    return results


def prune_stale_descriptors(
    instances_dir: Path | str | None = None,
    *,
    probe_port: bool = True,
) -> list[Path]:
    """Delete stale or corrupt instance descriptor files and return the removed paths."""
    dir_path = get_instances_dir(instances_dir)
    if not _is_safe_instances_dir(dir_path):
        return []

    removed: list[Path] = []
    for json_path in sorted(dir_path.glob("*.json")):
        if json_path.is_symlink() or not json_path.is_file():
            continue
        desc, status = _load_descriptor_status(json_path)
        if status != "ok" or desc is None:
            if status == "corrupt" and _safe_unlink(json_path):
                removed.append(json_path)
            continue
        if not desc.alive:
            if _safe_unlink(json_path):
                removed.append(json_path)
            continue
        # Only prune a live-PID descriptor when the port definitively refuses connections.
        if probe_port and probe_port_status(desc.port) == "refused":
            if _safe_unlink(json_path):
                removed.append(json_path)
    return removed


def _probe_candidate_activity(inst: InstanceDescriptor, timeout: float = 1.5) -> str:
    """Classify a live candidate as 'active', 'stub', or 'unknown' via HTTP /state and /notes."""
    from pitchnet_reaper.client import BridgeError, PitchNetClient

    try:
        with PitchNetClient(inst.base_url, timeout=timeout) as client:
            state = client.get_state()
            role = state.get("role")
            has_project = state.get("has_project")
            ara_bound = state.get("ara_bound")
            has_editor = state.get("has_editor")
            has_raw_roles = "ara_roles" in state and state.get("ara_roles") is not None
            strict_ara_roles = _normalize_ara_roles(state.get("ara_roles"), strict=True)

            if type(has_project) is bool and has_project is True:
                return "active"
            stub_roles = strict_ara_roles if has_raw_roles else ()
            if is_playback_only_ara_stub(
                role,
                ara_bound,
                stub_roles,
                has_editor,
                has_project,
            ):
                return "stub"
            if type(has_project) is bool and has_project is False:
                return "unknown"

            # Legacy path (servers omitting has_project or using non-bool values)
            note_count = state.get("note_count")
            if _is_int(note_count) and note_count > 0:
                return "active"

            notes = client.get_notes()
            if len(notes) > 0:
                return "active"

            if ara_bound is False:
                return "unknown"
            if "ara_bound" in state and type(ara_bound) is not bool:
                return "unknown"
            if "ara_roles" in state and strict_ara_roles is None:
                return "unknown"
            if "role" in state and (
                not isinstance(role, str)
                or role.strip().lower() not in ("", "primary", "ara_playback_stub")
            ):
                return "unknown"
            if has_editor is True or ("has_editor" in state and type(has_editor) is not bool):
                return "unknown"
            if strict_ara_roles is not None and any(r != "playback" for r in strict_ara_roles):
                return "unknown"
            if ara_bound is True:
                if (
                    strict_ara_roles == ("playback",)
                    and type(has_editor) is bool
                    and has_editor is False
                ):
                    return "stub"
                return "unknown"

            region_count = state.get("region_count")
            if (
                _is_int(region_count)
                and region_count == 0
                and state.get("key") == "C"
                and state.get("scale") == "chromatic"
            ):
                return "stub"
            return "unknown"
    except (BridgeError, ValueError, TypeError):
        return "unknown"


def find_exact_uuid_instance(
    identifier: str,
    instances_dir: Path | str | None = None,
    *,
    probe_port: bool = True,
) -> InstanceDescriptor | None:
    """Locate a single live instance by exact full UUID without probing unrelated stubs."""
    needle_lower = identifier.strip().lower()
    if not needle_lower:
        return None
    dir_path = get_instances_dir(instances_dir)
    if not _is_safe_instances_dir(dir_path):
        return None
    stub_match: InstanceDescriptor | None = None
    for json_path in sorted(dir_path.glob("*.json")):
        if json_path.is_symlink() or not json_path.is_file():
            continue
        desc = load_descriptor(json_path)
        if desc is None or not desc.alive:
            continue
        if desc.uuid.lower() != needle_lower:
            continue
        if probe_port and probe_port_status(desc.port) != "open":
            continue
        if not desc.is_ara_stub:
            return desc
        if stub_match is None:
            stub_match = desc
    return stub_match


def resolve_instance(
    identifier: str,
    instances_dir: Path | str | None = None,
    *,
    instances: list[InstanceDescriptor] | None = None,
    probe_port: bool = True,
    probe_state: bool = True,
    include_stubs: bool = False,
) -> InstanceDescriptor:
    """Resolve a live PitchNet instance by track name (case-insensitive) or UUID prefix."""
    needle = identifier.strip()
    if not needle:
        raise InstanceNotFoundError("Instance identifier cannot be empty")

    raw_candidates = (
        [inst for inst in instances if inst.alive]
        if instances is not None
        else discover_instances(
            instances_dir,
            probe_port=probe_port,
            include_stubs=include_stubs,
        )
    )
    by_uuid: dict[str, InstanceDescriptor] = {}
    for inst in raw_candidates:
        key = inst.uuid.lower()
        existing = by_uuid.get(key)
        rank = (inst.alive, not inst.is_ara_stub)
        if existing is None or rank > (existing.alive, not existing.is_ara_stub):
            by_uuid[key] = inst
    candidates = list(by_uuid.values())
    needle_lower = needle.lower()

    if not candidates:
        if instances is None and not include_stubs:
            exact = find_exact_uuid_instance(
                needle,
                instances_dir,
                probe_port=probe_port,
            )
            if exact is not None:
                return exact
        raise InstanceNotFoundError(
            f"No live PitchNet instances found (looking for {identifier!r})"
        )

    # 1. Exact UUID match (always resolves even if the instance is an ARA stub)
    for inst in candidates:
        if inst.uuid.lower() == needle_lower:
            return inst

    eligible = (
        candidates
        if include_stubs
        else [inst for inst in candidates if not inst.is_ara_stub]
    )

    # 2. Case-insensitive track name match
    track_matches = [
        inst for inst in eligible if inst.track_name.strip().lower() == needle_lower
    ]
    if len(track_matches) == 1:
        return track_matches[0]
    if len(track_matches) > 1:
        non_stubs = [inst for inst in track_matches if not inst.is_ara_stub]
        if len(non_stubs) == 1:
            return non_stubs[0]
        pool = non_stubs if non_stubs else track_matches

        # Legacy or pre-tagged REAPER ARA2 duplicate stubs share the host DAW PID.
        if probe_state and non_stubs and len({inst.pid for inst in pool}) == 1:
            active: list[InstanceDescriptor] = []
            stubs: list[InstanceDescriptor] = []
            for inst in pool:
                classification = _probe_candidate_activity(inst)
                if classification == "active":
                    active.append(inst)
                    if len(active) > 1:
                        break
                elif classification == "stub":
                    stubs.append(inst)
                else:
                    break
            if len(active) == 1 and len(stubs) == len(pool) - 1:
                return active[0]

        uuids = ", ".join(inst.uuid[:8] for inst in pool)
        raise InstanceAmbiguousError(
            f"Multiple live instances match track {identifier!r}: {uuids}"
        )

    # 3. UUID prefix match
    prefix_matches = [
        inst for inst in eligible if inst.uuid.lower().startswith(needle_lower)
    ]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    if len(prefix_matches) > 1:
        uuids = ", ".join(inst.uuid[:8] for inst in prefix_matches)
        raise InstanceAmbiguousError(
            f"UUID prefix {identifier!r} matches multiple instances: {uuids}"
        )

    if instances is None and not include_stubs:
        exact = find_exact_uuid_instance(
            needle,
            instances_dir,
            probe_port=probe_port,
        )
        if exact is not None:
            return exact

    raise InstanceNotFoundError(f"No live PitchNet instance found matching {identifier!r}")


def match_instances_to_rpp(
    instances: list[InstanceDescriptor],
    project: RppProject | None,
) -> list[dict[str, Any]]:
    """Pair discovered PitchNet instances with REAPER project tracks by name."""
    matched: list[dict[str, Any]] = []
    for inst in instances:
        entry = inst.to_dict()
        rpp_track = project.find_track(inst.track_name) if project is not None else None
        entry["rpp_track_index"] = rpp_track.index if rpp_track is not None else None
        entry["rpp_track_name"] = rpp_track.name if rpp_track is not None else None
        matched.append(entry)
    return matched
