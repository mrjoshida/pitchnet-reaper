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
    role_valid: bool = True
    ara_bound_valid: bool = True
    has_editor_valid: bool = True
    has_project_valid: bool = True
    ara_bound_present: bool = False

    @property
    def is_ara_stub(self) -> bool:
        """Return True when this instance is an empty or unhydrated ARA playback stub."""
        return is_playback_only_ara_stub(
            self.role,
            self.ara_bound if (self.ara_bound_present or self.ara_bound) else None,
            self.ara_roles if self.ara_roles_valid else None,
            self.has_editor,
            self.has_project,
            role_valid=self.role_valid,
            ara_bound_valid=self.ara_bound_valid,
            has_editor_valid=self.has_editor_valid,
            has_project_valid=self.has_project_valid,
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


_WIN32_KERNEL32: Any = None


def _get_win32_kernel32() -> Any:
    """Return a cached WinDLL('kernel32', use_last_error=True) handle with 64-bit-safe signatures."""
    global _WIN32_KERNEL32
    if _WIN32_KERNEL32 is None:
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        k32.GetExitCodeProcess.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        _WIN32_KERNEL32 = k32
    return _WIN32_KERNEL32


def is_pid_alive(pid: int) -> bool:
    """Check whether a process ID is alive without sending signals on Windows."""
    if not _is_int(pid) or pid <= 0 or pid > _MAX_INT32_PID:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        kernel32 = _get_win32_kernel32()
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
        if not handle:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_uint32(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return ctypes.get_last_error() == ERROR_ACCESS_DENIED
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, OverflowError, ValueError):
        return False
    return True


def _supports_dir_fd() -> bool:
    return (
        os.name == "posix"
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
        and os.open in os.supports_dir_fd
        and os.lstat in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
    )


def _safe_unlink(
    path: Path | str,
    *,
    dir_fd: int | None = None,
    expected_dev_ino: tuple[int, int] | None = None,
) -> bool:
    try:
        lst = os.lstat(path, dir_fd=dir_fd) if dir_fd is not None else os.lstat(path)
    except (FileNotFoundError, OSError):
        return False
    if not stat.S_ISREG(lst.st_mode):
        return False
    if os.name == "posix" and (lst.st_uid != os.geteuid() or (lst.st_mode & 0o022) != 0):
        return False
    if expected_dev_ino is not None and (lst.st_dev, lst.st_ino) != expected_dev_ino:
        return False
    try:
        if dir_fd is not None:
            os.unlink(path, dir_fd=dir_fd)
        else:
            os.unlink(path)
        return True
    except (FileNotFoundError, OSError):
        return False


def _open_safe_instances_dir_fd(dir_path: Path) -> int | None:
    """Open instances directory with O_DIRECTORY|O_NOFOLLOW and verify POSIX ownership/mode."""
    if not _supports_dir_fd():
        return None
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        dir_fd = os.open(dir_path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(dir_fd)
        if not stat.S_ISDIR(st.st_mode):
            os.close(dir_fd)
            return None
        if os.name == "posix":
            euid = os.geteuid()
            if st.st_uid != euid or (st.st_mode & 0o022) != 0:
                os.close(dir_fd)
                return None
            parent_fd = os.open("..", os.O_RDONLY | getattr(os, "O_DIRECTORY", 0), dir_fd=dir_fd)
            try:
                p_st = os.fstat(parent_fd)
            finally:
                os.close(parent_fd)
            resolved_parent = Path(os.path.realpath(dir_path)).parent
            abs_parent = Path(os.path.abspath(dir_path)).parent
            if resolved_parent.name == "pitchnet" or abs_parent.name == "pitchnet":
                if p_st.st_uid != euid or (p_st.st_mode & 0o022) != 0:
                    os.close(dir_fd)
                    return None
                parents_to_check = [resolved_parent]
                if abs_parent != resolved_parent and abs_parent.name == "pitchnet":
                    parents_to_check.append(abs_parent)
                for p_path in parents_to_check:
                    p_lst = os.lstat(p_path)
                    if (
                        stat.S_ISLNK(p_lst.st_mode)
                        or not stat.S_ISDIR(p_lst.st_mode)
                        or p_lst.st_uid != euid
                        or (p_lst.st_mode & 0o022) != 0
                        or (p_st.st_dev, p_st.st_ino) != (p_lst.st_dev, p_lst.st_ino)
                    ):
                        os.close(dir_fd)
                        return None
    except OSError:
        os.close(dir_fd)
        return None
    return dir_fd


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
    *,
    role_valid: bool = True,
    ara_bound_valid: bool = True,
    has_editor_valid: bool = True,
    has_project_valid: bool = True,
) -> bool:
    """Return True only for confirmed secondary or unhydrated ARA playback stubs."""
    if not (role_valid and ara_bound_valid and has_editor_valid and has_project_valid):
        return False
    if type(has_project) is bool and has_project is True:
        return False
    if has_project is not None and type(has_project) is not bool:
        return False
    if not isinstance(role, str):
        return False
    role_norm = role.strip().lower()
    if role_norm not in ("", "primary", "ara_playback_stub"):
        return False
    if ara_roles is None:
        return False
    roles_norm = _normalize_ara_roles(ara_roles, strict=True)
    if roles_norm is None:
        return False
    if ara_bound is not None and type(ara_bound) is not bool:
        return False
    if ara_bound is False and len(roles_norm) > 0:
        return False
    if role_norm == "ara_playback_stub":
        if ara_bound is False:
            return False
        if has_editor is True or (has_editor is not None and type(has_editor) is not bool):
            return False
        if len(roles_norm) > 0 and set(roles_norm) != {"playback"}:
            return False
        return True
    return bool(
        type(ara_bound) is bool
        and ara_bound is True
        and set(roles_norm) == {"playback"}
        and type(has_editor) is bool
        and has_editor is False
        and type(has_project) is bool
        and has_project is False
    )


def _load_descriptor_status(
    path: Path | str,
    *,
    dir_fd: int | None = None,
    full_path: Path | None = None,
) -> tuple[InstanceDescriptor | None, str, tuple[int, int] | None]:
    """Load and validate an instance descriptor file with status and (dev, ino)."""
    descriptor_path = full_path if full_path is not None else Path(path)
    if dir_fd is None and descriptor_path.is_symlink():
        return None, "skip", None
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags, dir_fd=dir_fd) if dir_fd is not None else os.open(path, flags)
    except OSError as exc:
        if exc.errno in (getattr(errno, "ELOOP", -1), getattr(errno, "EISDIR", -1)):
            return None, "skip", None
        return None, "io_error", None
    dev_ino: tuple[int, int] | None = None
    try:
        st = os.fstat(fd)
        dev_ino = (st.st_dev, st.st_ino)
        if not stat.S_ISREG(st.st_mode):
            return None, "skip", dev_ino
        if os.name == "posix" and (st.st_uid != os.geteuid() or (st.st_mode & 0o022) != 0):
            return None, "unowned", dev_ino
        if st.st_size > MAX_DESCRIPTOR_BYTES:
            return None, "skip", dev_ino
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            raw_bytes = handle.read(MAX_DESCRIPTOR_BYTES + 1)
    except OSError:
        return None, "io_error", dev_ino
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

    if len(raw_bytes) > MAX_DESCRIPTOR_BYTES:
        return None, "skip", dev_ino

    try:
        raw_text = raw_bytes.decode("utf-8")
        data = json.loads(
            raw_text,
            parse_float=parse_finite_float,
            parse_constant=reject_non_finite_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OverflowError, RecursionError):
        return None, "corrupt", dev_ino

    if not isinstance(data, dict):
        return None, "corrupt", dev_ino

    uuid = data.get("uuid")
    pid = data.get("pid")
    port = data.get("port")
    track_name = data.get("track_name")
    fmt = data.get("format")
    sample_rate = data.get("sample_rate")

    if not isinstance(uuid, str) or not uuid.strip():
        return None, "corrupt", dev_ino
    if not _is_int(pid) or pid <= 0 or pid > _MAX_INT32_PID:
        return None, "corrupt", dev_ino
    if not _is_int(port) or not (1 <= port <= 65535):
        return None, "corrupt", dev_ino
    if not isinstance(track_name, str):
        return None, "corrupt", dev_ino
    if not isinstance(fmt, str):
        return None, "corrupt", dev_ino
    if not _is_number(sample_rate):
        return None, "corrupt", dev_ino
    try:
        sample_rate_val = float(sample_rate)
    except (ValueError, OverflowError):
        return None, "corrupt", dev_ino
    if not math.isfinite(sample_rate_val) or sample_rate_val <= 0:
        return None, "corrupt", dev_ino

    if "role" not in data:
        role_valid = True
        role = "primary"
    else:
        raw_role = data["role"]
        if isinstance(raw_role, str) and raw_role.strip().lower() in (
            "",
            "primary",
            "ara_playback_stub",
        ):
            role_valid = True
            role = raw_role.strip() if raw_role.strip() else "primary"
        else:
            role_valid = False
            role = "primary"

    if "ara_bound" not in data:
        ara_bound_present = False
        ara_bound_valid = True
        ara_bound = False
    else:
        ara_bound_present = True
        raw_ara_bound = data["ara_bound"]
        if type(raw_ara_bound) is bool:
            ara_bound_valid = True
            ara_bound = raw_ara_bound
        else:
            ara_bound_valid = False
            ara_bound = False

    if "ara_roles" not in data:
        ara_roles_valid = True
        ara_roles: tuple[str, ...] = ()
    else:
        raw_ara_roles = data["ara_roles"]
        strict_ara_roles = _normalize_ara_roles(raw_ara_roles, strict=True)
        ara_roles_valid = strict_ara_roles is not None
        ara_roles = _normalize_ara_roles(raw_ara_roles, strict=False) or ()

    if "has_editor" not in data:
        has_editor_valid = True
        has_editor = None
    else:
        raw_has_editor = data["has_editor"]
        if type(raw_has_editor) is bool:
            has_editor_valid = True
            has_editor = raw_has_editor
        else:
            has_editor_valid = False
            has_editor = None

    if "has_project" not in data:
        has_project_valid = True
        has_project = None
    else:
        raw_has_project = data["has_project"]
        if type(raw_has_project) is bool:
            has_project_valid = True
            has_project = raw_has_project
        else:
            has_project_valid = False
            has_project = None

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
            path=descriptor_path,
            alive=is_pid_alive(pid),
            role=role,
            ara_bound=ara_bound,
            ara_roles=ara_roles,
            has_editor=has_editor,
            has_project=has_project,
            note_count=note_count,
            ara_roles_valid=ara_roles_valid,
            role_valid=role_valid,
            ara_bound_valid=ara_bound_valid,
            has_editor_valid=has_editor_valid,
            has_project_valid=has_project_valid,
            ara_bound_present=ara_bound_present,
        ),
        "ok",
        dev_ino,
    )


def load_descriptor(path: Path) -> InstanceDescriptor | None:
    """Load and validate an instance descriptor JSON file, returning None if invalid."""
    desc, status, _ = _load_descriptor_status(path)
    return desc if status == "ok" else None


def _deduplicate_by_uuid(entries: list[InstanceDescriptor]) -> list[InstanceDescriptor]:
    """Deduplicate descriptors by UUID, preserving distinct live (pid, port) collisions."""
    grouped: dict[str, list[InstanceDescriptor]] = {}
    for inst in entries:
        grouped.setdefault(inst.uuid.lower(), []).append(inst)

    deduped: list[InstanceDescriptor] = []
    for group in grouped.values():
        best_rank = max((inst.alive, not inst.is_ara_stub) for inst in group)
        winners = [inst for inst in group if (inst.alive, not inst.is_ara_stub) == best_rank]
        seen_endpoints: set[tuple[int, int]] = set()
        for inst in winners:
            if not inst.alive and seen_endpoints:
                continue
            endpoint = (inst.pid, inst.port)
            if endpoint not in seen_endpoints:
                seen_endpoints.add(endpoint)
                deduped.append(inst)
    return deduped


def _iter_json_entry_names(dir_fd: int | None, dir_path: Path) -> list[str]:
    target: int | Path = dir_fd if dir_fd is not None else dir_path
    names: list[str] = []
    with os.scandir(target) as entries:
        for entry in entries:
            if not entry.name.endswith(".json"):
                continue
            try:
                if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    continue
            except OSError:
                continue
            names.append(entry.name)
    return sorted(names)


def _open_scan_context(dir_path: Path) -> tuple[bool, int | None]:
    """Return (ok, dir_fd). On POSIX, fail closed if safe dir_fd open fails."""
    if os.name == "posix":
        if not _supports_dir_fd():
            return (False, None)
        dir_fd = _open_safe_instances_dir_fd(dir_path)
        return (dir_fd is not None, dir_fd)
    if not dir_path.is_dir() or dir_path.is_symlink():
        return (False, None)
    return (True, None)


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
    ok, dir_fd = _open_scan_context(dir_path)
    if not ok:
        return []

    collected: list[InstanceDescriptor] = []
    try:
        for name in _iter_json_entry_names(dir_fd, dir_path):
            json_path = dir_path / name
            open_target: Path | str = name if dir_fd is not None else json_path
            desc, status, dev_ino = _load_descriptor_status(
                open_target, dir_fd=dir_fd, full_path=json_path
            )
            if status != "ok" or desc is None:
                if (
                    prune_stale
                    and status == "corrupt"
                    and _safe_unlink(open_target, dir_fd=dir_fd, expected_dev_ino=dev_ino)
                ):
                    if pruned_out is not None:
                        pruned_out.append(json_path)
                continue
            if not include_stubs and not prune_stale and desc.is_ara_stub:
                continue

            if not desc.alive:
                if prune_stale:
                    if (
                        _safe_unlink(open_target, dir_fd=dir_fd, expected_dev_ino=dev_ino)
                        and pruned_out is not None
                    ):
                        pruned_out.append(json_path)
                elif include_stale and (include_stubs or not desc.is_ara_stub):
                    collected.append(replace(desc, alive=False))
                continue

            if probe_port:
                port_status = probe_port_status(desc.port)
                if port_status != "open":
                    if prune_stale and port_status == "refused":
                        if (
                            _safe_unlink(open_target, dir_fd=dir_fd, expected_dev_ino=dev_ino)
                            and pruned_out is not None
                        ):
                            pruned_out.append(json_path)
                    elif include_stale and (include_stubs or not desc.is_ara_stub):
                        collected.append(replace(desc, alive=False))
                    continue

            if include_stubs or not desc.is_ara_stub:
                collected.append(desc)
    finally:
        if dir_fd is not None:
            os.close(dir_fd)

    results = _deduplicate_by_uuid(collected)
    results.sort(key=lambda item: (item.track_name.lower(), item.uuid, item.port))
    return results


def prune_stale_descriptors(
    instances_dir: Path | str | None = None,
    *,
    probe_port: bool = True,
) -> list[Path]:
    """Delete stale or corrupt instance descriptor files and return the removed paths."""
    dir_path = get_instances_dir(instances_dir)
    ok, dir_fd = _open_scan_context(dir_path)
    if not ok:
        return []

    removed: list[Path] = []
    try:
        for name in _iter_json_entry_names(dir_fd, dir_path):
            json_path = dir_path / name
            open_target: Path | str = name if dir_fd is not None else json_path
            desc, status, dev_ino = _load_descriptor_status(
                open_target, dir_fd=dir_fd, full_path=json_path
            )
            if status != "ok" or desc is None:
                if status == "corrupt" and _safe_unlink(
                    open_target, dir_fd=dir_fd, expected_dev_ino=dev_ino
                ):
                    removed.append(json_path)
                continue
            if not desc.alive:
                if _safe_unlink(open_target, dir_fd=dir_fd, expected_dev_ino=dev_ino):
                    removed.append(json_path)
                continue
            # Only prune a live-PID descriptor when the port definitively refuses connections.
            if probe_port and probe_port_status(desc.port) == "refused":
                if _safe_unlink(open_target, dir_fd=dir_fd, expected_dev_ino=dev_ino):
                    removed.append(json_path)
    finally:
        if dir_fd is not None:
            os.close(dir_fd)
    return removed


def _probe_candidate_activity(inst: InstanceDescriptor, timeout: float = 1.5) -> str:
    """Classify a live candidate as 'active', 'stub', or 'unknown' via HTTP /state and /notes."""
    from pitchnet_reaper.client import BridgeError, PitchNetClient

    try:
        with PitchNetClient(inst.base_url, timeout=timeout) as client:
            state = client.get_state()

            has_role_key = "role" in state
            role = state.get("role")
            role_valid = not has_role_key or (
                isinstance(role, str)
                and role.strip().lower() in ("", "primary", "ara_playback_stub")
            )
            role_for_check = role if (has_role_key and isinstance(role, str)) else "primary"

            has_project_key = "has_project" in state
            has_project = state.get("has_project")
            has_project_valid = not has_project_key or type(has_project) is bool

            has_editor_key = "has_editor" in state
            has_editor = state.get("has_editor")
            has_editor_valid = not has_editor_key or type(has_editor) is bool

            has_ara_bound_key = "ara_bound" in state
            ara_bound = state.get("ara_bound")
            ara_bound_valid = not has_ara_bound_key or type(ara_bound) is bool

            has_ara_roles_key = "ara_roles" in state
            strict_ara_roles = _normalize_ara_roles(state.get("ara_roles"), strict=True)
            ara_roles_valid = not has_ara_roles_key or strict_ara_roles is not None

            has_note_count_key = "note_count" in state
            note_count = state.get("note_count")
            note_count_valid = not has_note_count_key or (
                _is_int(note_count) and note_count >= 0
            )

            if type(has_project) is bool and has_project is True:
                return "active"
            if is_playback_only_ara_stub(
                role_for_check,
                ara_bound if has_ara_bound_key else None,
                strict_ara_roles if has_ara_roles_key else (),
                has_editor if has_editor_key else None,
                has_project if has_project_key else None,
                role_valid=role_valid,
                ara_bound_valid=ara_bound_valid,
                has_editor_valid=has_editor_valid,
                has_project_valid=has_project_valid and ara_roles_valid,
            ):
                return "stub"
            if has_project_key:
                return "unknown"
            if role_valid and role_for_check.strip().lower() == "ara_playback_stub":
                return "unknown"
            if not (
                has_editor_valid
                and ara_bound_valid
                and ara_roles_valid
                and role_valid
                and note_count_valid
            ):
                return "unknown"

            # Legacy path (servers omitting has_project)
            if _is_int(note_count) and note_count > 0:
                return "active"

            notes = client.get_notes()
            if len(notes) > 0:
                return "active"

            if not (
                has_project_valid
                and has_editor_valid
                and ara_bound_valid
                and ara_roles_valid
                and role_valid
                and note_count_valid
            ):
                return "unknown"

            if ara_bound is False:
                return "unknown"
            if has_editor is True:
                return "unknown"
            if strict_ara_roles is not None and any(r != "playback" for r in strict_ara_roles):
                return "unknown"
            if ara_bound is True:
                if (
                    strict_ara_roles is not None
                    and set(strict_ara_roles) == {"playback"}
                    and has_editor is False
                ):
                    return "stub"
                return "unknown"

            if (
                has_role_key
                and isinstance(role, str)
                and role.strip().lower() == "primary"
            ):
                return "unknown"
            if (
                has_role_key
                and isinstance(role, str)
                and role.strip() == ""
                and ara_bound is not True
            ):
                return "unknown"
            if (
                has_ara_roles_key
                and strict_ara_roles is not None
                and len(strict_ara_roles) == 0
            ):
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
    ok, dir_fd = _open_scan_context(dir_path)
    if not ok:
        return None

    matches: list[InstanceDescriptor] = []
    try:
        for name in _iter_json_entry_names(dir_fd, dir_path):
            json_path = dir_path / name
            open_target: Path | str = name if dir_fd is not None else json_path
            desc, status, _ = _load_descriptor_status(
                open_target, dir_fd=dir_fd, full_path=json_path
            )
            if status != "ok" or desc is None or not desc.alive:
                continue
            if desc.uuid.lower() != needle_lower:
                continue
            if probe_port and probe_port_status(desc.port) != "open":
                continue
            matches.append(desc)
    finally:
        if dir_fd is not None:
            os.close(dir_fd)

    deduped = _deduplicate_by_uuid(matches)
    if not deduped:
        return None
    if len(deduped) > 1:
        uuids = ", ".join(f"{inst.uuid[:8]}@{inst.port}" for inst in deduped)
        raise InstanceAmbiguousError(
            f"Exact UUID {identifier!r} matches multiple live instances: {uuids}"
        )
    return deduped[0]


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
    needle_lower = needle.lower()

    if instances is None and not include_stubs and len(needle) >= 32 and "-" in needle:
        exact = find_exact_uuid_instance(
            needle,
            instances_dir,
            probe_port=probe_port,
        )
        if exact is not None:
            return exact

    raw_candidates = (
        [inst for inst in instances if inst.alive]
        if instances is not None
        else discover_instances(
            instances_dir,
            probe_port=probe_port,
            include_stubs=include_stubs,
        )
    )
    candidates = _deduplicate_by_uuid(raw_candidates)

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
    exact_matches = [inst for inst in candidates if inst.uuid.lower() == needle_lower]
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        uuids = ", ".join(f"{inst.uuid[:8]}@{inst.port}" for inst in exact_matches)
        raise InstanceAmbiguousError(
            f"Exact UUID {identifier!r} matches multiple live instances: {uuids}"
        )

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
