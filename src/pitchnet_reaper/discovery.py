"""Discovery and lifecycle management for PitchNet HTTP instance descriptors."""

from __future__ import annotations

import errno
import json
import math
import os
import socket
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pitchnet_reaper.rpp import RppProject

DEFAULT_INSTANCES_DIR = Path("/tmp/pitchnet/instances")
ENV_IPC_DIR = "PITCHNET_IPC_DIR"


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
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _safe_unlink(path: Path) -> bool:
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError:
        return False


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


def load_descriptor(path: Path) -> InstanceDescriptor | None:
    """Load and validate an instance descriptor JSON file, returning None if invalid."""
    try:
        if path.is_symlink() or not path.is_file():
            return None
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict):
        return None

    uuid = data.get("uuid")
    pid = data.get("pid")
    port = data.get("port")
    track_name = data.get("track_name")
    fmt = data.get("format")
    sample_rate = data.get("sample_rate")

    if not isinstance(uuid, str) or not uuid.strip():
        return None
    if not _is_int(pid) or pid <= 0:
        return None
    if not _is_int(port) or not (1 <= port <= 65535):
        return None
    if not isinstance(track_name, str):
        return None
    if not isinstance(fmt, str):
        return None
    if not _is_number(sample_rate) or not math.isfinite(float(sample_rate)) or float(sample_rate) <= 0:
        return None

    return InstanceDescriptor(
        uuid=uuid.strip(),
        pid=pid,
        port=port,
        track_name=track_name,
        format=fmt,
        sample_rate=float(sample_rate),
        path=path,
        alive=is_pid_alive(pid),
    )


def discover_instances(
    instances_dir: Path | str | None = None,
    *,
    include_stale: bool = False,
    prune_stale: bool = False,
    probe_port: bool = True,
) -> list[InstanceDescriptor]:
    """Discover PitchNet instance descriptors, filtering or pruning dead/unreachable instances."""
    dir_path = get_instances_dir(instances_dir)
    if not dir_path.is_dir():
        return []

    results: list[InstanceDescriptor] = []
    for json_path in sorted(dir_path.glob("*.json")):
        if json_path.is_symlink() or not json_path.is_file():
            continue
        desc = load_descriptor(json_path)
        if desc is None:
            if prune_stale:
                _safe_unlink(json_path)
            continue

        if not desc.alive:
            if prune_stale:
                _safe_unlink(json_path)
            elif include_stale:
                results.append(replace(desc, alive=False))
            continue

        if probe_port:
            port_status = probe_port_status(desc.port)
            if port_status != "open":
                if prune_stale and port_status == "refused":
                    _safe_unlink(json_path)
                elif include_stale:
                    results.append(replace(desc, alive=False))
                continue

        results.append(desc)

    results.sort(key=lambda item: (item.track_name.lower(), item.uuid))
    return results


def prune_stale_descriptors(
    instances_dir: Path | str | None = None,
    *,
    probe_port: bool = True,
) -> list[Path]:
    """Delete stale or corrupt instance descriptor files and return the removed paths."""
    dir_path = get_instances_dir(instances_dir)
    if not dir_path.is_dir():
        return []

    removed: list[Path] = []
    for json_path in sorted(dir_path.glob("*.json")):
        if json_path.is_symlink() or not json_path.is_file():
            continue
        desc = load_descriptor(json_path)
        if desc is None:
            if _safe_unlink(json_path):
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


def resolve_instance(
    identifier: str,
    instances_dir: Path | str | None = None,
    *,
    instances: list[InstanceDescriptor] | None = None,
    probe_port: bool = True,
) -> InstanceDescriptor:
    """Resolve a live PitchNet instance by track name (case-insensitive) or UUID prefix."""
    needle = identifier.strip()
    if not needle:
        raise InstanceNotFoundError("Instance identifier cannot be empty")

    candidates = (
        [inst for inst in instances if inst.alive]
        if instances is not None
        else discover_instances(instances_dir, probe_port=probe_port)
    )
    if not candidates:
        raise InstanceNotFoundError(f"No live PitchNet instances found (looking for {identifier!r})")

    needle_lower = needle.lower()

    # 1. Exact UUID match
    for inst in candidates:
        if inst.uuid.lower() == needle_lower:
            return inst

    # 2. Case-insensitive track name match
    track_matches = [inst for inst in candidates if inst.track_name.strip().lower() == needle_lower]
    if len(track_matches) == 1:
        return track_matches[0]
    if len(track_matches) > 1:
        uuids = ", ".join(inst.uuid[:8] for inst in track_matches)
        raise InstanceAmbiguousError(
            f"Multiple live instances match track {identifier!r}: {uuids}"
        )

    # 3. UUID prefix match
    prefix_matches = [inst for inst in candidates if inst.uuid.lower().startswith(needle_lower)]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    if len(prefix_matches) > 1:
        uuids = ", ".join(inst.uuid[:8] for inst in prefix_matches)
        raise InstanceAmbiguousError(
            f"UUID prefix {identifier!r} matches multiple instances: {uuids}"
        )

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
