"""Command-line interface for pitchnet-reaper."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import click

from pitchnet_reaper.client import BridgeApiError, BridgeError, PitchNetClient
from pitchnet_reaper.discovery import (
    DiscoveryError,
    InstanceDescriptor,
    InstanceNotFoundError,
    discover_instances,
    find_exact_uuid_instance,
    match_instances_to_rpp,
    resolve_instance,
)
from pitchnet_reaper.rpp import (
    ChordGuide,
    MidiNote,
    RppParseError,
    RppProject,
    load_chords_json,
    parse_rpp,
)
from pitchnet_reaper.theory import (
    Chord,
    compute_harmony_shift,
    midi_to_note_name,
    parse_interval,
    parse_scale,
    parse_scale_from_state,
)


def _fail(ctx: click.Context, exc: Exception, as_json: bool) -> None:
    if as_json:
        click.echo(json.dumps({"ok": False, "error": str(exc)}, allow_nan=False), err=True)
    else:
        click.echo(f"Error: {exc}", err=True)
    ctx.exit(1)


def _echo_json(ctx: click.Context, payload: dict[str, Any]) -> None:
    try:
        rendered = json.dumps(payload, indent=2, allow_nan=False)
    except (ValueError, OverflowError, RecursionError) as exc:
        _fail(ctx, exc, True)
        return
    click.echo(rendered)


def _require_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer for {field}, got {type(value).__name__}")
    return value


def _require_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected number for {field}, got {type(value).__name__}")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValueError(f"Numeric overflow for {field}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite number for {field}")
    return val


def _optional_str(value: Any, field: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"Expected string or null for {field}, got {type(value).__name__}")
    return value


def _is_breath_flag(note: dict[str, Any]) -> bool:
    if "is_breath_or_sibilant" not in note or note["is_breath_or_sibilant"] is None:
        return False
    val = note["is_breath_or_sibilant"]
    if type(val) is not bool:
        raise ValueError(
            f"Expected boolean for note.is_breath_or_sibilant, got {type(val).__name__}"
        )
    return val


def _resolve_instances_dir_opt(ctx: click.Context, raw: str | None) -> Path | None:
    if raw is None:
        return None
    source = ctx.get_parameter_source("instances_dir")
    cleaned = raw.strip()
    if not cleaned:
        if source == click.core.ParameterSource.COMMANDLINE:
            raise ValueError("--instances-dir cannot be empty")
        return None
    path = Path(cleaned)
    if path.exists() and not path.is_dir():
        raise ValueError(f"--instances-dir must be a directory: {path}")
    return path


def _warn_if_stub(inst: InstanceDescriptor, as_json: bool, role_label: str = "target") -> None:
    if not as_json and inst.is_ara_stub:
        click.echo(
            f"Warning: {role_label} instance {inst.uuid} ({inst.track_name!r}) is an ARA playback stub.",
            err=True,
        )


def _resolve_cli_instance(
    identifier: str,
    instances_dir: Path | None,
    *,
    instances: list[InstanceDescriptor] | None = None,
) -> InstanceDescriptor:
    if instances is None:
        return resolve_instance(identifier, instances_dir)
    try:
        return resolve_instance(identifier, instances=instances)
    except InstanceNotFoundError:
        exact = find_exact_uuid_instance(identifier, instances_dir)
        if exact is not None:
            return exact
        raise


def _load_optional_context(
    rpp_path: Path | None,
    chords_path: Path | None,
) -> tuple[RppProject | None, ChordGuide | None]:
    project = parse_rpp(rpp_path) if rpp_path is not None else None
    guide = load_chords_json(chords_path) if chords_path is not None else None
    return project, guide


def _active_chord_at(
    time_sec: float,
    project: RppProject | None,
    guide: ChordGuide | None,
) -> Chord | None:
    if guide is not None:
        chord = guide.chord_at(time_sec)
        if chord is not None:
            return chord
    if project is not None:
        marker = project.chord_at(time_sec)
        if marker is not None:
            return marker.chord
    return None


def _guide_notes_at(
    time_sec: float,
    project: RppProject | None,
    guide: ChordGuide | None,
) -> list[MidiNote]:
    notes: list[MidiNote] = []
    if project is not None:
        notes.extend(project.midi_notes_at(time_sec))
    if guide is not None:
        notes.extend(guide.guide_notes_at(time_sec))
    return notes


def _validate_note_timing(note: dict[str, Any], prefix: str) -> tuple[float, float, float, float]:
    start = _require_float(note["start_sec"], f"{prefix}.start_sec")
    dur = _require_float(note["duration_sec"], f"{prefix}.duration_sec")
    if dur < 0:
        raise ValueError(f"Negative duration for {prefix}.duration_sec: {dur}")
    end = start + dur
    mid = start + 0.5 * dur
    if not (math.isfinite(end) and math.isfinite(mid)):
        raise ValueError(f"Non-finite timing span for {prefix}")
    return start, dur, end, mid


def _align_source_note(
    dst_note: dict[str, Any],
    src_notes: list[dict[str, Any]],
    *,
    max_gap_sec: float = 0.25,
) -> dict[str, Any] | None:
    if not src_notes:
        return None
    dst_start, _, dst_end, dst_mid = _validate_note_timing(dst_note, "dst_note")

    best_overlap = 0.0
    best_overlap_dist = float("inf")
    best_overlap_note: dict[str, Any] | None = None

    best_gap = float("inf")
    best_gap_dist = float("inf")
    nearest_note: dict[str, Any] | None = None

    for src in src_notes:
        src_start, _, src_end, src_mid = _validate_note_timing(src, "src_note")
        dist = abs(src_mid - dst_mid)
        overlap = min(src_end, dst_end) - max(src_start, dst_start)
        gap = max(src_start - dst_end, dst_start - src_end, 0.0)
        if not (math.isfinite(dist) and math.isfinite(overlap) and math.isfinite(gap)):
            raise ValueError("Non-finite note alignment distance")

        if overlap > 0:
            if overlap > best_overlap + 1e-9 or (
                abs(overlap - best_overlap) <= 1e-9 and dist < best_overlap_dist
            ):
                best_overlap = overlap
                best_overlap_dist = dist
                best_overlap_note = src
            continue

        if gap <= max_gap_sec and (
            gap < best_gap - 1e-9 or (abs(gap - best_gap) <= 1e-9 and dist < best_gap_dist)
        ):
            best_gap = gap
            best_gap_dist = dist
            nearest_note = src

    return best_overlap_note if best_overlap_note is not None else nearest_note


def _parse_note_ids_arg(raw: str) -> list[int]:
    ids: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        ids.append(int(token))
    if not ids:
        raise ValueError("--note-ids must contain at least one integer ID")
    return ids


@click.group()
@click.version_option(package_name="pitchnet-reaper")
def main() -> None:
    """Control live PitchNet plugin instances alongside REAPER project state."""


@main.command("ls")
@click.option(
    "--rpp",
    "rpp_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional REAPER .rpp project file to match track indices and names.",
)
@click.option(
    "--prune-stale",
    is_flag=True,
    default=False,
    help="Delete stale instance descriptor files whose PID is no longer running.",
)
@click.option(
    "--instances-dir",
    envvar="PITCHNET_IPC_DIR",
    type=str,
    default=None,
    help="Directory containing PitchNet instance *.json descriptors.",
)
@click.option(
    "--all",
    "--include-stubs",
    "include_stubs",
    is_flag=True,
    default=False,
    help="Include secondary empty or unhydrated ARA playback stubs.",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
@click.pass_context
def ls_cmd(
    ctx: click.Context,
    rpp_path: Path | None,
    prune_stale: bool,
    instances_dir: str | None,
    include_stubs: bool,
    as_json: bool,
) -> None:
    """List active PitchNet instances and optional REAPER track matches."""
    try:
        resolved_dir = _resolve_instances_dir_opt(ctx, instances_dir)
        pruned_paths: list[Path] = []
        instances = discover_instances(
            resolved_dir,
            include_stubs=include_stubs,
            prune_stale=prune_stale,
            pruned_out=pruned_paths if prune_stale else None,
        )
        project = parse_rpp(rpp_path) if rpp_path is not None else None
        matched = match_instances_to_rpp(instances, project)
    except (DiscoveryError, RppParseError, ValueError, OverflowError, OSError) as exc:
        _fail(ctx, exc, as_json)
        return

    if as_json:
        payload = {
            "ok": True,
            "instances": matched,
            "pruned_count": len(pruned_paths),
            "pruned_paths": [str(p) for p in pruned_paths],
        }
        _echo_json(ctx, payload)
        return

    if prune_stale and pruned_paths:
        click.echo(f"Pruned {len(pruned_paths)} stale descriptor(s).")

    if not matched:
        click.echo("No live PitchNet instances found.")
        return

    stub_by_uuid = {inst.uuid: inst.is_ara_stub for inst in instances}
    uuid_width = 38 if include_stubs else 10
    header = f"{'UUID':<{uuid_width}} {'TRACK':<20} {'PORT':<7} {'PID':<8} {'FMT':<6} {'ROLE':<18} {'RPP TRACK'}"
    click.echo(header)
    click.echo("-" * len(header))
    for item in matched:
        rpp_info = (
            f"#{item['rpp_track_index']} {item['rpp_track_name']}"
            if item["rpp_track_index"] is not None
            else "-"
        )
        uuid_display = item["uuid"] if include_stubs else item["uuid"][:8]
        role_display = item.get("role", "primary")
        if stub_by_uuid.get(item["uuid"]) and str(role_display).lower() != "ara_playback_stub":
            role_display = f"{role_display} (stub)"
        click.echo(
            f"{uuid_display:<{uuid_width}} "
            f"{item['track_name']:<20} "
            f"{item['port']:<7} "
            f"{item['pid']:<8} "
            f"{item['format']:<6} "
            f"{role_display:<18} "
            f"{rpp_info}"
        )


@main.command("inspect")
@click.option("--track", required=True, help="Track name or UUID prefix of the PitchNet instance.")
@click.option(
    "--rpp",
    "rpp_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional REAPER .rpp project file for chord markers and MIDI guide notes.",
)
@click.option(
    "--chords",
    "chords_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional JSON chord/guide sidecar file.",
)
@click.option(
    "--instances-dir",
    envvar="PITCHNET_IPC_DIR",
    type=str,
    default=None,
    help="Directory containing PitchNet instance *.json descriptors.",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
@click.pass_context
def inspect_cmd(
    ctx: click.Context,
    track: str,
    rpp_path: Path | None,
    chords_path: Path | None,
    instances_dir: str | None,
    as_json: bool,
) -> None:
    """Inspect active PitchNet note blobs alongside REAPER chords and MIDI guides."""
    try:
        resolved_dir = _resolve_instances_dir_opt(ctx, instances_dir)
        inst = resolve_instance(track, resolved_dir)
        _warn_if_stub(inst, as_json, "target")
        project, guide = _load_optional_context(rpp_path, chords_path)
        with PitchNetClient(inst.base_url) as client:
            state = client.get_state()
            notes = client.get_notes()

        if not isinstance(state, dict):
            raise BridgeError("GET /state returned a non-object payload")
        raw_playhead = state.get("playhead_sec", 0.0)
        playhead_sec = (
            0.0 if raw_playhead is None else _require_float(raw_playhead, "playhead_sec")
        )
        state_track_name = _optional_str(state.get("track_name"), "state.track_name")
        state_key = _optional_str(state.get("key"), "state.key")
        state_scale = _optional_str(state.get("scale"), "state.scale")

        enriched_notes: list[dict[str, Any]] = []
        for note in notes:
            if not isinstance(note, dict):
                raise BridgeError("GET /notes contained a non-object note entry")
            note_id = _require_int(note["id"], "note.id")
            start_sec, duration_sec, _, mid_sec = _validate_note_timing(note, "note")
            cents_offset = _require_float(note.get("cents_offset", 0.0), "note.cents_offset")
            midi_val = _require_int(note["midi_note"], "note.midi_note")
            chord_obj = _active_chord_at(mid_sec, project, guide)
            guide_notes = _guide_notes_at(mid_sec, project, guide)
            enriched = dict(note)
            enriched["id"] = note_id
            enriched["start_sec"] = start_sec
            enriched["duration_sec"] = duration_sec
            enriched["cents_offset"] = cents_offset
            enriched["midi_note"] = midi_val
            enriched["note_name"] = midi_to_note_name(midi_val)
            enriched["is_breath_or_sibilant"] = _is_breath_flag(note)
            enriched["chord"] = chord_obj.symbol if chord_obj is not None else None
            enriched["guide_notes"] = [
                {
                    "pitch": gn.pitch,
                    "note_name": midi_to_note_name(gn.pitch),
                    "track_name": gn.track_name,
                    "start_sec": gn.start_sec,
                    "duration_sec": gn.duration_sec,
                }
                for gn in guide_notes
            ]
            enriched_notes.append(enriched)
    except (
        DiscoveryError,
        RppParseError,
        BridgeError,
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        AttributeError,
        OSError,
    ) as exc:
        _fail(ctx, exc, as_json)
        return

    if as_json:
        payload = {
            "ok": True,
            "instance": inst.to_dict(),
            "state": state,
            "notes": enriched_notes,
        }
        _echo_json(ctx, payload)
        return

    click.echo(
        f"Track: {state_track_name or inst.track_name} | "
        f"Key: {state_key} {state_scale} | "
        f"BPM: {state.get('bpm') or ''} | "
        f"Playhead: {playhead_sec:.3f}s | "
        f"Regions: {state.get('region_count', 0)}"
    )
    if not enriched_notes:
        click.echo("No notes detected.")
        return

    header = f"{'ID':<5} {'START':<8} {'DUR':<7} {'NOTE':<6} {'CENTS':<7} {'CHORD':<8} {'GUIDE'}"
    click.echo(header)
    click.echo("-" * len(header))
    for item in enriched_notes:
        tag = "*" if item.get("is_breath_or_sibilant") else ""
        note_col = f"{item['note_name']}{tag}"
        chord_col = item["chord"] or "-"
        guide_col = (
            ", ".join(f"{g['note_name']}({g['track_name']})" for g in item["guide_notes"])
            if item["guide_notes"]
            else "-"
        )
        click.echo(
            f"{item['id']:<5} "
            f"{item['start_sec']:<8.3f} "
            f"{item['duration_sec']:<7.3f} "
            f"{note_col:<6} "
            f"{item.get('cents_offset', 0.0):<+7.1f} "
            f"{chord_col:<8} "
            f"{guide_col}"
        )


@main.command("harmonize")
@click.option("--src", required=True, help="Source track name or UUID prefix.")
@click.option("--dst", required=True, help="Destination track name or UUID prefix.")
@click.option("--interval", required=True, help="Harmonic interval (e.g. '3rd', '-3rd', '8ve', '+4st').")
@click.option("--scale", "scale_spec", default=None, help="Scale override (e.g. 'G major').")
@click.option(
    "--rpp",
    "rpp_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional REAPER .rpp project file for chord-aware harmony.",
)
@click.option(
    "--chords",
    "chords_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional JSON chord/guide sidecar file.",
)
@click.option(
    "--max-gap",
    type=float,
    default=0.25,
    show_default=True,
    help="Max edge-to-edge gap in seconds for non-overlapping note alignment.",
)
@click.option(
    "--preserve-src-cents",
    is_flag=True,
    default=False,
    help="Carry source note cents offset onto harmonized target pitch.",
)
@click.option("--dry-run", is_flag=True, default=False, help="Preview edits without sending POST /notes/edit.")
@click.option(
    "--instances-dir",
    envvar="PITCHNET_IPC_DIR",
    type=str,
    default=None,
    help="Directory containing PitchNet instance *.json descriptors.",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
@click.pass_context
def harmonize_cmd(
    ctx: click.Context,
    src: str,
    dst: str,
    interval: str,
    scale_spec: str | None,
    rpp_path: Path | None,
    chords_path: Path | None,
    max_gap: float,
    preserve_src_cents: bool,
    dry_run: bool,
    instances_dir: str | None,
    as_json: bool,
) -> None:
    """Compute diatonic/chord-aware harmonies from source to destination track."""
    try:
        if not math.isfinite(max_gap) or max_gap < 0:
            raise ValueError("--max-gap must be a finite number >= 0")
        resolved_dir = _resolve_instances_dir_opt(ctx, instances_dir)
        iv_spec = parse_interval(interval)
        instances = discover_instances(resolved_dir, include_stubs=False)
        src_inst = _resolve_cli_instance(src, resolved_dir, instances=instances)
        if src.strip().lower() == dst.strip().lower():
            dst_inst = src_inst
        else:
            dst_inst = _resolve_cli_instance(dst, resolved_dir, instances=instances)
        _warn_if_stub(src_inst, as_json, "source")
        if dst_inst.uuid.lower() != src_inst.uuid.lower():
            _warn_if_stub(dst_inst, as_json, "destination")
        project, guide = _load_optional_context(rpp_path, chords_path)

        with PitchNetClient(src_inst.base_url) as src_client:
            src_state = src_client.get_state()
            src_notes = src_client.get_notes()

        if scale_spec is not None:
            scale_obj = parse_scale(scale_spec)
        elif guide is not None and guide.scale is not None:
            scale_obj = parse_scale(guide.scale)
        else:
            scale_obj = parse_scale_from_state(
                _optional_str(src_state.get("key"), "state.key"),
                _optional_str(src_state.get("scale"), "state.scale"),
            )

        if iv_spec.semitones is None and iv_spec.steps != 0 and len(scale_obj.pitch_classes) != 7:
            raise ValueError(
                f"Diatonic interval {iv_spec.raw!r} requires a 7-note scale, got "
                f"{len(scale_obj.pitch_classes)}-note scale {scale_obj.name!r}. Pass a 7-note --scale "
                "(e.g. 'G major') or a fixed semitone interval (e.g. '+4st' or 'M3')."
            )

        same_instance = src_inst.uuid.lower() == dst_inst.uuid.lower()
        if same_instance:
            dst_notes = src_notes
        else:
            with PitchNetClient(dst_inst.base_url) as dst_client:
                dst_notes = dst_client.get_notes()

        if not isinstance(src_notes, list) or not all(isinstance(n, dict) for n in src_notes):
            raise BridgeError("GET /notes contained a non-object source note entry")
        if not isinstance(dst_notes, list) or not all(isinstance(n, dict) for n in dst_notes):
            raise BridgeError("GET /notes contained a non-object destination note entry")

        voiced_src = [n for n in src_notes if not _is_breath_flag(n)]
        for src_note in voiced_src:
            _validate_note_timing(src_note, "src_note")
        planned: list[dict[str, Any]] = []
        skipped_unaligned: list[int] = []
        grouped_ids: dict[float, list[int]] = defaultdict(list)

        for dst_note in dst_notes:
            if _is_breath_flag(dst_note):
                continue

            note_id = _require_int(dst_note["id"], "note.id")
            dst_start_sec, _, _, mid_sec = _validate_note_timing(dst_note, "dst_note")
            if same_instance:
                matched_src = dst_note
            else:
                matched_src = _align_source_note(dst_note, voiced_src, max_gap_sec=max_gap)
                if matched_src is None:
                    skipped_unaligned.append(note_id)
                    continue

            active_chord = _active_chord_at(mid_sec, project, guide)
            src_midi = _require_int(matched_src["midi_note"], "src_note.midi_note")
            dst_midi = _require_int(dst_note["midi_note"], "dst_note.midi_note")
            src_cents = _require_float(matched_src.get("cents_offset", 0.0), "src_note.cents_offset")
            dst_cents = _require_float(dst_note.get("cents_offset", 0.0), "dst_note.cents_offset")
            harmony = compute_harmony_shift(src_midi, iv_spec, scale_obj, chord=active_chord)

            dst_exact = float(dst_midi) + dst_cents / 100.0
            raw_target_exact = float(harmony.target_midi) + (
                src_cents / 100.0 if preserve_src_cents else 0.0
            )
            target_exact = max(24.0, min(96.0, raw_target_exact))
            target_midi = max(24, min(96, harmony.target_midi))
            delta = round(target_exact - dst_exact, 4)
            if not math.isfinite(delta):
                raise ValueError(f"Computed non-finite pitch delta for note {note_id}")
            if abs(delta) > 120.0:
                raise ValueError(
                    f"Computed pitch delta {delta} semitones exceeds allowed [-120, 120] range for note {note_id}"
                )

            if abs(delta) > 1e-4:
                grouped_ids[delta].append(note_id)

            planned.append(
                {
                    "dst_id": note_id,
                    "src_id": _require_int(matched_src["id"], "src_note.id"),
                    "start_sec": dst_start_sec,
                    "src_midi": src_midi,
                    "src_note": midi_to_note_name(src_midi),
                    "src_cents": src_cents,
                    "dst_midi": dst_midi,
                    "dst_note": midi_to_note_name(dst_midi),
                    "dst_cents": dst_cents,
                    "target_midi": target_midi,
                    "target_note": midi_to_note_name(target_midi),
                    "target_exact": target_exact,
                    "delta_semitones": delta,
                    "badge": harmony.badge,
                    "chord": active_chord.symbol if active_chord is not None else None,
                }
            )

        ops: list[dict[str, Any]] = [
            {"type": "move_pitch", "ids": ids, "value": delta}
            for delta, ids in grouped_ids.items()
        ]

        api_response: dict[str, Any] | None = None
        if not dry_run and ops:
            with PitchNetClient(dst_inst.base_url) as dst_client:
                api_response = dst_client.edit_notes(ops)
            if api_response.get("ok") is False:
                raise BridgeApiError(
                    str(api_response.get("error") or "PitchNet bridge POST /notes/edit returned ok=false")
                )
    except (
        DiscoveryError,
        RppParseError,
        BridgeError,
        ValueError,
        OverflowError,
        KeyError,
        TypeError,
        AttributeError,
        OSError,
    ) as exc:
        _fail(ctx, exc, as_json)
        return

    if as_json:
        payload = {
            "ok": True,
            "dry_run": dry_run,
            "src": src_inst.track_name,
            "dst": dst_inst.track_name,
            "scale": scale_obj.name,
            "interval": interval,
            "ops": ops,
            "notes": planned,
            "skipped_unaligned": skipped_unaligned,
            "response": api_response,
        }
        _echo_json(ctx, payload)
        return

    mode = "DRY RUN" if dry_run else "APPLIED"
    click.echo(
        f"[{mode}] Harmonize {src_inst.track_name} -> {dst_inst.track_name} "
        f"({interval}, scale={scale_obj.name})"
    )
    for item in planned:
        chord_label = f" [{item['chord']}]" if item["chord"] else ""
        if item["dst_midi"] != item["src_midi"]:
            click.echo(
                f"  note {item['dst_id']}: src={item['src_note']} dst={item['dst_note']} -> {item['target_note']} "
                f"({item['badge']}, delta={item['delta_semitones']:+.4g}st){chord_label}"
            )
        else:
            click.echo(
                f"  note {item['dst_id']}: {item['src_note']} -> {item['target_note']} "
                f"({item['badge']}, delta={item['delta_semitones']:+.4g}st){chord_label}"
            )
    if skipped_unaligned:
        click.echo(f"Skipped {len(skipped_unaligned)} unaligned note(s): {skipped_unaligned}")
    if not ops:
        click.echo("No pitch changes needed.")
    elif api_response is not None:
        click.echo(
            f"Committed {api_response.get('applied_ops', len(ops))} op(s), "
            f"{api_response.get('notes_modified', 0)} note(s) modified "
            f"(undo={api_response.get('undo_name', '')!r})."
        )


@main.command("tighten")
@click.option("--track", required=True, help="Track name or UUID prefix of the PitchNet instance.")
@click.option(
    "--center",
    type=click.FloatRange(0.0, 100.0),
    default=80.0,
    show_default=True,
    help="Pitch center percentage (0..100).",
)
@click.option(
    "--drift",
    type=click.FloatRange(0.0, 100.0),
    default=40.0,
    show_default=True,
    help="Pitch drift reduction percentage (0..100).",
)
@click.option("--scale", "scale_spec", default=None, help="Scale override (e.g. 'G major').")
@click.option("--note-ids", "note_ids_raw", default=None, help="Comma-separated note IDs to quantize.")
@click.option("--dry-run", is_flag=True, default=False, help="Preview payload without sending POST /notes/quantize.")
@click.option(
    "--instances-dir",
    envvar="PITCHNET_IPC_DIR",
    type=str,
    default=None,
    help="Directory containing PitchNet instance *.json descriptors.",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
@click.pass_context
def tighten_cmd(
    ctx: click.Context,
    track: str,
    center: float,
    drift: float,
    scale_spec: str | None,
    note_ids_raw: str | None,
    dry_run: bool,
    instances_dir: str | None,
    as_json: bool,
) -> None:
    """Batch-quantize pitch center and drift on a PitchNet instance."""
    try:
        if not math.isfinite(center) or not math.isfinite(drift):
            raise ValueError("--center and --drift must be finite numbers in 0..100")
        resolved_dir = _resolve_instances_dir_opt(ctx, instances_dir)
        explicit_ids = _parse_note_ids_arg(note_ids_raw) if note_ids_raw is not None else None
        explicit_scale = parse_scale(scale_spec) if scale_spec is not None else None
        inst = resolve_instance(track, resolved_dir)
        _warn_if_stub(inst, as_json, "target")

        with PitchNetClient(inst.base_url) as client:
            if explicit_scale is not None:
                scale_obj = explicit_scale
            else:
                state = client.get_state()
                scale_obj = parse_scale_from_state(
                    _optional_str(state.get("key"), "state.key"),
                    _optional_str(state.get("scale"), "state.scale"),
                )
            if explicit_ids is not None:
                target_ids = explicit_ids
            else:
                notes = client.get_notes()
                target_ids = [
                    _require_int(n["id"], "note.id")
                    for n in notes
                    if not _is_breath_flag(n)
                ]

            scale_pcs = sorted(set(scale_obj.pitch_classes))
            request_payload = {
                "note_ids": target_ids,
                "scale_pcs": scale_pcs,
                "center_pct": center,
                "drift_pct": drift,
            }
            api_response = (
                None
                if (dry_run or not target_ids)
                else client.quantize_notes(
                    note_ids=target_ids,
                    scale_pcs=scale_pcs,
                    center_pct=center,
                    drift_pct=drift,
                )
            )
            if api_response is not None and api_response.get("ok") is False:
                raise BridgeApiError(
                    str(
                        api_response.get("error")
                        or "PitchNet bridge POST /notes/quantize returned ok=false"
                    )
                )
    except (
        DiscoveryError,
        BridgeError,
        ValueError,
        OverflowError,
        KeyError,
        TypeError,
        AttributeError,
        OSError,
    ) as exc:
        _fail(ctx, exc, as_json)
        return

    if as_json:
        payload = {
            "ok": True,
            "dry_run": dry_run,
            "skipped": not target_ids,
            "track": inst.track_name,
            "scale": scale_obj.name,
            "request": request_payload,
            "response": api_response,
        }
        _echo_json(ctx, payload)
        return

    if not target_ids:
        click.echo("No eligible notes to tighten.")
        return

    mode = "DRY RUN" if dry_run else "APPLIED"
    click.echo(
        f"[{mode}] Tighten {inst.track_name} (scale={scale_obj.name}, "
        f"center={center}%, drift={drift}%, notes={len(target_ids)})"
    )
    if api_response is not None:
        click.echo(f"Modified {api_response.get('notes_modified', 0)} note(s).")


_MAX_INT64 = (1 << 63) - 1
_MAX_EXACT_FLOAT_INT = 1 << 53


def _convert_capture_range(
    has_sec: bool,
    s_sec_in: float,
    e_sec_in: float,
    start_samp_in: int,
    end_samp_in: int,
    resolved_sr: float,
) -> tuple[int, int, float, float]:
    """Convert and bounds-check a capture range against resolved_sr before any POST."""
    if not math.isfinite(resolved_sr) or resolved_sr <= 0.0:
        raise ValueError(
            f"Sample rate must be finite and > 0, got {resolved_sr!r}. Pass --sample-rate."
        )
    if has_sec:
        s_prod = s_sec_in * resolved_sr
        e_prod = e_sec_in * resolved_sr
        if not math.isfinite(s_prod) or not math.isfinite(e_prod):
            raise ValueError("Sample conversion overflowed to a non-finite value.")
        if e_prod > float(_MAX_EXACT_FLOAT_INT):
            raise ValueError(
                f"Converted sample position exceeds exact float64 range ({_MAX_EXACT_FLOAT_INT})."
            )
        start_samp = int(round(s_prod))
        end_samp = int(round(e_prod))
        if end_samp <= start_samp:
            raise ValueError(
                "Converted sample range is empty (end_sample <= start_sample); use a wider range."
            )
        return start_samp, end_samp, s_sec_in, e_sec_in

    s_sec = float(start_samp_in) / resolved_sr
    e_sec = float(end_samp_in) / resolved_sr
    if not math.isfinite(s_sec) or not math.isfinite(e_sec):
        raise ValueError("Converted second range overflowed to a non-finite value.")
    return start_samp_in, end_samp_in, s_sec, e_sec


@main.command("capture")
@click.option("--track", required=True, help="Track name or UUID prefix of the PitchNet instance.")
@click.option("--start-sec", type=float, default=None, help="Range start time in seconds (>= 0).")
@click.option("--end-sec", type=float, default=None, help="Range end time in seconds (> start-sec).")
@click.option("--start-sample", type=int, default=None, help="Range start position in samples (>= 0).")
@click.option("--end-sample", type=int, default=None, help="Range end position in samples (> start-sample).")
@click.option(
    "--sample-rate",
    type=float,
    default=None,
    help="Optional sample rate override for seconds/samples conversion.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Preview payload without sending POST /capture/regions.",
)
@click.option(
    "--instances-dir",
    envvar="PITCHNET_IPC_DIR",
    type=str,
    default=None,
    help="Directory containing PitchNet instance *.json descriptors.",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
@click.pass_context
def capture_cmd(
    ctx: click.Context,
    track: str,
    start_sec: float | None,
    end_sec: float | None,
    start_sample: int | None,
    end_sample: int | None,
    sample_rate: float | None,
    dry_run: bool,
    instances_dir: str | None,
    as_json: bool,
) -> None:
    """Arm targeted capture or re-analyze an existing region via POST /capture/regions."""
    try:
        has_sec = start_sec is not None or end_sec is not None
        has_sample = start_sample is not None or end_sample is not None
        if has_sec and has_sample:
            raise ValueError(
                "Specify either --start-sec/--end-sec or --start-sample/--end-sample, not both."
            )
        if not has_sec and not has_sample:
            raise ValueError(
                "Provide either --start-sec and --end-sec, or --start-sample and --end-sample."
            )
        if has_sec and (start_sec is None or end_sec is None):
            raise ValueError("Both --start-sec and --end-sec are required together.")
        if has_sample and (start_sample is None or end_sample is None):
            raise ValueError("Both --start-sample and --end-sample are required together.")
        if sample_rate is not None:
            resolved_sr_override = _require_float(sample_rate, "--sample-rate")
            if resolved_sr_override <= 0.0:
                raise ValueError("--sample-rate must be a finite number > 0.")
        else:
            resolved_sr_override = None

        s_sec_in = 0.0
        e_sec_in = 0.0
        start_samp_in = 0
        end_samp_in = 0
        if has_sec:
            assert start_sec is not None and end_sec is not None
            s_sec_in = _require_float(start_sec, "--start-sec")
            e_sec_in = _require_float(end_sec, "--end-sec")
            if s_sec_in == 0.0:
                s_sec_in = 0.0
            if e_sec_in == 0.0:
                e_sec_in = 0.0
            if s_sec_in < 0.0 or e_sec_in <= s_sec_in:
                raise ValueError("Expected 0 <= --start-sec < --end-sec.")
        else:
            assert start_sample is not None and end_sample is not None
            start_samp_in = _require_int(start_sample, "--start-sample")
            end_samp_in = _require_int(end_sample, "--end-sample")
            if start_samp_in < 0 or end_samp_in <= start_samp_in:
                raise ValueError("Expected 0 <= --start-sample < --end-sample.")
            if end_samp_in > _MAX_INT64:
                raise ValueError(f"--end-sample must be <= {_MAX_INT64}.")

        preconverted: tuple[int, int, float, float] | None = None
        if resolved_sr_override is not None:
            preconverted = _convert_capture_range(
                has_sec, s_sec_in, e_sec_in, start_samp_in, end_samp_in, resolved_sr_override
            )

        resolved_dir = _resolve_instances_dir_opt(ctx, instances_dir)
        inst = resolve_instance(track, resolved_dir)
        _warn_if_stub(inst, as_json, "target")

        if preconverted is not None:
            assert resolved_sr_override is not None
            resolved_sr = resolved_sr_override
            start_samp, end_samp, s_sec, e_sec = preconverted
        else:
            try:
                resolved_sr = _require_float(inst.sample_rate, "instance.sample_rate")
            except ValueError as exc:
                raise ValueError(f"{exc}. Pass --sample-rate.") from exc
            if resolved_sr <= 0.0:
                raise ValueError(
                    f"Instance sample rate must be finite and > 0, got {resolved_sr!r}. Pass --sample-rate."
                )
            start_samp, end_samp, s_sec, e_sec = _convert_capture_range(
                has_sec, s_sec_in, e_sec_in, start_samp_in, end_samp_in, resolved_sr
            )

        api_response: dict[str, Any] | None = None
        mode_label = "DRY RUN"
        region_count_val: int | None = None
        if not dry_run:
            with PitchNetClient(inst.base_url) as client:
                api_response = client.capture_regions(start_samp, end_samp)
            if api_response.get("ok") is not True:
                err_raw = api_response.get("error")
                err_msg = (
                    err_raw.strip()
                    if isinstance(err_raw, str) and err_raw.strip()
                    else "PitchNet bridge POST /capture/regions did not return ok=true"
                )
                raise BridgeApiError(err_msg)
            if "start_sample" in api_response and api_response["start_sample"] is not None:
                echoed_start = _require_int(api_response["start_sample"], "response.start_sample")
                if echoed_start != start_samp:
                    raise BridgeApiError(
                        f"Bridge echoed start_sample={echoed_start}, expected {start_samp}."
                    )
            if "end_sample" in api_response and api_response["end_sample"] is not None:
                echoed_end = _require_int(api_response["end_sample"], "response.end_sample")
                if echoed_end != end_samp:
                    raise BridgeApiError(
                        f"Bridge echoed end_sample={echoed_end}, expected {end_samp}."
                    )
            mode_raw = _optional_str(api_response.get("mode"), "response.mode").strip()
            mode_label = mode_raw or "OK"
            if "region_count" in api_response and api_response["region_count"] is not None:
                region_count_val = _require_int(
                    api_response["region_count"], "response.region_count"
                )
                if region_count_val < 0:
                    raise ValueError(
                        f"Expected non-negative integer for response.region_count, got {region_count_val}."
                    )
    except (
        DiscoveryError,
        BridgeError,
        ValueError,
        OverflowError,
        KeyError,
        TypeError,
        AttributeError,
        OSError,
    ) as exc:
        _fail(ctx, exc, as_json)
        return

    if as_json:
        payload = {
            "ok": True,
            "dry_run": dry_run,
            "track": inst.track_name,
            "instance": inst.to_dict(),
            "start_sample": start_samp,
            "end_sample": end_samp,
            "start_sec": s_sec,
            "end_sec": e_sec,
            "sample_rate": resolved_sr,
            "response": api_response,
        }
        _echo_json(ctx, payload)
        return

    region_count_info = ""
    if region_count_val is not None:
        region_count_info = f", regions={region_count_val}"
    click.echo(
        f"[{mode_label}] Capture {inst.track_name}: "
        f"samples [{start_samp}, {end_samp}) "
        f"({s_sec:.3f}s to {e_sec:.3f}s @ {resolved_sr:g} Hz{region_count_info})"
    )
