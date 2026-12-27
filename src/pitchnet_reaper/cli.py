"""Command-line interface for pitchnet-reaper."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import click

from pitchnet_reaper.client import BridgeError, PitchNetClient
from pitchnet_reaper.discovery import (
    DiscoveryError,
    discover_instances,
    match_instances_to_rpp,
    prune_stale_descriptors,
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
        click.echo(json.dumps({"ok": False, "error": str(exc)}), err=True)
    else:
        click.echo(f"Error: {exc}", err=True)
    ctx.exit(1)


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


def _note_midpoint(note: dict[str, Any]) -> float:
    start = float(note.get("start_sec", 0.0))
    dur = float(note.get("duration_sec", 0.0))
    return start + 0.5 * dur


def _align_source_note(
    dst_note: dict[str, Any],
    src_notes: list[dict[str, Any]],
    *,
    max_gap_sec: float = 0.25,
) -> dict[str, Any] | None:
    if not src_notes:
        return None
    dst_start = float(dst_note.get("start_sec", 0.0))
    dst_dur = float(dst_note.get("duration_sec", 0.0))
    dst_end = dst_start + dst_dur
    dst_mid = dst_start + 0.5 * dst_dur

    best_overlap = 0.0
    best_overlap_dist = float("inf")
    best_overlap_note: dict[str, Any] | None = None

    best_gap = float("inf")
    best_gap_dist = float("inf")
    nearest_note: dict[str, Any] | None = None

    for src in src_notes:
        src_start = float(src.get("start_sec", 0.0))
        src_dur = float(src.get("duration_sec", 0.0))
        src_end = src_start + src_dur
        src_mid = src_start + 0.5 * src_dur
        dist = abs(src_mid - dst_mid)

        overlap = min(src_end, dst_end) - max(src_start, dst_start)
        if overlap > 0:
            if overlap > best_overlap + 1e-9 or (
                abs(overlap - best_overlap) <= 1e-9 and dist < best_overlap_dist
            ):
                best_overlap = overlap
                best_overlap_dist = dist
                best_overlap_note = src
            continue

        gap = max(src_start - dst_end, dst_start - src_end, 0.0)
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
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory containing PitchNet instance *.json descriptors.",
)
@click.option(
    "--all",
    "--include-stubs",
    "include_stubs",
    is_flag=True,
    default=False,
    help="Include secondary empty ARA playback stubs.",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON output.")
@click.pass_context
def ls_cmd(
    ctx: click.Context,
    rpp_path: Path | None,
    prune_stale: bool,
    instances_dir: Path | None,
    include_stubs: bool,
    as_json: bool,
) -> None:
    """List active PitchNet instances and optional REAPER track matches."""
    try:
        pruned_paths = prune_stale_descriptors(instances_dir) if prune_stale else []
        instances = discover_instances(instances_dir, include_stubs=include_stubs)
        project = parse_rpp(rpp_path) if rpp_path is not None else None
        matched = match_instances_to_rpp(instances, project)
    except (DiscoveryError, RppParseError, OSError) as exc:
        _fail(ctx, exc, as_json)
        return

    if as_json:
        payload = {
            "ok": True,
            "instances": matched,
            "pruned_count": len(pruned_paths),
            "pruned_paths": [str(p) for p in pruned_paths],
        }
        click.echo(json.dumps(payload, indent=2))
        return

    if prune_stale and pruned_paths:
        click.echo(f"Pruned {len(pruned_paths)} stale descriptor(s).")

    if not matched:
        click.echo("No live PitchNet instances found.")
        return

    header = f"{'UUID':<10} {'TRACK':<20} {'PORT':<7} {'PID':<8} {'FMT':<6} {'ROLE':<18} {'RPP TRACK'}"
    click.echo(header)
    click.echo("-" * len(header))
    for item in matched:
        rpp_info = (
            f"#{item['rpp_track_index']} {item['rpp_track_name']}"
            if item["rpp_track_index"] is not None
            else "-"
        )
        click.echo(
            f"{item['uuid'][:8]:<10} "
            f"{item['track_name']:<20} "
            f"{item['port']:<7} "
            f"{item['pid']:<8} "
            f"{item['format']:<6} "
            f"{item.get('role', 'primary'):<18} "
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
    type=click.Path(file_okay=False, path_type=Path),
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
    instances_dir: Path | None,
    as_json: bool,
) -> None:
    """Inspect active PitchNet note blobs alongside REAPER chords and MIDI guides."""
    try:
        inst = resolve_instance(track, instances_dir)
        project, guide = _load_optional_context(rpp_path, chords_path)
        with PitchNetClient(inst.base_url) as client:
            state = client.get_state()
            notes = client.get_notes()

        if not isinstance(state, dict):
            raise BridgeError("GET /state returned a non-object payload")
        raw_playhead = state.get("playhead_sec", 0.0)
        playhead_sec = float(0.0 if raw_playhead is None else raw_playhead)

        enriched_notes: list[dict[str, Any]] = []
        for note in notes:
            if not isinstance(note, dict):
                raise BridgeError("GET /notes contained a non-object note entry")
            mid_sec = _note_midpoint(note)
            chord_obj = _active_chord_at(mid_sec, project, guide)
            guide_notes = _guide_notes_at(mid_sec, project, guide)
            note_id = int(note["id"])
            start_sec = float(note["start_sec"])
            duration_sec = float(note["duration_sec"])
            cents_offset = float(note.get("cents_offset", 0.0))
            midi_val = int(note["midi_note"])
            enriched = dict(note)
            enriched["id"] = note_id
            enriched["start_sec"] = start_sec
            enriched["duration_sec"] = duration_sec
            enriched["cents_offset"] = cents_offset
            enriched["midi_note"] = midi_val
            enriched["note_name"] = midi_to_note_name(midi_val)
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
        click.echo(json.dumps(payload, indent=2))
        return

    click.echo(
        f"Track: {state.get('track_name', inst.track_name)} | "
        f"Key: {state.get('key', '')} {state.get('scale', '')} | "
        f"BPM: {state.get('bpm', '')} | "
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
    type=click.Path(file_okay=False, path_type=Path),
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
    instances_dir: Path | None,
    as_json: bool,
) -> None:
    """Compute diatonic/chord-aware harmonies from source to destination track."""
    try:
        if not math.isfinite(max_gap) or max_gap < 0:
            raise ValueError("--max-gap must be a finite number >= 0")
        iv_spec = parse_interval(interval)
        instances = discover_instances(instances_dir, include_stubs=True)
        src_inst = resolve_instance(src, instances=instances)
        dst_inst = resolve_instance(dst, instances=instances)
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
                str(src_state.get("key", "")),
                str(src_state.get("scale", "")),
            )

        if iv_spec.semitones is None and iv_spec.steps != 0 and len(scale_obj.pitch_classes) != 7:
            raise ValueError(
                f"Diatonic interval {iv_spec.raw!r} requires a 7-note scale, got "
                f"{len(scale_obj.pitch_classes)}-note scale {scale_obj.name!r}. Pass a 7-note --scale "
                "(e.g. 'G major') or a fixed semitone interval (e.g. '+4st' or 'M3')."
            )

        same_instance = src_inst.uuid == dst_inst.uuid
        if same_instance:
            dst_notes = src_notes
        else:
            with PitchNetClient(dst_inst.base_url) as dst_client:
                dst_notes = dst_client.get_notes()

        voiced_src = [n for n in src_notes if not n.get("is_breath_or_sibilant", False)]
        planned: list[dict[str, Any]] = []
        skipped_unaligned: list[int] = []
        grouped_ids: dict[float, list[int]] = defaultdict(list)

        for dst_note in dst_notes:
            if dst_note.get("is_breath_or_sibilant", False):
                continue

            note_id = int(dst_note["id"])
            if same_instance:
                matched_src = dst_note
            else:
                matched_src = _align_source_note(dst_note, voiced_src, max_gap_sec=max_gap)
                if matched_src is None:
                    skipped_unaligned.append(note_id)
                    continue

            mid_sec = _note_midpoint(dst_note)
            active_chord = _active_chord_at(mid_sec, project, guide)
            src_midi = int(matched_src["midi_note"])
            dst_midi = int(dst_note["midi_note"])
            src_cents = float(matched_src.get("cents_offset", 0.0))
            dst_cents = float(dst_note.get("cents_offset", 0.0))
            harmony = compute_harmony_shift(src_midi, iv_spec, scale_obj, chord=active_chord)

            dst_exact = float(dst_midi) + dst_cents / 100.0
            target_exact = float(harmony.target_midi) + (
                src_cents / 100.0 if preserve_src_cents else 0.0
            )
            delta = round(target_exact - dst_exact, 4)

            if abs(delta) > 1e-4:
                grouped_ids[delta].append(note_id)

            planned.append(
                {
                    "dst_id": note_id,
                    "src_id": int(matched_src["id"]),
                    "start_sec": float(dst_note["start_sec"]),
                    "src_midi": src_midi,
                    "src_note": midi_to_note_name(src_midi),
                    "src_cents": src_cents,
                    "dst_midi": dst_midi,
                    "dst_note": midi_to_note_name(dst_midi),
                    "dst_cents": dst_cents,
                    "target_midi": harmony.target_midi,
                    "target_note": midi_to_note_name(harmony.target_midi),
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
    except (
        DiscoveryError,
        RppParseError,
        BridgeError,
        ValueError,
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
        click.echo(json.dumps(payload, indent=2))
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
    type=click.Path(file_okay=False, path_type=Path),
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
    instances_dir: Path | None,
    as_json: bool,
) -> None:
    """Batch-quantize pitch center and drift on a PitchNet instance."""
    try:
        if not math.isfinite(center) or not math.isfinite(drift):
            raise ValueError("--center and --drift must be finite numbers in 0..100")
        inst = resolve_instance(track, instances_dir)
        explicit_ids = _parse_note_ids_arg(note_ids_raw) if note_ids_raw is not None else None

        with PitchNetClient(inst.base_url) as client:
            state = client.get_state()
            scale_obj = (
                parse_scale(scale_spec)
                if scale_spec is not None
                else parse_scale_from_state(
                    str(state.get("key", "")),
                    str(state.get("scale", "")),
                )
            )
            if explicit_ids is not None:
                target_ids = explicit_ids
            else:
                notes = client.get_notes()
                target_ids = [
                    int(n["id"])
                    for n in notes
                    if not n.get("is_breath_or_sibilant", False)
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
    except (
        DiscoveryError,
        BridgeError,
        ValueError,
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
        click.echo(json.dumps(payload, indent=2))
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
