# pitchnet-reaper

Standalone Python CLI and library that bridges REAPER project state (tracks, chord markers, MIDI guide items, tempo) with active PitchNet plugin instances over PitchNet's Spec 1 localhost HTTP control bridge.

## Installation

```bash
uv sync
```

## Instance Discovery

PitchNet plugin instances write JSON descriptors to `/tmp/pitchnet/instances/*.json`. You can override this path with `--instances-dir` or the `PITCHNET_IPC_DIR` environment variable.

## Commands

### List active instances

```bash
uv run pitchnet-reaper ls
uv run pitchnet-reaper ls --rpp path/to/session.rpp --prune-stale
uv run pitchnet-reaper ls --json
```

### Inspect notes alongside REAPER chords and MIDI guides

```bash
uv run pitchnet-reaper inspect --track "Lead Vox" --rpp path/to/session.rpp
uv run pitchnet-reaper inspect --track "Lead Vox" --chords chords.json --json
```

### Harmonize a vocal track

Computes diatonic and chord-aware harmony shifts against `--scale` (defaulting to the source track's `/state` key and scale) and optional `--rpp` chord markers or `--chords` sidecar JSON, then sends a batch `POST /notes/edit` request.

```bash
uv run pitchnet-reaper harmonize --src "Lead Vox" --dst "Harmony High" --interval 3rd --rpp path/to/session.rpp --dry-run
uv run pitchnet-reaper harmonize --src "Lead Vox" --dst "Harmony High" --interval 3rd --scale "G major" --rpp path/to/session.rpp
uv run pitchnet-reaper harmonize --src "Lead Vox" --dst "Harmony Low" --interval "3rd below"
```

### Batch-quantize pitch center and drift

Sends `POST /notes/quantize` using `--scale` or the instance's `/state` key and scale.

```bash
uv run pitchnet-reaper tighten --track "Lead Vox" --center 80 --drift 40
uv run pitchnet-reaper tighten --track "Lead Vox" --center 85 --drift 50 --note-ids 1,2,3 --scale "G major"
```

### Trigger targeted capture or region re-analysis

Sends `POST /capture/regions` with sample bounds converted from seconds (using the instance's descriptor sample rate or `--sample-rate`, which also overrides the sample rate used for display in sample mode) or explicit sample positions.

```bash
uv run pitchnet-reaper capture --track "Non-ARA Capture" --start-sec 0.5 --end-sec 2.0
uv run pitchnet-reaper capture --track "Non-ARA Capture" --start-sample 48000 --end-sample 96000 --json
uv run pitchnet-reaper capture --track "Non-ARA Capture" --start-sec 1.0 --end-sec 2.5 --dry-run
```

## Running Tests

```bash
uv run pytest -v
```
