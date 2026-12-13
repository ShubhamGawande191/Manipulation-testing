"""Record one sweep of every MiniLab 3 control and summarise what the device sends.

    uv run midi-map                 # records until Ctrl-C, then prints and saves the summary

Press each key once softly and once hard, move each fader end to end, turn each encoder one full
turn each way. The summary (note range, channel, velocity range, CC numbers and their value
ranges, step counts per CC) is what `config/minilab.yaml` needs so the sim emitter
(`sim/minilab_midi.py`) sends the same messages as the device. Read-only: nothing is sent to
the keyboard. Needs `uv sync --extra midi`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer

from robot_manipulator.io.midi import CONTROL_CHANGE, NOTE_ON, MidiEvent, MidiListener

app = typer.Typer(add_completion=False, help=__doc__)


def summarize_events(events: list[MidiEvent]) -> dict:
    ons = [e for e in events if e.kind == NOTE_ON]
    notes: dict[int, list[int]] = {}
    for e in ons:
        notes.setdefault(e.number, []).append(e.value)
    ccs: dict[int, list[MidiEvent]] = {}
    for e in events:
        if e.kind == CONTROL_CHANGE:
            ccs.setdefault(e.number, []).append(e)
    cc_rows = {}
    for num, evs in sorted(ccs.items()):
        vals = [e.value for e in evs]
        steps = [b - a for a, b in zip(vals, vals[1:])]
        cc_rows[num] = {
            "channel": evs[0].channel,
            "events": len(evs),
            "min": min(vals),
            "max": max(vals),
            "first": vals[0],
            "last": vals[-1],
            "max_step": max((abs(s) for s in steps), default=0),
            # a relative-mode encoder repeats a few values around 64 instead of sweeping
            "distinct_values": len(set(vals)),
        }
    return {
        "notes": {
            "count": len(notes),
            "lowest": min(notes) if notes else None,
            "highest": max(notes) if notes else None,
            "channels": sorted({e.channel for e in ons}),
            "velocity_min": min((e.value for e in ons), default=None),
            "velocity_max": max((e.value for e in ons), default=None),
            "per_note_velocities": {n: v for n, v in sorted(notes.items())},
        },
        "cc": cc_rows,
    }


@app.command()
def main(
    port: str = typer.Option("Minilab3", help="substring of the MIDI input port name"),
    out: Path | None = None,
) -> None:
    listener = MidiListener(port)
    name = listener.open()
    typer.echo(f"listening on {name}; move every control, then press Ctrl-C")
    try:
        while True:
            for e in listener.poll():
                typer.echo(f"  t={e.t:7.3f}  {e.kind:14s} ch {e.channel} #{e.number} = {e.value}")
            time.sleep(0.002)
    except KeyboardInterrupt:
        pass
    finally:
        listener.close()
    out = out or Path("runs") / "minilab_map" / time.strftime("%Y%m%d-%H%M%S")
    listener.log.save(out / "events.jsonl")
    summary = summarize_events(listener.log.events)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"-> {out}")


if __name__ == "__main__":
    app()
