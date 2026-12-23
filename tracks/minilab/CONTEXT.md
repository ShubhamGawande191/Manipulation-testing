---
track: minilab
status: active
stage: 03_sim-experiment
updated: 2026-12-23
---
# minilab - the arm plays an Arturia MiniLab 3, scored by MIDI

One job: get the SO-101 to press keys, move faders and turn encoders on the MiniLab 3, with MIDI as the
automatic ground-truth score.

## Files
- `PLAN.md`: the locked project plan (phases, task suite v0, claim rules).
- `KICKOFF.md`: the session brief for the MiniLab sim work (MuJoCo 4 + Playground).
- Code: `src/robot_manipulator/sim/` (`minilab*.py`), `src/robot_manipulator/io/midi.py`,
  `src/robot_manipulator/eval/scorer.py`; geometry in `config/minilab.yaml`.

## Current state
- Twin: keys, faders and encoders emit `MidiEvent`s scored by the MIDI scorer. Every keyboard number is a
  draft while `measured: false` in `config/minilab.yaml`; do not quote sim results as predictions.
- Waiting on the operator: caliper geometry, press force, MIDI sweep, pose capture (`.colony/tasks.yaml`, `minilab-*`).

- Songs: Jingle Bells and the remix On-Call (`config/songs/`). On-Call is clean at 120 bpm and 1 rad/s in the
  twin; `spacing_study.py` and `issues/002-silent-neighbours.md` say why its sounds sit on neighbouring keys.

## Next
1. Measurements into `config/minilab.yaml`, rerun `uv run minilab-sim suite` (stage 03).
2. Scripted key press on the real arm, dry run then live, MIDI-scored (stage 04).
