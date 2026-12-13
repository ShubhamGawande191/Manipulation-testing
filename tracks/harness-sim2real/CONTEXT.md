---
track: harness-sim2real
status: active
stage: 02_twin-calibration
updated: 2026-12-13
---
# harness-sim2real - one runtime for skills over fake, sim and real backends

One job: the harness, the MuJoCo twin and the sim-to-real path every other track builds on.

## Files
- `HARNESS-SIM2REAL-PLAN.md`: the original work order (milestones, hardware tickets H1-H4).
- `harness-sim2real.md`: design notes and acceptance runs.
- Procedure and status: `docs/DIGITAL-TWIN-RUNBOOK.md`. Code: `src/robot_manipulator/harness/`, `src/robot_manipulator/sim/`.

## Current state
- Reach policy works on the real arm (runbook §10a). Closed-loop twin matching in progress
  (`twin-closed-loop-fix` on the board).
- Open: fingertip -x bias, backlash DR, sag feedforward, smooth motion (`.colony/tasks.yaml`).

## Next
Pick the next open board task for this track and run it through stages 03-05.
