---
track: command-pick-place
status: draft
stage: 03_sim-experiment
updated: 2026-12-24
---
# command-pick-place - "pick this, place it here" for objects the arm has never seen

One job: find which stage of command-driven pick and place fails (choose, localise, grasp, carry, place), and
whether learning (IL, then IL + RL) fixes that stage better than a fair scripted baseline.

## Files
- `BLOG-NOTES.md`: gates, results and mistakes, from the first day.
- `grasp_headroom.py`: paired evaluation of the existing grasp policies against scripted baselines.
- `panel_probe.py`: where the browser panel's simulated transfer works, and what a click on a tall object costs.
- Panel: `src/robot_manipulator/assistant/` (`tracks/embodied-assistant`); grasp: `tracks/rig-autoreset`.

## Current state (sim only, n = 200, 2026-12-24)
- Learned grasp `runs/rig_grasp/ppo_2M_s0` (desktop): 73 % [66-79] on seen shapes, 30 % [24-37] on unseen ones.
- Fair scripted baseline `servo` in `grasp_headroom.py`: 42 % [36-49] / 12 % [8-17]. The older 22 % script aimed wrong.
- `ppo_tilt_ft1M_s0` failed its gate; dropped.

## Black cube on the open table (active, sim only, 2026-12-24)
- `src/robot_manipulator/sim/envs/cube_place.py` (twin, observation, script), `src/robot_manipulator/sim/train_cube.py` (`uv run sim-cube`: demos,
  dagger, ppo, paired eval), `src/robot_manipulator/vision/cube.py` (finds the cube in one photo), `src/robot_manipulator/rig/cube.py` (one attempt, twin or real arm).
- Look without moving: `uv run rig cube --place 0.25,0.05`. Live: add `--live`; it needs stages 01-03 passed and ENABLE.
- Results and gates: `BLOG-NOTES.md`, from "2026-12-24: one black cube".

## Next
0. On the desktop: `rig cube` without `--live` (does the real camera find the cube, how far off?), then read the real jaw
   angle while it holds the 24 mm cube (twin: -0.59) before any live policy.
1. Scene decided by the user 2026-12-24: open table, black cube first. Held-out objects for later still open.
2. Explain why `servo` with exact detection lifts a cube only 22/42 while the panel places one 99 % of the time.
3. Build the benchmark and the oracle ladder.
