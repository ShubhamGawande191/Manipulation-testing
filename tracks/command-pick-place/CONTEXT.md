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

## Next
1. User decides scene and held-out objects (`BLOG-NOTES.md`, benchmark proposal). No training before that.
2. Explain why `servo` with exact detection lifts a cube only 22/42 while the panel places one 99 % of the time.
3. Build the benchmark and the oracle ladder.
