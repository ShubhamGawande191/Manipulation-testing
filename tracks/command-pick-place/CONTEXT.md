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

## Next
1. Agree the command format and the benchmark with the user (draft in `BLOG-NOTES.md`). No training before that.
