---
track: rig-autoreset
status: waiting
stage: 03_sim-experiment
updated: 2026-12-13
---
# rig-autoreset - pick from the tray, drop into the cylinder, learn on the real arm

One job: a grasp that works on the real arm, with the rig resetting itself so real-robot RL is possible.

## Files
- `REAL-RL-AUTORESET.md`: rig design, post-training studies, results.
- Code: `src/robot_manipulator/rig/`, `src/robot_manipulator/sim/rig.py`,
  `src/robot_manipulator/sim/envs/rig_grasp.py`, `src/robot_manipulator/sim/train_grasp.py`,
  `src/robot_manipulator/sim/post_train.py`; geometry in `config/rig.yaml`.

## Current state (from `docs/LAB-NOTEBOOK.md`, 2026-11-14)
- Incumbent: `runs/rig_grasp/ppo_2M_s0`, 146/200 = 73 % in the twin (steepest pitch).
- Real zero-shot: 2 attempts closed on nothing, fingertip slightly behind the object; the operator saw the
  approach too vertical. Twin pitch-cap study: forcing 70° costs 63 % vs 73 % (paired p = 0.008).
- Candidate trained, not yet evaluated: `runs/rig_grasp/ppo_tilt_ft1M_s0` (fine-tune with pitch-cap DR 60-90°).

## Next
1. Stage 03: paired twin eval of `ppo_tilt_ft1M_s0` vs `ppo_2M_s0` at pitch none / 70 / 60, same seeds.
2. Stage 04 only after the operator says go: real attempts at the chosen tilt.
