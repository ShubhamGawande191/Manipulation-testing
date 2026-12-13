---
track: multi-sim
status: active
stage: 03_sim-experiment
updated: 2026-12-13
---
# multi-sim - train, generate data and evaluate across several simulators

One job: make RL and IL policies robust by never trusting one simulator: train and generate data in
more than one engine, evaluate every policy in all of them, and treat the cross-simulator spread as
a warning sign before the real arm.

## Engines and their role

| Engine | Where | Strength here | Role |
|---|---|---|---|
| MuJoCo 4.0.1 (CPU) | repo `.venv` | our calibrated twin, actuator fit, all current tools | reference twin; eval of record |
| MuJoCo Warp / Playground 1.0.1 | repo `.venv` (`sim` extra) | ~57k steps/s on the 3060, SO101 tasks | massively parallel RL |
| Newton 1.9 | `~/tools/newton` (own env, MuJoCo 4.1) | GPU, several solvers (MuJoCo-Warp, VBD, XPBD, MPM) | second physics for RL + eval; deformables later |
| SuperDex 1.1 | `~/tools/project_superdex` (own env) | contact-first solver, soft contact, tactile | contact-rich eval (grasp, insertion, key press) |

Versions differ on purpose (separate envs), so a cross-engine number always states both versions.

## Plan
1. **Same task, every engine.** Port the rig grasp and MiniLab press: SO-101 from our MJCF (Newton,
   MuJoCo) and URDF (SuperDex; the PincOpen linkage must become constraints, not 4 free DOFs).
   Check: identical joint trajectories under the same commands to < 1 mm tip before contacts.
2. **Cross-engine eval matrix.** Each policy x each engine, same seeds/starts, n >= 200, paired.
   Report the spread; a policy that only works in its training engine is not promoted to the arm.
3. **Train across engines.** RL: alternate or mix engines as domain randomisation of physics.
   IL: scripted expert generates demos in each engine (LeRobot v3 datasets), then mixed training.
4. **Visual sim2real.** Sim renders + `config/augment/lerobot_robot.json` (LeRobot GPU transforms)
   for LeRobot policies; `src/robot_manipulator/vision/augment.py` (polygon shadows, glare, vignette, defocus, sensor
   noise) for our own pipelines and offline augmentation. Later candidate: generative re-rendering
   of sim videos (DemoFoundry-style, arXiv 2611.34671) once the cheaper augmentations are measured.
5. **Predictor.** Does cross-engine spread predict the real success rate? Needs >= 3 policies with
   real results; until then it is a hypothesis.

## Current state
- Newton: SO-101 loads, 1000 steps match MuJoCo to 1e-4 rad (CPU). GPU waits for the reboot.
- SuperDex: our URDF loads (10 DOFs, linkage free). Native bot not built yet.
- Augmentations: both paths in place and tested; no policy trained with them yet.

## Next
1. After reboot: Newton GPU smoke + the step-1 trajectory check (board `newton-so101`).
2. SuperDex native SO-101 bot (board `superdex-so101`).
