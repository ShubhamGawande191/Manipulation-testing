---
track: so101-r2s2r
status: draft
stage: 03_sim-experiment
updated: 2026-12-15
---
# so101-r2s2r - the SO-101 end-to-end real-to-sim-to-real pipeline

> Hypothesis from the literature (expert + spatial DR over asset count): `docs/LITERATURE-SIM2REAL.md` section 4.

One job: rebuild the InSpatio-R2S2R loop (arXiv 2612.21930, github.com/inspatio/InSpatio-R2S2R, 4a076bb)
for one SO-101 + PincOpen workcell: real bench -> checked twin -> simulated demos in MuJoCo, Newton
and SuperDex -> policy -> the real arm, with zero real task demos. Agentic curation
(`tracks/agentic-curation`) is one stage of it, not the whole.

## Pipeline (their M1-M4, our parts)

| stage | R2S2R | ours | status |
|---|---|---|---|
| M1 real2sim: workcell | calibrated PiPER cell, head cam 0.39 px, wrist 6 mm | SO-101 twin: ChArUco intrinsics/extrinsics, tip accuracy 4.7 mm (n=19), actuator fit (`digital-twin` skill) | have |
| M1 real2sim: objects | 1,218 USD objects (Topos, unreleased), measured mass/size/friction | R2S2R objects (CC-BY-4.0): 338 fit the SO-101 (min side <= 55 mm, <= 250 g; 827 MB); SimReady lists (ALLSIDES scanned 150, rigyd manipulation 42, nvidia 2,748); USD -> MJCF / Newton conversion; Blender (`tracks/blender-pipeline`) | to build |
| gate: assets/worlds | collision p95 <= 2 mm, drop, grasp hold, settle drift | `simready-validate` (Robotics-Prop profile, has a MuJoCo capability) + R2S2R-style drop/settle checks in our twin | to test |
| M2 data engine | Isaac Sim, privileged expert, DR, 4,400 demos, LeRobot v2.1 | privileged expert in MuJoCo (CPU, parallel), Newton (GPU), SuperDex; DR (layout, physics, appearance); LeRobot 0.7 | to build |
| M3 policies | pi0.5 fine-tune, INTACT, code-as-policies | ACT / diffusion (LeRobot), SmolVLA or pi0.5 on Colab G4; code-as-policies with their harness; agentic curation to close the expert-policy gap | to build |
| M4 deploy | dual PiPER, supervised | SO-101 through the harness (`so101-robot-motion`), operator present | have the runtime |

Hardware limits: Isaac Sim does not fit the 6 GB laptop GPU, so the data engine is MuJoCo/Newton/SuperDex,
not Isaac; R2S2R assets are USD with some Isaac-only materials (OmniGlass on 3 of the 338).
The R2S2R dataset's `lerobot` folder holds no episodes yet (2026-12-15): demos must be generated.

## Asset gate findings (2026-12-15)
- 20 SO-101-sized R2S2R objects (7 paper-train + 13 others), hash-checked, in `/data/datasets/r2s2r`.
- `simready-validate` 2026.10.0, Robotics-Prop v5.0.0: 0/20 pass. All 20 pass the rigid-body (PhysX)
  and core checks; every blocking failure is catalogue bookkeeping (relative `./` texture paths,
  thumbnail, metadata, forward axis, semantic labels, normals/extents). MuJoCo/Newton collider APIs
  are optional and absent on all 20. So the validator does not test physical fitness: our own
  drop/settle/grasp gate is still needed. Install note: `usd-core` comes only with
  `simready-validate[usd]`, though the guide says it is pulled in.
- Blender import: 12/20 render textured; 8/20 use Isaac MDL-only materials (render black outside Isaac).

## Review of R2S2R itself

## Claims (their Table 3-5, real robot, dual-arm AgileX PiPER, single-object pick into a basket)
- pi0.5 fine-tuned on 4,400 Isaac-Sim demos of 22 objects, zero real task demos: 92.0 % ID (88 trials),
  88.6 % lighting shift (44), 80.0 % held-out objects (40).
- Code-as-Policies written by a coding agent in MuJoCo, no training: 81.8 % ID.
- Sim vs teleop data, 6 objects: 58/60 vs 59/60 ID: **no difference shown**, not "sim beats teleop".
- Ablations: physics + appearance randomisation 40.9 -> 88.6 % under lighting shift; refined expert
  47.5 -> 80.0 % held-out objects (largest effects; single runs, one seed each).

## What is believable / what is not shown
- Wilson 95 % intervals: 81/88 -> [84, 96] %; 32/40 -> [65, 90] %. Real but wide; one training seed.
- "Zero real demonstrations" means zero *task* demos: pi0.5 is pretrained on large real data.
- Not released: Topos (generated the 1,218 assets); generative backends. Object real2sim in the
  release is measured dimensions + image-model design + Blender modelling + gated QC, not scanning.
- Needs Isaac Sim 6.2 + Isaac Lab 3.0 for data (8 x RTX PRO 5000: 1,200 demos in ~45 min);
  pi0.5 3.3 B fine-tune at batch 400. Neither fits our 6 GB laptop GPU; Colab G4 (96 GB) could do
  the fine-tune.
- Their own limits: one task, one workcell, contact/friction not identified, no runtime safety.

## Tested here
- Desktop code-policy harness (MuJoCo, CPU): installs and runs; their 6-DoF reference policy passes
  stage1 2/2 and dev 4/4 (nominal + sim2real-perturbed). The reference policy is hand-written, not
  agent-written; 4 episodes say only that the harness works.

## Candidate keep (to test before keeping)
- The **gate pattern**: asset, world, trajectory and dataset checks before anything is trained
  (collision p95 <= 2 mm, drop stability, settle drift, expert collection criteria). Maps onto our
  twin checks; cheap to adopt.
- The code-policy harness (contract + staged dev/sealed evaluation) for an SO-101 pick task in our
  MuJoCo twin, with Claude writing the policy.

## Deployment checks to adopt from the paper (before any real trial)
Control period identical in data and deployment; initial gripper opening identical to sim start;
async chunk execution with overlap blending; velocity-headroom probe; staged release (shadow ->
reduced speed -> normal). See `docs/LITERATURE-SIM2REAL.md` section 5.

## Next
1. Asset path: 20 SO-101-graspable R2S2R objects -> `simready-validate` -> USD to MJCF -> drop/settle gate
   in the twin. Count how many survive, and why the rest fail.
2. Privileged pick-into-bin expert in MuJoCo on those objects; success over 200 seeded layouts.
3. 200-1,000 demos with DR -> ACT -> sim eval (paired seeds) -> agentic curation loop.
4. Same scenes in Newton and SuperDex (robustness across simulators), then real trials with the operator.
