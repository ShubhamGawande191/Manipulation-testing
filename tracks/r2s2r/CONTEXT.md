---
track: r2s2r
status: draft
stage: 03_sim-experiment
updated: 2026-12-15
---
# r2s2r - what of InSpatio-R2S2R (real-to-sim-to-real) is usable for the SO-101 lab

One job: separate what InSpatio-R2S2R (arXiv 2612.21930, github.com/inspatio/InSpatio-R2S2R, 4a076bb)
shows from what it claims, and test the parts that run on our hardware.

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

## Next
1. Port one gate (settle / drop stability) to our MuJoCo twin assets; does it catch a real defect?
2. SO-101 task contract for their harness (5-DoF + gripper, RGB only: their perception assumes RGB-D).
