---
track: nedo-solver
status: draft
stage: 03_sim-experiment
updated: 2026-12-15
---
# nedo-solver - is NeDO a faster deformable solver than VBD for our cloth / soft scenes

One job: decide whether newton-neural's NeDO (open PR newton-physics/newton-neural#8) earns a place in
our Newton pipeline for deformables (cloth, soft bodies) used in data generation.

## Claim under test
- PR #8: `SolverNeDO` is `SolverVBD` with each iteration's per-colour Gauss-Seidel block solves
  replaced by one force pass + one network pass (`NeDODeformable`, `NeDORigid`; rigid is marked
  experimental, "performance not guaranteed"). The PR itself makes no speed number; the user's
  expectation is "fast neural solver".
- Keep if: on our GPU (RTX 3060 laptop 6 GB) NeDO reaches the same accuracy as VBD (final particle
  RMS error vs VBD at 200 iterations) in less step time, paired on the same scene, n >= 20 timed
  blocks, intervals not overlapping; and it runs a scene we care about (cloth/towel on a table,
  later grasped by the SO-101 twin).
- Remove if: no speed gain at equal error, or it only works on the shipped scenes.

## Files
- `bench_nedo.py`: NeDO vs SolverVBD timing + accuracy sweep (runs in the review venv).
- External: `/data/tools/review/newton-neural` (branch `pr-nedo`, a0099d8), venv `/data/tools/review/nn-venv`
  (torch 2.15 cu132, warp 1.19, newton 1.8).

## Current state
- Verdict pending (see `verdict.md`): VBD faster without contact; NeDO ~1.5-2x faster with contact,
  noisy metric; 7/9 of their examples pass on our GPU.

## Next
1. Contact scene, 10 perturbed starts, penetration / settle / energy metrics (see verdict.md).
