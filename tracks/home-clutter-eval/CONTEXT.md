---
track: home-clutter-eval
status: draft
stage: 03_sim-experiment
updated: 2026-12-15
---
# home-clutter-eval - how do SO-101 policies fail in cluttered real homes, and can sim predict it?

One job: policies are trained and tested on clean tabletops; nobody measures them in clutter or in
homes. Build home-like, cluttered scenes (Blender, `tracks/blender-pipeline`) as an *evaluation*
environment, measure how policies degrade, and check that the sim degradation predicts the real one.

## Prior work and its gaps
- **Distracted Robot** (arXiv 2511.22780, Huawei Canada): clutter measure DvFC (feature congestion
  from robot view + top view); 6,000 SIMPLER scenes, 1-12 random YCB distractors with enforced gaps;
  5 VLAs; pi0 success 0.71 -> 0.47; occlusion up to ~20 % causes most of the drop; success flattens
  after ~5 distractors; policies fail on different scenes (CogACT shares ~45 % of successes with pi0).
  Real check: UR5e, pi0 only, 216 scenes, 0-16 distractors. Distractor fine-tuning: +18 % success.
  Gaps: clutter is random tabletop YCB with gaps (no piles, cloth, containers, shelves, home
  background); one policy on real; sim and real compared as binned trends, not scene-by-scene;
  big VLAs on Google/WidowX robots, not low-cost arms or LeRobot policies.
- **Grounding Sim2Real** (2603.22876): distractors gave the largest real drop of all factors.
- **RoboCasa-Shift** (2610.27861), **RoboPRO** (2611.26971), **LIBERO-MOR** (2611.28867): sim-only
  robustness benchmarks (to read before building).
- **RobotDLSS** (2612.14021): raw sim underestimates real-trained policies by ~14 points; reference
  re-rendering cuts it to 3. So for evaluating real-trained policies, rendering fidelity matters
  most (unlike for training, where medium fidelity suffices).

## Questions (ours)
1. How do SO-101 policies (our ACT; LeRobot community SO-101 checkpoints on the HF Hub, trained on
   clean desks; SmolVLA) degrade with *home* clutter: piles, cloth, containers, look-alike objects,
   busy home backgrounds, versus random YCB-style distractors at matched DvFC?
   Hypothesis: home clutter is harder at the same DvFC, because look-alikes and occlusion, not count, drive failure.
2. Does sim predict real *per scene*? Each Blender scene doubles as a layout sheet to rebuild the
   same clutter on the real bench (object list + poses, projected top-view print). Metric: per-scene
   agreement and rank correlation of sim vs real success, sign of the bias (as in RobotDLSS/SIMPLER).
   Hypothesis: raw MuJoCo render underestimates real success; Blender-photoreal + reference
   re-rendering closes most of it.
3. Which failure types (wrong target, collision, grasp miss, freeze) appear in real clutter, and does
   the sim reproduce them (WorldFailBench's failure-reason metric applied to a physics sim)?

## Minimum study
- 3 policies x clutter levels (0, 2, 5, 10 objects; home vs YCB-style) x 10 scenes each, sim n=50
  episodes per scene; real: 12 scenes x 5 trials per policy, rebuilt from layout sheets, operator present.
- Report success with Wilson 95 % intervals, sim-real paired per scene.
