# Literature: visual sim-to-real, augmentation, world-model evaluation (read 2026-12-15)

What others already measured, where their evidence is weak, and the question each leaves open for
us. Our tracks test only that open question. Read in full: RobotDLSS (body + appendix B, D, E),
Grounding Sim2Real (report), Memorize-Adapt-Ignore (body + limits), WorldFailBench (abstract, RQ1, conclusion).

## 1. Photoreal re-rendering of sim data (tracks/blender-pipeline)

**RobotDLSS** (arXiv 2612.14021, AI2, Dec 2026; code + weights released: github.com/allenai/RobotDLSS,
includes a MuJoCo dataset re-render workflow). One-step diffusion renderer: sim RGB (+ depth, ids,
poses) + 1-8 real reference photos -> pixel-aligned photoreal frames.
- Claim: DP real success 17 % (ray-traced) / 44 % (RT + texture swap) -> 61 %; pi0.5 36 / 65 -> 80 %;
  sim success equal across variants. Real-to-sim eval bias -11.2 -> -3.4 points (37 pairs, SIMPLER).
- Evidence quality: 30 real runs per setting for pick-place, fewer for others (flip 4 directions x 4);
  one training seed per arm; no intervals on Table 3. The eval MAE barely improves (12.5 -> 9.5) and
  RobotDLSS is closer on only 17/37 pairs: the bias fix is mostly removing a one-sided offset.
- Their own ablation answers part of our question: references carry the appearance (no references
  -13.7 dB; wrong-scene references worse than none), and sim-only training pairs lose realism.
- Gap: needs an H100 (12 FPS at 448x256); not shown on a low-cost arm or with home-scale variety;
  no comparison against a cheap baseline of real-background compositing + augmentation.

**Grounding Sim2Real with VLAs** (arXiv 2603.22876, CUHK-SZ; OpenVLA-OFT, RoboTwin, Piper, >10k real trials).
- Spatial randomisation (camera pose, table height) gives the largest gains; appearance (background,
  lighting) helps only on top. Frame-wise randomisation beats episode-wise (BG up to +13 points).
- Photoreal rendering helps, with diminishing returns past "medium" ray tracing. Physics realism
  helps less than visual. RL fine-tuning in clean sim: 5.6 -> 33.4 % real.
- Weakness: one policy family (7B VLA), randomised factors added one at a time without a factorial
  design, so interactions are inferred; real lighting variation had the smallest effect, which may be
  a property of their lab.

**Our hypothesis (replaces "build a Blender photoreal renderer")**: for a low-cost arm with a fixed
camera, most of the visual gap is background + camera geometry, not material realism. Prediction:
RobotDLSS-style reference re-rendering of MuJoCo frames, or even compositing the real empty-bench
photo behind the robot/object render, captures most of the gain of path tracing. Test: offline first
(policy action error on real frames, no arm), paired seeds. Blender stays only as a mid-fidelity arm
(Cycles "medium") and for demo videos. Egocentric video enters as the *reference photos*, which is
exactly RobotDLSS's input, so the user's idea is the method; what is open is whether a few headset /
phone frames suffice as references, and whether it runs on a 6 GB GPU or needs Colab.

## 2. Which augmentations help (tracks/augment-ablation)

**Memorize, Adapt, Ignore** (arXiv 2609.38401, UBC). Representation-kernel diagnostics show whether a
policy memorises, adapts to or ignores a factor; ACT hardware check: lightness DR (brightness /
contrast / gamma) raises success 1/10 -> 8/10 bright, 1/10 -> 6/10 dark.
- Weakness (theirs): single runs, 10 trials per condition, "consistency check, not statistical validation".
- Useful method: factor probes + kernel SNR measure invariance without real trials or retraining.

Combined with Grounding Sim2Real (lighting is a small effect, spatial jitter large; frame-wise > episode-wise):
**Our hypothesis**: of the image ops in our preset, the affine/shift jitter (spatial) and photometric
lightness do the work; sensor ops (noise, JPEG, blur, dropout) are near-neutral for a fixed USB
camera. Test cheaply: train 3 arms (none / spatial+lightness / full), 3 seeds, and measure
invariance with factor probes on real frames (kernel SNR as in Memorize-Adapt-Ignore) before any
real trial; leave-one-out only if the 3-arm result is ambiguous.

## 3. World models for evaluation / failure generation (tracks/world-model)

Many papers in 2026 (SC3-Eval 2606.18610, WorldArena, RoboWorld 2607.01060, ProWorld 2610.15294,
GigaWorld-1 2607.02642, WorldSimProbe 2608.09298, "Do robotic world models follow actions?" 2608.24885).
**WorldFailBench** (arXiv 2610.33565) tests the part we care about:
- Best success-rate correlation across 7 world models: Pearson 0.597 (repeat-run ceiling 0.942);
  failure-stage agreement much lower; generated rollouts understate how scene changes cause failure.
- Weakness: 5 policies per correlation (a Pearson r on n=5 has a 95 % interval roughly -0.6 to 0.97).
- Reading: world models today rank policies weakly and do not reproduce *where* policies fail, which
  is what failure-data generation needs.

**Our hypothesis**: for one fixed bench, a physics twin + reference re-rendering (section 1) is a
better failure generator than a learned video world model: RobotDLSS cut the sim-vs-real bias to 3.4
points, while the best world model's success correlation is 0.6. A tinyworlds-scale model is not
worth training for evaluation. Open question worth our time: does the twin reproduce *which* failure
types the real SO-101 shows (WorldFailBench's failure-reason metric applied to a physics sim)?

## 4. End-to-end pipeline (tracks/so101-r2s2r)

R2S2R: sim demos = teleop demos (58/60 vs 59/60); gains came from DR and the expert. Grounding
Sim2Real: spatial DR + RL fine-tuning dominate. **Hypothesis**: on the SO-101, expert quality and
spatial DR matter more than asset count; 20 good objects with a strong expert beat 300 with a weak one.

## 5. InSpatio-R2S2R paper, read in full (arXiv 2612.21930, 2026-12-14), from a deployment view

Setup: dual AgileX PiPER, 3 RealSense cameras, single-object pick into a basket, 22 training
objects, 4,400 sim demos (Isaac Sim), pi0.5 (3.3B, pretrained), INTACT (18M, from scratch), and a
coding-agent controller in MuJoCo. Intervals below are ours (Wilson 95 %); the paper gives none and
uses one training seed per arm.

| result | trials | interval |
|---|---|---|
| pi0.5 ID, full DR | 81/88 | [84, 96] |
| pi0.5 ID, layout-only DR | 50/88 | [46, 67] |
| pi0.5 lighting shift (disco ball), full DR | 39/44 | [76, 95] |
| pi0.5 lighting shift, layout-only DR | 18/44 | [28, 56] |
| INTACT lighting shift, full DR (same sim data) | 19/44 | [30, 58] |
| pi0.5 on 6 objects, sim 1,200 vs teleop 180 | 58/60 vs 59/60 | [89, 99] vs [91, 100] |

Their DR (Table 8): 30 % clean / 70 % randomised episodes; tabletop 161 and walls 116 Poly Haven PBR
materials; five lighting presets (one with random RGB lights) in 80 %, strong one-sided light in 20 %;
sensor only +-0.3 EV, per-channel gain 1 +- 0.035, noise sigma 1.25; camera intrinsics/extrinsics
not randomised; physics: mass x0.8-1.25, friction x0.7-1.4, restitution 0-0.15.

What the evidence does and does not show:
- The lighting gain (18/44 -> 39/44) comes from adding physics *and* appearance randomisation
  together, so lighting DR is not isolated; ID also rose (50/88 -> 81/88), so part of it is a
  general gain.
- The same sim data with the same DR gives INTACT (small, trained from scratch, plus Fourier
  amplitude mixing, colour jitter and view masking) only 19/44 under the lighting shift. The robust
  one is the large pretrained model. Rendered DR alone did not make a small policy lighting-robust.
  The authors say pretraining, size and architecture are confounded.
- One lighting shift (rotating disco ball, room lights on/off), 44 trials. Not daylight, lamps,
  shadows from people, or reflections.
- Sim vs teleop: a tie, at the ceiling (~97 %), on 6 objects; not powered to show a difference.
- Their own limitation: dense clutter, contact-rich skills and other robots are not tested.
- Most valuable for deployment: four execution details broke transfer and are now pre-start checks:
  one control period from data to deployment, the initial gripper opening (sim start 100 mm must
  match the real one), the chunk scheduler (async with linear overlap blending removed
  chunk-boundary oscillation), and a velocity-headroom probe before motion. Also staged release:
  shadow validation -> reduced speed (0.3 rad/s) -> normal.

Our hypotheses (deployment on the SO-101):
- H1 (lighting): for small policies we can run on the SO-101 (ACT, diffusion), lighting robustness
  depends on the visual encoder's pretraining more than on rendered lighting DR. Test: ACT with a
  frozen pretrained encoder (e.g. DINOv2/SigLIP) vs a ResNet trained from scratch, both on the same
  relit Blender data, plus SmolVLA; real lighting shifts at the bench (lamp left/right, warm/cool,
  daylight, dark room), paired layouts, >= 40 trials per arm.
- H2 (clutter): R2S2R-style single-object policies degrade sharply with home clutter (their stated
  untested limit). Measured in `tracks/home-clutter-eval`.
- H3 (execution): the four execution details transfer to the SO-101 harness; check that our
  LeRobot deployment matches control period, initial gripper opening and chunk scheduling before
  blaming the sim.

## 6. Long-tail, out-of-place objects and failure-seeking scenes (2026-12-15)
- **MolmoSpaces-CommonSense** (arXiv 2610.41377, UW/Ai2): pi0.5, MolmoAct2 and DreamZero, zero-shot
  in MuJoCo. Success falls by more than half as distractors near the target increase; the main
  failure is acting on the wrong object; architectures fail on the *same* episodes (chi^2 = 264,
  p < 1e-55), so they blame the shared fine-tuning data (DROID: only about 18 % of episodes have
  4+ objects near the target, 95 % CI given). Critique: distractors are other household objects
  in their usual setting, so clutter *count* and occlusion are tested, not out-of-context objects;
  zero-shot only, no training on the cluttered scenes; DROID setup, not a small arm.
- **FATE-VLA** (arXiv 2606.02307): a random-forest surrogate plus adaptive random testing finds
  failures far faster than random sampling (GR00T-N1.6: 65 % vs 36 % failure rate among tested
  scenes, 10 runs x 200 scenes). Critique: only the pose of one object out of 7 is searched, in
  SimplerEnv; no distractors, lighting or novel objects; it finds failures, it does not fix them.
- **Gap we can test cheaply:** neither separates *how many* objects are near the target from
  *what* they are. Our question: does a small policy trained on clean or in-context clutter fail
  more when the same footprint near the target is taken by an out-of-place object (sock, phone,
  napkin, plastic bag) than by an ordinary kitchen object? Design: paired scenes (same seed,
  layout and settled poses), swap only the class; success with n and 95 % CI, McNemar on pairs.
  Strongest alternative: novelty is not the cause, and size, height, colour contrast or occlusion
  of the target explain it; matched footprints and recording occlusion control for that.
  Then a FATE-style surrogate over (class, mode, distance, occlusion) aims the search.
