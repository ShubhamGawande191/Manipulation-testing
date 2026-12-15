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
