---
track: augment-ablation
status: draft
stage: 03_sim-experiment
updated: 2026-12-15
---
# augment-ablation - which image augmentations help a policy, which do not

> Revised design after the literature (3 arms + factor probes first): `docs/LITERATURE-SIM2REAL.md` section 2.

One job: measure each augmentation in `config/augment/lerobot_robot.json` and
`src/robot_manipulator/vision/augment.py` (Gaussian noise, motion blur, patch brightness, random
shadow, coarse dropout, gamma, colour temperature, JPEG, and the rest) by its effect on policy
success, and drop the ones that do not help. Today all are on, none measured.

## What R2S2R did for lighting (read in their code, 2026-12-15)
Their lighting robustness (lighting-shift success 88.6 % real) comes from 3D scene relighting in the
renderer, not 2D augmentation (their workcell_sh scene_cfg.py and
mdp/appearance.py, InSpatio-R2S2R 4a076bb):
- built-in lights replaced by four: environment, key (distant), left and right side lights;
  presets original / neutral / warm_left / cool_right (weights 5/13/6/6), colour temperatures
  4,600-8,200 K, per-light gain x0.94-1.06 and +-100 K jitter;
- strong light in 20 % of looks: one side x3-4.5 brighter and warm (3,200-4,100 K), the other
  x0.25-0.45 and cool (7,200-8,400 K), moved close (hard directional shadows);
- random RGB per light in 15 % of looks;
- textures: tabletop from 161 Poly Haven PBR scans (random scale/rotation/offset), walls from 116,
  basket material changed in 65 %; 30 % of episodes keep the calibrated look, 70 % randomised.
- camera: extrinsic jitter per reset (head fixed in world, wrist offsets model hand-eye error);
  intrinsics jitter could not be applied in Isaac 6.2 (their note).
Implication: geometry-consistent shadows and highlights need 3D relighting (Blender); our 2D ops
(polygon shadows, light patches) are an approximation. New arm for the study: 3D relighting in
Blender vs 2D lighting ops vs both, evaluated on real lighting changes at the bench (lamp left /
right, warm / cool bulb, window daylight), paired.

## Design
- Policy: ACT on one task (twin pick, then real), fixed demos, fixed seeds.
- Arms: none / full preset / full minus one (leave-one-out, ~15 arms) / single op only for the top
  few. Same demos, same training seeds (3 per arm), same eval episodes.
- Eval: sim episodes with real-like shifts (lighting, shadows, camera noise) + offline action error on
  held-out real frames from the bench cameras; real-arm trials only for the final 2-3 arms
  (operator present).
- Report per arm: success with n and Wilson 95 % interval, paired difference vs full preset.
  An op is kept if removing it lowers success (interval excludes zero) or it is cheap and neutral
  on the realistic shifts it targets; removed if it hurts or does nothing.
- Cost: ~15 arms x 3 seeds of ACT -> Colab G4, one run at a time.

## Links
- Blender re-render (`tracks/blender-pipeline`) is a competing arm: photoreal renders vs augmentation.
