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
