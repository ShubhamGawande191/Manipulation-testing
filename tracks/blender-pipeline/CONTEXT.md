---
track: blender-pipeline
status: draft
stage: 03_sim-experiment
updated: 2026-12-15
---
# blender-pipeline - photoreal re-renders of sim episodes, tuned with egocentric video

> RobotDLSS (code + weights, MuJoCo re-render workflow) is the method to beat; see `docs/LITERATURE-SIM2REAL.md` section 1 for the revised hypothesis.

One job: render recorded sim episodes (MuJoCo / Newton / SuperDex states, fixed actions) photoreal
in Blender Cycles, and find out whether this narrows the visual sim-to-real gap more than plain
image augmentation does. Second use: demo videos. Other Blender uses (asset repair, collision
shapes, USD conversion, deformable authoring) are side tools, kept only if a pipeline stage needs them.

## Claim and keep criterion
- Claim: a policy trained on Blender re-renders of sim demos succeeds more often on the real bench
  (or on held-out real frames, before any live run) than the same policy trained on MuJoCo renders
  + the augmentation preset.
- Keep if, paired on the same demos and seeds: real-frame action error (offline) or real success
  improves with a 95 % interval excluding zero, at a render cost we can afford (< 2 s/frame/camera
  on the 3060, or Colab). Remove otherwise.

## Pipeline
1. Episode recorder: per step, body poses (arm links, gripper, objects) + camera intrinsics/extrinsics
   from the twin (ChArUco calibrated) -> npz.
2. Blender scene: SO-101 meshes from our MJCF, R2S2R/SimReady objects (USD import), table/bench;
   lights and HDRI. Keyframe poses per step, render both cameras (Cycles OptiX, denoised).
3. Egocentric video to improve the renders (the part to test):
   - lighting: recover an environment map / light directions from head- or wrist-camera frames of the
     real bench (Quest passthrough not used for display; camera or Quest tracking only);
   - materials and textures: project real frames onto the table/bench meshes using the known camera
     poses (texture baking), so the background matches the real room;
   - camera model: real exposure, white balance, noise, blur and JPEG measured from the videos,
     applied as post-process (links to the augmentation study below);
   - measure the gap each step closes: real vs re-render on matched poses (LPIPS / FID on crops,
     and a frozen policy encoder's feature distance).
4. Train ACT / diffusion on re-rendered demos; compare against MuJoCo-render demos (paired).

## Status (2026-12-15)
- Blender 5.3.1 in `/data/tools/blender/` (sha256 verified). Headless `blender -b -P` works; Cycles
  OptiX on the RTX 3060: 640x480, 64 samples + denoise, ~2 s/frame.
- R2S2R USD import: 20 objects downloaded (hash-checked, `/data/datasets/r2s2r`). 12 render with
  textures; 8 have Isaac MDL-only materials and render black -> need an MDL -> Principled conversion
  (read base colour texture from the MDL shader inputs) or are skipped.

## Next
1. SO-101 + table + 3 objects scene from one recorded twin episode; render both cameras; side by side
   with a real frame from the same pose.
2. Gap metric baseline: real vs MuJoCo render vs Blender render vs Blender + real-texture projection.
