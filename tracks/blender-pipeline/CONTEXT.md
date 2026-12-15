---
track: blender-pipeline
status: draft
stage: 03_sim-experiment
updated: 2026-12-15
---
# blender-pipeline - Blender as the scene source for MuJoCo, Newton and SuperDex (home scenes)

> RobotDLSS (code + weights, MuJoCo re-render workflow) is the method to beat; see `docs/LITERATURE-SIM2REAL.md` section 1 for the revised hypothesis.

One job: render recorded sim episodes (MuJoCo / Newton / SuperDex states, fixed actions) photoreal
in Blender Cycles, and find out whether this narrows the visual sim-to-real gap more than plain
image augmentation does. Second use: demo videos. Other Blender uses (asset repair, collision
shapes, USD conversion, deformable authoring) are side tools, kept only if a pipeline stage needs them.

## Direction (user, 2026-12-15): build home scenes in Blender, not only re-render
Blender is the single authoring tool for realistic home scenes (open assets, procedural tools,
animation); scenes export to all three simulators (MuJoCo, Newton via MJCF/USD, SuperDex via Unreal).
No Isaac renderer.

### Prior work (read before building)
- **Infinigen Indoors** (princeton-vl/infinigen, BSD-3, 7.6k stars, active Dec 2026): procedural
  homes in Blender. Exporters: articulated assets to MJCF/URDF/USD (`spawn_sim_ready_asset.sh`: door,
  dishwasher, fridge, toaster, lamp); whole scenes to USD (static, tested in Isaac only, physics from
  `solve_state.json`); new indoor_robotics MJCF example in their repo (USD scene -> MJCF). Open issues: Blender
  5.2 support (#510), exported USD looks worse than the Blender render (#475, #445).
- **SceneSmith** (arXiv 2602.09153, MIT/TRI): agentic (VLM designer/critic) house scenes, 71 objects
  per room, 1.2 % collisions, 95.6 % static stability after Drake settling; generated assets
  (text->image->SAM3D), ArtVIP articulated library. Weakness: realism judged by humans; its policy-
  evaluation demo separates 16 % vs 12 % success with no n or interval; no evidence that training in
  these scenes helps a real robot.
- **Grounding Sim2Real** (2603.22876): in real tests, distractors caused the largest drop; background
  randomisation helps on top of spatial randomisation.
- Others to check before building: BlenderProc (GPL-3, image generation), Holodeck/ProcTHOR (AI2-THOR),
  Physicl Scenes (6,499 artist scenes, 2611.33137; Physicl also in the SimReady lists), HomeWorld, RoboHome.

### Asset quality (user, 2026-12-15)
Procedural assets (Infinigen, ProcTHOR) look procedural, and Infinigen's exports look worse than
its own renders (#475, #445). Use Infinigen at most for room layout; objects and materials come
from photoscanned sources: Poly Haven (CC0 HDRIs, PBR scans, models; R2S2R used 277 of its
textures), R2S2R objects (CC-BY), SimReady lists (ALLSIDES scanned objects). Clutter is the target:
it is cheap to build both in Blender and on the real bench.

### Open question for us (not answered by the above)
For a tabletop SO-101, home scenes matter as the *distribution of backgrounds, clutter and
distractors* around the workspace. Nobody has shown that procedurally generated home scenes improve
real-home success of a low-cost arm policy over cheap background/distractor randomisation.
Hypothesis: home-scene diversity beats texture randomisation on the distractor and background shifts
of real homes, not on lighting. Second, engineering question: can one Blender scene export to MuJoCo,
Newton and Unreal with the same geometry, collision and physics (consistency across the three sims)?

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

## Infinigen trial (2026-12-15)
`generate_indoors --task coarse` (fast_solve, singleroom, restricted to Kitchen), seed 0: 18 min CPU,
94 MB `.blend`, 132 objects, 2 cameras. The camera view shows only the room shell: pink walls, a
window with blinds, a doorway, a bare floor. It has no counters or appliances, because the coarse
task does not add furniture or fine geometry (the `populate` and fine tasks do that, at more
CPU hours). It is not usable as a kitchen yet. Keep it only as a source of room shells; tabletop
realism comes from photoscanned objects and textures (`scene/`).
