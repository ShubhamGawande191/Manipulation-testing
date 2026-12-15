# Realistic kitchen scenes for the SO-101, seen from the robot's cameras

`uv run python dump_arm.py src/robot_manipulator/sim/assets/so101/scene_bench.xml arm.json` exports
the posed arm, rig boxes and both robot cameras from the MuJoCo twin; `kitchen_counter.py` builds
the scene around it (see the sections below). The first draft, a random tabletop generator with
four lighting looks (`build_scene.py`, `lookcheck.py`), was removed in the 2026-12-15 prune: too
few objects, too close to the robot, and its warm/cool looks changed the image by only 1.6 to 2.3
grey levels (strong side light: 8 to 11). It is in git history before that commit.

## Status (2026-12-15) and task board
Tasks are tracked on the GitHub project board
https://github.com/users/ShubhamGawande191/projects/10 (done / in progress / to do).

| version | what it added | image |
|---|---|---|
| v1 | hand-authored kitchen counter, window sun + lamp | `kitchen_v1_ego.jpg` |
| v2 | robot cameras with calibrated lens distortion, wear and dirt | `kitchen_v2_*.jpg` |
| v3 | long-tail objects, MuJoCo settle, cables lying on surfaces | `kitchen_v3_longtail_*.jpg` |
| v4 | paired in-context controls, occlusion metrics, per-seed layout and lighting | `batch_pairs_s3-s8.jpg` |

## Kitchen counter v1 (`kitchen_counter.py`)
One hand-authored counter: closed room, window with sun and sky, tiled backsplash, cabinets, a
stove, and about 25 real-scale props (Poly Haven + R2S2R) grouped the way a counter is used.
Two views: egocentric phone height (`kitchen_v1_ego.jpg`) and robot overview. 256 spp, about
1 min per view on the RTX 3060. No API cost: the layout is written by hand, not by an agent.
Limits: few kitchen props in our asset set (no mugs, jars, kettle, dish rack), the layout is not
from a real home yet, and objects rest on bounding boxes, not settled by physics.

## Kitchen counter v2: robot cameras and real-world wear
- Arm, camera column and both cameras come from the bench twin (`scene_bench.xml`, PincOpen
  gripper): `dump_arm.py` exports the overview `workspace_cam` and the `wrist_cam` poses and fov.
- `sensor.py` warps each pinhole render through that camera's calibrated distortion
  (`config/camera_intrinsics/*.yaml`, k1 about -0.45), so frames match the real 640x480 cameras.
  Only measured properties are applied; noise, white balance and JPEG belong to the augmentation study.
- `realism.py` adds procedural imperfections: crevice grime by ambient occlusion, roughness smudges
  and wipe marks, dried water spots and faint stains on the worktop, bread crumbs and sugar grains,
  a water spill, USB and power cables, a folded tea towel and a receipt.
- About 1 min per robot view at 256 spp. No API cost. Objects still rest on bounding boxes.

## Real-kitchen reference: EPIC-KITCHENS (6 kitchens, 1 frame per 10 s, 36 frames)
Videos P02_106, P03_22, P07_13, P12_05, P15_12, P28_10 (about 1 min each), stored locally in
`/data/datasets/epic_kitchens/` (CC BY-NC 4.0, never committed). Only summary numbers are kept here.

| measure (8-bit grey level) | EPIC real kitchens | our 12 renders (3 scenes x 4 looks) |
|---|---|---|
| mean brightness per kitchen | 31.7 to 99.5 (spread 68) | 87 to 128 |
| brightness, 5th to 95th percentile of frames | 27 to 113 | 87 to 128 |
| warmth (mean R minus B) | +7 to +41 | +12 to +38 |

Reading: our colour temperature range is about right, but we never render the dark end: one
kitchen averages 32 (evening, one lamp). We need dim scenes, not only colour shifts. Caveats:
GoPro auto-exposure and a head-mounted view differ from our fixed webcams; 6 kitchens and 36
frames is a first reference, not a distribution.
Seen in the frames and missing from our scene: speckled granite and laminate worktops, steel
sinks and hobs, glossy black hobs with reflections, mess clustered where people work, hands and
arms in view, motion blur.

## Kitchen v3: long-tail objects, physics settle, cables on surfaces
Real counters hold things nobody expects; clean datasets do not (see
`docs/LITERATURE-SIM2REAL.md` section 6). Three changes:
- `longtail.py`: procedural out-of-place objects (sock, phone, napkin, paper ball, plastic bag,
  hair tie, pen, coins), placed `free`, `near` the target (0.5 to 4 cm gap) or `on_top` of
  another object, clear of the posed arm. Every scene writes `scene_meta.json` with class, mode
  and the settled position and distance to the target, so a policy failure can be traced to it.
- `settle.py`: minimal physics in MuJoCo. Only objects of interest (workspace products and
  long-tail objects) are free bodies, as exact convex hulls; the room, arm and background props
  are static hulls. A start-penetration report, and a guard that keeps the start pose for anything
  that ends off the counter or still moving. Flow:
  `blender ... stage=export lt_k=6 lt_seed=1` -> `settle.py phys.json poses.json` ->
  `blender ... 256 lt_k=6 lt_seed=1 poses=poses.json`.
- Cables are dense splines pushed out of every solid (worktop, arm, column, objects); each run
  prints how many samples remain inside a solid (0 for all three cables).

Bugs the physics step exposed in the earlier layout, all fixed: inscribed-circle footprints let
products overlap by 1 to 2 cm (now circumscribed for simulated objects, with a search for a free
spot nearby); objects were placed under the hanging gripper; stacked objects ignored taller
neighbours; a random vertex subsample shrank hulls so objects sank 1.7 cm; a stale world matrix
put the last long-tail object 30 cm off in the render pass. Still open: 4 of 14 products find no
free spot and are dropped (crowding); concave objects (bowls) are solid hulls.

## v4: paired long-tail / in-context scenes with varied layout and lighting
![six pairs](batch_pairs_s3-s8.jpg)

Overview camera, after the calibrated lens model. Left of each pair: long-tail objects; right:
the same scene with each one swapped for an ordinary kitchen object of equal top-down area and
height (`swap=1`). Per seed (`batch.sh <arm.json> <out> <spp> <seeds...>`):
- **Layout:** the target stays put; other products shift up to 7 cm, about 1 in 5 is absent,
  extras are drawn from the 60 R2S2R products. 2 to 8 long-tail objects.
- **Lighting:** HDRI and rotation, sun direction (azimuth +-55 deg, elevation 12 to 60 deg) and
  colour, ceiling-lamp position/size/colour (2600 to 4200 K), optional under-cabinet strip and
  doorway light; day / evening / night presets; fixed camera exposure, as on the bench.
- **Checks:** `scene_metrics.py` measures how much of the target each robot camera sees and what
  hides the rest (long-tail objects, robot, other); `pairs_report.py` flags pairs whose objects
  settled > 3 cm apart or whose occlusion differs by > 10 points.

Batch s3-s8 (128 spp, about 3.5 min per scene on the RTX 3060):

| seed | light | n | swaps | max shift cm | target visible LT / IC | hidden by swapped LT / IC | grey LT / IC | check |
|---|---|---|---|---|---|---|---|---|
| s3 | day | 6 | paper_ball->fruit, plastic_bag->dish_cloth, pen->chopstick, hair_tie->bottle_caps, sock->dish_cloth, hair_tie->bottle_caps | 3.7 | 0.88 / 0.88 | 0.00 / 0.00 | 88 / 86 | object moved 4 cm apart |
| s4 | evening | 4 | paper_ball->fruit, hair_tie->bottle_caps, phone->sponge, plastic_bag->dish_cloth | 0.5 | 0.69 / 0.66 | 0.31 / 0.34 | 144 / 145 | ok |
| s5 | night | 4 | plastic_bag->dish_cloth, paper_ball->fruit, paper_ball->fruit, pen->chopstick | 5.2 | 1.00 / 0.96 | 0.00 / 0.00 | 11 / 10 | object moved 5 cm apart |
| s6 | day | 3 | phone->sponge, hair_tie->bottle_caps, pen->chopstick | 0.1 | 0.68 / 0.65 | 0.02 / 0.04 | 107 / 110 | ok |
| s7 | evening | 3 | hair_tie->bottle_caps, sock->dish_cloth, coins->bottle_caps | 3.9 | 0.80 / 0.80 | 0.00 / 0.00 | 86 / 87 | object moved 4 cm apart |
| s8 | night | 7 | paper_ball->fruit, pen->chopstick, coins->bottle_caps, plastic_bag->dish_cloth, napkin->fruit, paper_ball->fruit, hair_tie->bottle_caps | 1.2 | 1.00 / 1.00 | 0.00 / 0.00 | 37 / 37 | ok |

Reading:
- Occlusion is now matched within 3 points in all pairs; the first batch had a 19-point gap
  (a dish cloth stretched to the sock's bounding box). Object counts match in every pair (a
  first version placed by the counterpart's size and diverged).
- 3 of 6 pairs are flagged because one object settled 4 to 5 cm differently (crumpled paper vs
  fruit, bag vs cloth). Whether that matters depends on the object's distance to the target; the
  flag stays and such pairs are excluded from the paired test until checked.
- Brightness now spans 10 to 145 grey, wider than EPIC-KITCHENS (27 to 113, 5th to 95th pct):
  the random lamp and sky multipliers stack. To do: clamp to the measured range, ideally the real
  bench's, not EPIC's GoPro auto-exposure.
- Robot self-occlusion of the target (fixed arm pose): 0 to 30 % from the overview camera
  (depends on where the target settles), 71 to 96 % from the wrist camera (the fixed jaw). With
  the arm in this pose the wrist view barely sees the target; real episodes start from a
  different pose, so this is a property of the test pose, not of the camera.

## Paired workspace labels

From the repository root set KITCHEN to the absolute path of a saved kitchen.blend
from kitchen_counter.py or the packed handoff. Use Blender 5.3.1 with OptiX.

```bash
S=tracks/blender-pipeline/scene
D=third_party/home_check/pass
mkdir -p "$D/cal"
blender -b "$KITCHEN" --python-exit-code 1 -P "$S/home_preview.py" -- "$D" workspace_cam 7 8 labels
for label in blinds lamp_residue; do
    f=workspace_cam_7_$label
    uv run python -I "$S/sensor.py" "$D/$f.png" config/camera_intrinsics/workspace.yaml "$D/cal/$f.png" 1.4 "$D/$f.npz"
done
uv run python -I "$S/check_geometry.py" "$D/cal/workspace_cam_7_blinds.png" "$D/cal/workspace_cam_7_lamp_residue.png" "$D/cal/check.png"
```

The optional labels mode casts pixel-centre rays independently for two lighting
conditions after the slats are installed. Depth is camera-axis Z in metres, not
Euclidean range. Object ID 0 means no hit (NaN depth). Index names[object_id]
for the Blender object. IDs are local to the scene and may denote just one mesh
of a multipart asset. The preview groups arm meshes by the dump_arm naming convention.
Sensor remapping uses nearest neighbours for labels and linear sampling for RGB.

This tests geometry invariance, not absolute camera accuracy. Glass and decals
can look different from a first-hit ray. Match viewport and render visibility.
Use a fresh output directory for each layout. Do not reuse labels after camera,
arm, prop or occluder motion. See [robotics examples](../ROBOTICS.md).
