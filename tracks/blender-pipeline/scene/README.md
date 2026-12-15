# Cluttered tabletop scenes (draft)

1. `uv run python dump_arm.py src/robot_manipulator/sim/assets/so101/scene.xml arm.json`: posed
   SO-101 visual meshes from the MuJoCo twin, so the render matches the sim.
2. `blender -b --factory-startup -P build_scene.py -- arm.json <out> <seed> <n_clutter>`: Poly Haven
   table material and interior HDRI, R2S2R + Poly Haven objects at real scale (oversized assets
   are skipped, never rescaled), non-overlapping footprints in the reach band, four lighting looks.
3. `python -I lookcheck.py <out> <seed>`: how much each look changes the image versus neutral.

First result (3 scenes, `contact_3scenes_4looks.png`; columns neutral, warm_left, cool_right,
strong_light): warm/cool presets change the image by 1.6-2.3 grey levels on average, the strong
one-sided light by 8-11. The preset gains here are our approximation of R2S2R's, not their values.
Objects are placed by bounding box, not settled by physics yet; one render is ~10 s on the RTX 3060.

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
