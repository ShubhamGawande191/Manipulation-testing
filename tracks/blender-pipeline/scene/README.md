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
