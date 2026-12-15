"""Cluttered tabletop scene around the SO-101 twin, rendered under R2S2R-style lighting looks.

blender -b --factory-startup -P build_scene.py -- <arm.json> <out_dir> <seed> <n_clutter>

Arm: posed meshes exported from the MuJoCo twin (dump_arm.py), so the render matches the sim.
Table: Poly Haven PBR material. Clutter: R2S2R USD objects + small Poly Haven props, placed by
rejection sampling of footprints in the reachable band (no overlap), resting on the table.
Lights: HDRI environment + key/side area lights; looks follow R2S2R Table 8 (presets with colour
temperatures, strong one-sided light). Camera: front-high, like the bench camera.
"""

import glob
import json
import math
import os
import random
import sys

import bpy
import mathutils

argv = sys.argv[sys.argv.index("--") + 1 :]
ARM, OUT, SEED, NCLUT = argv[0], argv[1], int(argv[2]), int(argv[3])
PH = "/data/assets/polyhaven"
R2 = "/data/datasets/r2s2r/objects"
R2_OK = [
    "obj_000003",
    "obj_000008",
    "obj_000009",
    "obj_000010",
    "obj_000011",
    "obj_000012",
    "obj_000017",
    "obj_000105",
    "obj_000112",
    "obj_000126",
    "obj_000210",
    "obj_000287",
]
PROPS = [
    "alarm_clock_01",
    "Camera_01",
    "Lantern_01",
    "cassette_player",
    "baseball_01",
    "brass_vase_03",
    "antique_ceramic_vase_01",
    "carved_wooden_elephant",
    "croissant",
    "ceramic_vase_02",
    "mantel_clock_01",
    "ceramic_vase_01",
    "lemon",
    "wooden_bowl_01",
    "carrot_cake",
    "jug_01",
    "brass_diya_lantern",
    "vintage_pocket_watch",
    "russian_food_cans_01",
    "brass_vase_02",
    "brass_pan_01",
    "ceramic_vase_04",
    "standing_picture_frame_01",
]
rng = random.Random(SEED)
os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def kelvin_rgb(k):
    """Approximate blackbody colour (Tanner Helland fit), 1000-40000 K."""
    t = k / 100.0
    r = 255 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = (
        99.4708025861 * math.log(t) - 161.1195681661
        if t <= 66
        else 288.1221695283 * (t - 60) ** -0.0755148492
    )
    b = 255 if t >= 66 else (0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    return tuple(max(0, min(255, c)) / 255 for c in (r, g, b))


def append_from_blend(path, kind):
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        setattr(dst, kind, list(getattr(src, kind)))
    return getattr(dst, kind)


def bbox(objs):
    pts = [
        o.matrix_world @ mathutils.Vector(c) for o in objs if o.type == "MESH" for c in o.bound_box
    ]
    lo = mathutils.Vector([min(p[i] for p in pts) for i in range(3)])
    hi = mathutils.Vector([max(p[i] for p in pts) for i in range(3)])
    return lo, hi


def group(objs, name):
    root = bpy.data.objects.new(name, None)
    sc.collection.objects.link(root)
    for o in objs:
        if o.parent is None:
            o.parent = root
    return root


# --- arm from the twin ---
arm = json.load(open(ARM))
arm_mat = bpy.data.materials.new("so101_plastic")
arm_mat.use_nodes = True
bsdf = arm_mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.02, 0.02, 0.022, 1)
bsdf.inputs["Roughness"].default_value = 0.45
motor_mat = bpy.data.materials.new("sts3215")
motor_mat.use_nodes = True
motor_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (
    0.01,
    0.01,
    0.01,
    1,
)
for g in arm["geoms"]:
    me = bpy.data.meshes.new(g["name"])
    me.from_pydata([tuple(v) for v in g["verts"]], [], [tuple(f) for f in g["faces"]])
    me.update()
    ob = bpy.data.objects.new(g["name"], me)
    ob.location = g["pos"]
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = g["quat_wxyz"]
    ob.data.materials.append(motor_mat if "sts3215" in g["file"] else arm_mat)
    for p in me.polygons:
        p.use_smooth = True
    sc.collection.objects.link(ob)

# --- table ---
bpy.ops.mesh.primitive_cube_add(size=1, location=(0.25, 0, -0.02))
table = bpy.context.object
table.scale = (1.2, 0.9, 0.04)
tex = rng.choice(
    ["wood_table_001", "kitchen_wood", "oak_veneer_01", "wood_table_worn", "marble_01", "dark_wood"]
)
mats = append_from_blend(glob.glob(f"{PH}/textures/{tex}/*.blend")[0], "materials")
table.data.materials.append(mats[0])
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.uv.cube_project(cube_size=0.6)
bpy.ops.object.mode_set(mode="OBJECT")

# --- clutter: rejection sampling of footprints in the reachable band ---
placed = [(0.0, 0.0, 0.12), (0.24, -0.05, 0.07)]  # keep arm base and gripper clear: (x, y, radius)
cands = [("r2", o) for o in R2_OK] + [("ph", p) for p in PROPS]
rng.shuffle(cands)
report = []
for kind, name in cands:
    if len(report) >= NCLUT:
        break
    before = set(bpy.data.objects)
    if kind == "r2":
        bpy.ops.wm.usd_import(filepath=f"{R2}/{name}/model.usdc")
    else:
        objs = append_from_blend(glob.glob(f"{PH}/models/{name}/*.blend")[0], "objects")
        for o in objs:
            sc.collection.objects.link(o)
    new = [o for o in bpy.data.objects if o not in before]
    vis = [o for o in new if o.type == "MESH" and not o.hide_render]
    if not vis:
        continue
    root = group(new, f"clutter_{name}")
    lo, hi = bbox(vis)
    size = hi - lo
    if max(size.x, size.y) > 0.22 or size.z > 0.30:  # real-scale assets only: skip, never rescale
        for o in new:
            bpy.data.objects.remove(o)
        bpy.data.objects.remove(root)
        continue
    r = 0.5 * math.hypot(size.x, size.y)
    for _ in range(400):
        x, y = rng.uniform(0.10, 0.42), rng.uniform(-0.28, 0.28)
        if all(math.hypot(x - px, y - py) > r + pr + 0.01 for px, py, pr in placed):
            break
    else:
        bpy.data.objects.remove(root)
        continue
    root.rotation_euler.z = rng.uniform(0, 2 * math.pi)
    bpy.context.view_layer.update()
    lo, hi = bbox(vis)
    c = (lo + hi) / 2
    root.location += mathutils.Vector((x - c.x, y - c.y, -lo.z))  # rest on the table top (z = 0)
    placed.append((x, y, r))
    report.append({"asset": f"{kind}:{name}", "x": round(x, 3), "y": round(y, 3), "r": round(r, 3)})

# --- world, lights, camera ---
hdri = rng.choice(
    ["fireplace", "cayley_interior", "artist_workshop", "lebombo"]
)  # home-like interiors only
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
nt = w.node_tree
env = nt.nodes.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(glob.glob(f"{PH}/hdri/{hdri}/*.hdr")[0])
bg = nt.nodes["Background"]
nt.links.new(env.outputs["Color"], bg.inputs["Color"])


def area(name, loc, size):
    lt = bpy.data.lights.new(name, "AREA")
    lt.size = size
    ob = bpy.data.objects.new(name, lt)
    ob.location = loc
    ob.rotation_euler = (
        (mathutils.Vector((0.25, 0, 0)) - mathutils.Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    )
    sc.collection.objects.link(ob)
    return lt


key = area("key", (0.4, 0.2, 1.4), 0.6)
left = area("side_left", (0.25, 0.9, 0.6), 0.4)
right = area("side_right", (0.25, -0.9, 0.6), 0.4)
# R2S2R presets: intensity factors (env, key, left, right), colour temperatures (key, left, right)
LOOKS = {
    "neutral": ((0.86, 0.92, 0.86, 0.86), (6500, 6500, 6500)),
    "warm_left": ((0.9, 0.92, 1.18, 0.66), (6100, 4600, 6500)),
    "cool_right": ((0.92, 0.94, 0.66, 1.18), (6600, 6500, 8200)),
    "strong_light": ((0.45, 0.78, 3.75, 0.35), (6500, 3600, 7800)),
}
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.lens = 22
cam.location = (0.62, -0.58, 0.46)
cam.rotation_euler = (
    (mathutils.Vector((0.16, 0.02, 0.07)) - cam.location).to_track_quat("-Z", "Y").to_euler()
)

sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dv in prefs.devices:
    dv.use = dv.type == "OPTIX"
sc.cycles.device = "GPU"
sc.cycles.samples = 128
sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = 960, 720
sc.view_settings.view_transform = "AgX"
for look, (gain, temps) in LOOKS.items():
    bg.inputs["Strength"].default_value = 0.15 * gain[0]
    for lt, g, k, base in (
        (key, gain[1], temps[0], 250),
        (left, gain[2], temps[1], 120),
        (right, gain[3], temps[2], 120),
    ):
        lt.energy = base * g
        lt.color = kelvin_rgb(k)
    sc.render.filepath = os.path.join(OUT, f"seed{SEED}_{look}.png")
    bpy.ops.render.render(write_still=True)
json.dump(
    {"seed": SEED, "table": tex, "hdri": hdri, "clutter": report, "looks": list(LOOKS)},
    open(os.path.join(OUT, f"seed{SEED}.json"), "w"),
    indent=1,
)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, f"seed{SEED}.blend"))
print("SCENE", SEED, tex, hdri, len(report), "objects")
