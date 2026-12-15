"""One realistic kitchen counter with the SO-101, for the clutter/lighting study.

blender -b --factory-startup -P kitchen_counter.py -- <arm.json> <out_dir> [samples] [key=value ...]
  stage=export   write <out_dir>/phys.json for settle.py and stop (no render)
  poses=<file>   apply settled poses from settle.py before rendering
  lt_seed=<int>, lt_k=<int>   long-tail objects (sock, phone, napkin, ...); lt_k=-1: 2 to 8
  swap=1         paired control: same scene, each long-tail object -> matched kitchen object
  light=day|evening|night     views=all|robot (robot: skip the room view)

Layout is hand-authored the way a real counter is used (bottles and cans along the backsplash,
fruit bowl, food on a board, products in groups), not uniformly random. Closed room so light
comes from a window (sun + sky) and a warm ceiling lamp, like a home. Two cameras: an egocentric
phone-height view (as a person sees the counter) and the robot's overview camera.
Units: metres; the counter top is z = 0 and the arm base sits at the origin, reaching along +x.
"""

import glob
import json
import math
import os
import random
import sys

import bpy
import mathutils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import longtail  # noqa: E402
import realism  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1 :]
ARM, OUT = argv[0], argv[1]
SAMPLES = int(argv[2]) if len(argv) > 2 and "=" not in argv[2] else 256
OPT = dict(a.split("=", 1) for a in argv[2:] if "=" in a)
STAGE = OPT.get("stage", "render")
PH = "/data/assets/polyhaven"
R2 = "/data/datasets/r2s2r/objects"
LAYOUT_SEED = int(OPT.get("layout_seed", OPT.get("lt_seed", 0)))
rng = random.Random(LAYOUT_SEED)  # background layout; seed 0 is the hand-authored v1-v3 counter
os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
COL = sc.collection

# geometry of the kitchen (metres)
FRONT, BACK = -0.12, 0.55  # counter front edge and back wall (x)
Y0, Y1 = -1.15, 1.25  # counter extent (y)
FLOOR, CEIL = -0.90, 1.50
WIN_Y, WIN_Z = (0.35, 1.05), (0.18, 0.95)  # window opening in the back wall


def kelvin_rgb(k):
    t = k / 100.0
    r = 255 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    if t <= 66:
        g = 99.4708025861 * math.log(t) - 161.1195681661
    else:
        g = 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255 if t >= 66 else (0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    return tuple(max(0, min(255, c)) / 255 for c in (r, g, b))


_mats = {}


def ph_material(name):
    if name not in _mats:
        path = glob.glob(f"{PH}/textures/{name}/*.blend")[0]
        with bpy.data.libraries.load(path, link=False) as (src, dst):
            dst.materials = list(src.materials)
        _mats[name] = dst.materials[0]
    return _mats[name]


def box(name, lo, hi, mat, uv=1.0):
    """Axis-aligned box from corner lo to corner hi, cube-projected UVs at `uv` metres/repeat."""
    c = [(a + b) / 2 for a, b in zip(lo, hi)]
    s = [b - a for a, b in zip(lo, hi)]
    bpy.ops.mesh.primitive_cube_add(size=1, location=c)
    ob = bpy.context.object
    ob.name = name
    ob.scale = s
    bpy.ops.object.transform_apply(scale=True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.cube_project(cube_size=uv)
    bpy.ops.object.mode_set(mode="OBJECT")
    if isinstance(mat, str):
        mat = ph_material(mat)
    ob.data.materials.append(mat)
    return ob


def plain(name, rgb, rough=0.5, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return m


def bbox(objs):
    pts = [
        o.matrix_world @ mathutils.Vector(c) for o in objs if o.type == "MESH" for c in o.bound_box
    ]
    lo = mathutils.Vector([min(p[i] for p in pts) for i in range(3)])
    hi = mathutils.Vector([max(p[i] for p in pts) for i in range(3)])
    return lo, hi


def load_asset(kind, name, pick=None):
    """Import an asset; `pick` keeps only the pick-th top-level object (variant sets)."""
    before = set(bpy.data.objects)
    if kind == "r2":
        bpy.ops.wm.usd_import(filepath=f"{R2}/{name}/model.usdc")
    else:
        path = glob.glob(f"{PH}/models/{name}/*.blend")[0]
        with bpy.data.libraries.load(path, link=False) as (src, dst):
            dst.objects = list(src.objects)
        for o in dst.objects:
            COL.objects.link(o)
    new = [o for o in bpy.data.objects if o not in before]
    if pick is not None:
        tops = sorted((o for o in new if o.parent is None), key=lambda o: o.name)
        keep = tops[pick % len(tops)]
        for o in new:
            t = o
            while t.parent is not None:
                t = t.parent
            if t is not keep:
                bpy.data.objects.remove(o)
        new = [o for o in bpy.data.objects if o not in before]
    root = bpy.data.objects.new(f"{kind}_{name}", None)
    COL.objects.link(root)
    for o in new:
        if o.parent is None:
            o.parent = root
    return root, [o for o in new if o.type == "MESH"]


placed = []  # (x, y, radius) footprints already on the counter


dynamic = []  # objects of interest: simulated in settle.py; everything else is static


def put(kind, name, x, y, yaw=None, z=0.0, check=True, pick=None, dyn=False, search=0.0):
    """Place an asset with its footprint centred at (x, y), resting on height z."""
    root, meshes = load_asset(kind, name, pick)
    bpy.context.view_layer.update()
    lo, hi = bbox(meshes)  # footprint measured unrotated
    r = 0.5 * min(hi.x - lo.x, hi.y - lo.y) + 0.004  # inscribed circle: tight like a real counter
    if dyn:  # simulated objects must not overlap anything: circumscribed circle
        r = 0.5 * math.hypot(hi.x - lo.x, hi.y - lo.y) + 0.003
    root.rotation_euler.z = rng.uniform(0, 2 * math.pi) if yaw is None else yaw
    bpy.context.view_layer.update()
    lo, hi = bbox(meshes)

    def clash(x, y):
        return any(math.hypot(x - px, y - py) < r + pr for px, py, pr in placed)

    if check and search > 0 and clash(x, y):  # look for the nearest free spot nearby
        for k in range(1, 200):
            d, a = search * k / 200, rng.uniform(0, 2 * math.pi)
            cx, cy = x + d * math.cos(a), y + d * math.sin(a)
            if not clash(cx, cy) and -0.05 < cx < BACK - r:
                x, y = cx, cy
                break
    if check and clash(x, y):
        hits = [
            (round(px, 2), round(py, 2), round(pr, 3))
            for px, py, pr in placed
            if math.hypot(x - px, y - py) < r + pr
        ]
        print("REJECT", name, round(x, 2), round(y, 2), "r", round(r, 3), "hits", hits)
        for o in meshes + [root]:
            bpy.data.objects.remove(o)
        return None
    c = (lo + hi) / 2
    root.location += mathutils.Vector((x - c.x, y - c.y, z - lo.z))
    if check:
        placed.append((x, y, r))
    if dyn:
        dynamic.append(root)
    return root


# ---------------- room ----------------
box("floor", (-2.0, -2.6, FLOOR - 0.02), (BACK, 2.6, FLOOR), "large_floor_tiles_02", uv=1.2)
box(
    "ceiling",
    (-2.0, -2.6, CEIL),
    (BACK, 2.6, CEIL + 0.02),
    plain("ceiling", (0.85, 0.84, 0.82), 0.9),
)
wall_m = plain("wall_paint", (0.78, 0.76, 0.71), 0.85)
box("wall_front", (-2.02, -2.6, FLOOR), (-2.0, 2.6, CEIL), wall_m)
box("wall_left", (-2.0, 2.6, FLOOR), (BACK, 2.62, CEIL), wall_m)
box("wall_right", (-2.0, -2.62, FLOOR), (BACK, -2.6, CEIL), wall_m)
# back wall with a window hole: four pieces around the opening
T = 0.12
box("wall_back_below", (BACK, -2.6, FLOOR), (BACK + T, 2.6, WIN_Z[0]), wall_m)
box("wall_back_above", (BACK, -2.6, WIN_Z[1]), (BACK + T, 2.6, CEIL), wall_m)
box("wall_back_l", (BACK, -2.6, WIN_Z[0]), (BACK + T, WIN_Y[0], WIN_Z[1]), wall_m)
box("wall_back_r", (BACK, WIN_Y[1], WIN_Z[0]), (BACK + T, 2.6, WIN_Z[1]), wall_m)
frame_m = plain("window_frame", (0.92, 0.92, 0.9), 0.4)
for nm, lo, hi in [
    (
        "sill",
        (BACK - 0.03, WIN_Y[0] - 0.03, WIN_Z[0] - 0.02),
        (BACK + T, WIN_Y[1] + 0.03, WIN_Z[0]),
    ),
    ("head", (BACK, WIN_Y[0], WIN_Z[1] - 0.04), (BACK + 0.05, WIN_Y[1], WIN_Z[1])),
    ("jamb_l", (BACK, WIN_Y[0], WIN_Z[0]), (BACK + 0.05, WIN_Y[0] + 0.04, WIN_Z[1])),
    ("jamb_r", (BACK, WIN_Y[1] - 0.04, WIN_Z[0]), (BACK + 0.05, WIN_Y[1], WIN_Z[1])),
    (
        "mullion",
        (BACK, sum(WIN_Y) / 2 - 0.02, WIN_Z[0]),
        (BACK + 0.05, sum(WIN_Y) / 2 + 0.02, WIN_Z[1]),
    ),
]:
    box(nm, lo, hi, frame_m)
# tiled backsplash beside the window and wall cabinets away from it
box("splash_r", (BACK - 0.008, Y0, 0.0), (BACK, WIN_Y[0], 0.55), "floor_tiles_02", uv=0.35)
box("splash_l", (BACK - 0.008, WIN_Y[1], 0.0), (BACK, Y1, 0.55), "floor_tiles_02", uv=0.35)
box(
    "splash_sill",
    (BACK - 0.008, WIN_Y[0], 0.0),
    (BACK, WIN_Y[1], WIN_Z[0] - 0.02),
    "floor_tiles_02",
    uv=0.35,
)
box(
    "upper_cab",
    (BACK - 0.34, Y0, 0.62),
    (BACK, WIN_Y[0] - 0.08, 1.30),
    "wood_cabinet_worn_long",
    uv=0.8,
)

# ---------------- counter + base cabinets + stove ----------------
box(
    "cabinets", (FRONT + 0.03, Y0, FLOOR + 0.1), (BACK, Y1, -0.04), "wood_cabinet_worn_long", uv=0.8
)
box(
    "kick",
    (FRONT + 0.08, Y0, FLOOR),
    (BACK, Y1, FLOOR + 0.1),
    plain("kick", (0.08, 0.08, 0.08), 0.6),
)
box("worktop", (FRONT, Y0, -0.04), (BACK, Y1, 0.0), plain("quartz", (0.80, 0.79, 0.76), 0.28))
stove, _ = load_asset("ph", "electric_stove")
bpy.context.view_layer.update()
lo, hi = bbox([o for o in bpy.data.objects if o.type == "MESH" and o.parent == stove] or _)
stove.location += mathutils.Vector((BACK - hi.x - 0.01, Y0 - hi.y - 0.01, FLOOR - lo.z))

# ---------------- robot (posed meshes from the MuJoCo twin) ----------------
arm = json.load(open(ARM))
arm_m = plain("so101_pla", (0.86, 0.85, 0.82), 0.42)
motor_m = plain("sts3215", (0.015, 0.015, 0.015), 0.35)
for g in arm["geoms"]:
    me = bpy.data.meshes.new(g["name"])
    me.from_pydata([tuple(v) for v in g["verts"]], [], [tuple(f) for f in g["faces"]])
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(g["name"], me)
    ob.location = g["pos"]
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = g["quat_wxyz"]
    ob.data.materials.append(motor_m if "sts3215" in g["file"] else arm_m)
    COL.objects.link(ob)
rig_m = plain("rig_black", (0.03, 0.03, 0.03), 0.5)
for b in arm.get("boxes", []):
    p_, h_ = b["pos"], b["half"]
    box(b["name"], [a - c for a, c in zip(p_, h_)], [a + c for a, c in zip(p_, h_)], rig_m)
placed.append((0.0, 0.0, 0.13))  # arm base clearance
placed.append((0.0, 0.1145, 0.03))  # camera column

# ---------------- clutter, arranged like a used counter ----------------
board = put("ph", "wooden_cutting_board", 0.215, 0.56, yaw=math.radians(-8))
board_top = bbox([o for o in board.children_recursive if o.type == "MESH"])[1].z
put("ph", "croissant", 0.20, 0.53, z=board_top, check=False)
put("ph", "carrot_cake", 0.26, 0.98)
bowl = put("ph", "wooden_bowl_01", 0.33, -0.55)
for dx, dy in [(-0.04, 0.02), (0.045, 0.01), (0.0, -0.05)]:
    put("ph", "lemon", 0.33 + dx, -0.55 + dy, z=0.012, check=False)
# along the backsplash: bottles, cans, jug, tea set, utensil vase
for i, y in enumerate([-1.02, -0.92, -0.83]):
    put("ph", "wine_bottles_01", BACK - 0.07, y, yaw=0.3 * i, pick=i)
for i, y in enumerate([-0.36, -0.29, -0.22]):
    put("ph", "russian_food_cans_01", BACK - 0.05, y, pick=i)
put("ph", "russian_food_cans_01", BACK - 0.05, -0.29, z=0.085, check=False, pick=1)  # stacked
put("ph", "jug_01", BACK - 0.13, 1.14, yaw=math.radians(200))
for k, (x, y) in enumerate(
    [(BACK - 0.14, 0.02), (BACK - 0.09, 0.17), (BACK - 0.20, 0.17), (BACK - 0.10, 0.27)]
):
    put("ph", "tea_set_01", x, y, pick=k)  # single pieces of the set, kept by the wall
put("ph", "brass_pan_01", 0.12, -1.0, yaw=math.radians(160))
put("ph", "vintage_electric_kettle", 0.42, 0.72)
put("ph", "all_purpose_cleaner", 0.12, 1.12)
put("ph", "pot_enamel_01", 0.25, -1.75, z=-0.01, check=False)  # on the stove
put("ph", "yellow_onion", 0.42, -0.75)
put("ph", "yellow_onion", 0.47, -0.69)
towel_xy = (0.05, -0.55)
placed.append((*towel_xy, 0.085))
put("ph", "wooden_spoon", 0.03, -0.33, yaw=math.radians(80))
# supermarket products from R2S2R near the robot's workspace (the task-relevant clutter)
PRODUCTS = [
    ("obj_000003", 0.22, -0.20),  # the task object (target), always first and nearly fixed
    ("obj_000008", 0.14, -0.30),
    ("obj_000009", 0.30, -0.40),
    ("obj_000010", 0.16, 0.20),
    ("obj_000011", 0.40, 0.33),
    ("obj_000012", 0.10, -0.75),
    ("obj_000017", 0.42, -0.85),
    ("obj_000112", 0.03, 0.92),
    ("obj_000126", 0.05, 0.30),
    ("obj_000287", 0.13, 0.80),
]
selection = json.load(open("/data/datasets/r2s2r/kitchen_selection.json"))["objects"]
EXTRA_XY = [(0.30, -0.10), (0.36, 0.10), (0.15, 0.13), (0.25, 0.35)]
if LAYOUT_SEED == 0:  # the hand-authored counter of v1-v3
    others, jit, extras = PRODUCTS[1:], 0.02, list(zip(selection, EXTRA_XY))
else:  # a different but plausible counter: products shift, some are absent, extras vary
    others = [p for p in PRODUCTS[1:] if rng.random() < 0.8]
    rng.shuffle(others)
    jit = 0.07
    extras = list(zip(rng.sample(selection, len(EXTRA_XY)), EXTRA_XY))
name, x, y = PRODUCTS[0]
put("r2", name, x + rng.uniform(-0.02, 0.02), y + rng.uniform(-0.02, 0.02), dyn=True, search=0.15)
for name, x, y in others:
    put("r2", name, x + rng.uniform(-jit, jit), y + rng.uniform(-jit, jit), dyn=True, search=0.15)
for name, (x, y) in extras:
    put("r2", name, x + rng.uniform(-jit, jit), y + rng.uniform(-jit, jit), dyn=True, search=0.15)

# ---------------- long tail: things nobody expects on the counter ----------------
target = next(r for r in dynamic if r.name.startswith("r2_obj_000003"))
bpy.context.view_layer.update()
_lo, _hi = bbox([o for o in target.children_recursive if o.type == "MESH"])
target_xy = ((_lo.x + _hi.x) / 2, (_lo.y + _hi.y) / 2)
target_r = 0.5 * math.hypot(_hi.x - _lo.x, _hi.y - _lo.y)
longtail_meta = []
LT_SEED = int(OPT.get("lt_seed", 0))
LT_K = int(OPT.get("lt_k", 0))
if LT_K < 0:
    LT_K = random.Random(LT_SEED + 999).randint(2, 8)
if LT_K > 0:
    tops = []
    for r in dynamic:
        lo_, hi_ = bbox([o for o in r.children_recursive if o.type == "MESH"])
        if hi_.x > 0.05 and -0.38 < hi_.y and lo_.y < 0.42:
            rad = 0.5 * math.hypot(hi_.x - lo_.x, hi_.y - lo_.y)
            tops.append(((lo_.x + hi_.x) / 2, (lo_.y + hi_.y) / 2, hi_.z, rad, r.name))
    arm_pts = [
        tuple(bpy.data.objects[g["name"]].matrix_world @ mathutils.Vector(v))
        for g in arm["geoms"]
        for v in g["verts"][::7]
    ]
    for ob, meta in longtail.scatter(
        random.Random(LT_SEED),
        LT_K,
        region=(0.06, 0.42, -0.36, 0.40),
        target=(*target_xy, target_r),
        placed=placed,
        tops=tops,
        blockers=[p for p in arm_pts if p[2] < 0.25],
        swap=OPT.get("swap", "0") == "1",
    ):
        dynamic.append(ob)
        longtail_meta.append(meta)


def _world_verts(objs, cap, seed=0):
    """Evaluated world-space vertices of `objs`, randomly subsampled to at most `cap`."""
    dg = bpy.context.evaluated_depsgraph_get()
    vs = []
    for o in objs:
        if o.type != "MESH":
            continue
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        vs += [tuple(o.matrix_world @ v.co) for v in me.vertices]
        ev.to_mesh_clear()
    if len(vs) >= 4:  # keep the convex-hull vertices: a random subsample shrinks the hull
        import bmesh

        bm = bmesh.new()
        bv = [bm.verts.new(v) for v in vs]
        res = bmesh.ops.convex_hull(bm, input=bv)
        hull = {v for f in res["geom"] if isinstance(f, bmesh.types.BMFace) for v in f.verts}
        vs = [tuple(v.co) for v in hull] or vs
        bm.free()
    if len(vs) > cap:
        vs = random.Random(seed).sample(vs, cap)
    return vs


def _meshes(root):
    return (
        [root] if root.type == "MESH" else [o for o in root.children_recursive if o.type == "MESH"]
    )


if STAGE == "export":
    bpy.context.view_layer.update()
    dyn_meshes = {o for r in dynamic for o in _meshes(r)}
    phys = {"static": [], "dynamic": []}
    for o in bpy.data.objects:
        if o.type == "MESH" and o not in dyn_meshes and len(o.data.vertices) >= 4:
            vs = _world_verts([o], 600)
            if max(v[2] for v in vs) > -0.06:  # only what is at or above the counter matters
                phys["static"].append({"name": o.name, "verts": vs})
    for r in dynamic:
        ms = _meshes(r)
        lo_, hi_ = bbox(ms)
        c0 = [(a + b) / 2 for a, b in zip(lo_, hi_)]
        vs = [[v[i] - c0[i] for i in range(3)] for v in _world_verts(ms, 1500)]
        dens = r.get("density", 350)  # packaged groceries ~ 350 kg/m^3 of hull volume
        phys["dynamic"].append({"name": r.name, "c0": c0, "verts": vs, "density": dens})
    json.dump(phys, open(os.path.join(OUT, "phys.json"), "w"))
    print("EXPORT", len(phys["static"]), "static,", len(phys["dynamic"]), "dynamic")
    sys.exit(0)

if "poses" in OPT:
    poses = json.load(open(OPT["poses"]))
    bpy.context.view_layer.update()  # matrix_world must reflect the last placements
    for r in dynamic:
        p = poses.get(r.name)
        if p is None:
            print("POSE missing", r.name)
            continue
        q = mathutils.Quaternion(p["quat_wxyz"])
        M = (
            mathutils.Matrix.Translation(p["pos"])
            @ q.to_matrix().to_4x4()
            @ mathutils.Matrix.Translation([-c for c in p["c0"]])
        )
        r.matrix_world = M @ r.matrix_world
    bpy.context.view_layer.update()
    for meta in longtail_meta:  # record where each object came to rest, not where it was dropped
        vs = _world_verts(_meshes(bpy.data.objects[meta["name"]]), 10**6)  # evaluated (modifiers)
        lo_ = mathutils.Vector([min(v[i] for v in vs) for i in range(3)])
        hi_ = mathutils.Vector([max(v[i] for v in vs) for i in range(3)])
        x_, y_ = (lo_.x + hi_.x) / 2, (lo_.y + hi_.y) / 2
        meta["settled_xy"] = [round(x_, 3), round(y_, 3)]
        meta["settled_z_bottom"] = round(lo_.z, 3)
        meta["settled_dist_to_target"] = round(math.hypot(x_ - target_xy[0], y_ - target_xy[1]), 3)
        meta["moved_in_settle_m"] = poses.get(meta["name"], {}).get("moved_m")
json.dump(
    {"target": {"name": target.name, "xy": target_xy}, "longtail": longtail_meta},
    open(os.path.join(OUT, "scene_meta.json"), "w"),
    indent=1,
)

# ---------------- real-world imperfections ----------------
SKIP = ("water", "paper", "crumb", "cable", "dots")
for m in list(bpy.data.materials):
    if any(k in m.name for k in SKIP):
        continue
    if m.name == "quartz":
        realism.add_wear(m, grime=0.35, smudge=0.18)
    elif m.name in ("so101_pla", "sts3215"):
        realism.add_wear(m, grime=0.35, smudge=0.10, scale=0.5)
    else:
        realism.add_wear(m, grime=0.5, smudge=0.10)
realism.worktop_dirt(bpy.data.materials["quartz"])
realism.crumbs((0.20, 0.53), 0.13, 160, seed=1)
realism.crumbs((0.10, 0.36), 0.07, 50, seed=2)
realism.crumbs((0.44, -0.30), 0.05, 90, seed=3, rgb=(0.92, 0.91, 0.88), size=(0.0003, 0.0008))
realism.spill((0.17, -0.47), 0.045, seed=4)
realism.towel((*towel_xy, 0), math.radians(12), ph_material("fabric_pattern_07"))
realism.receipt((-0.02, 0.62), math.radians(30))
obstacles = [bpy.data.objects["worktop"]] + [bpy.data.objects[g["name"]] for g in arm["geoms"]]
obstacles += [bpy.data.objects[b["name"]] for b in arm.get("boxes", [])]
obstacles += [o for r in dynamic for o in _meshes(r)]  # cables lie over objects, not through
tree = realism.obstacle_tree(obstacles)
motors = [g["pos"] for g in arm["geoms"] if "sts3215" in g["file"]]
wrist = next((c["pos"] for c in arm.get("cameras", []) if c["name"] == "wrist_cam"), motors[-1])
path = [wrist] + [(x, y + 0.028, z + 0.01) for x, y, z in motors[::-1][1:]]
path += [(-0.06, 0.03, 0.015), (-0.09, 0.07, 0.002), (-0.118, 0.09, -0.01), (-0.13, 0.10, -0.40)]
realism.cable(path, name="usb_wrist", tree=tree)
realism.cable(
    [
        (0.0, 0.133, 0.49),
        (0.0, 0.134, 0.25),
        (0.0, 0.134, 0.02),
        (-0.03, 0.17, 0.002),
        (-0.10, 0.25, 0.002),
        (-0.124, 0.27, -0.03),
        (-0.13, 0.28, -0.40),
    ],
    name="usb_overview",
    tree=tree,
)
realism.cable(
    [(-0.045, -0.02, 0.004), (-0.09, -0.07, 0.003), (-0.12, -0.10, -0.02), (-0.13, -0.11, -0.40)],
    radius=0.0028,
    name="power",
    tree=tree,
)

# ---------------- light: varied per seed, never the same rig twice ----------------
# Fixed camera exposure (below) as on the bench, so brightness follows the light. Each seed draws
# the sky (HDRI and its rotation), the sun through the window (direction, colour, strength), the
# ceiling lamp (position, size, colour) and optional sources (under-cabinet strip, light from a
# doorway). day: sun + sky + lamps; evening: dusk sky + lamps; night: lamps only, dimmer.
# Calibrated so the overview camera's mean grey spans about the EPIC-KITCHENS range (32 to 100+).
LIGHT = OPT.get("light", "day")
lrng = random.Random(int(OPT.get("light_seed", OPT.get("lt_seed", 0))) + 7)
fixed = OPT.get("light_seed") is None and int(OPT.get("lt_seed", 0)) == 0  # v1-v3 look
HDRIS = ["veranda", "adams_place_bridge", "metro_noord", "royal_esplanade", "lebombo"]
hdri = "veranda" if fixed else lrng.choice(HDRIS)
w = bpy.data.worlds.new("outside")
sc.world = w
w.use_nodes = True
env = w.node_tree.nodes.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(glob.glob(f"{PH}/hdri/{hdri}/*.hdr")[0])
mapping = w.node_tree.nodes.new("ShaderNodeMapping")
mapping.inputs["Rotation"].default_value[2] = 0.0 if fixed else lrng.uniform(0, 2 * math.pi)
w.node_tree.links.new(
    w.node_tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"], mapping.inputs[0]
)
w.node_tree.links.new(mapping.outputs[0], env.inputs["Vector"])
w.node_tree.links.new(env.outputs["Color"], w.node_tree.nodes["Background"].inputs["Color"])
sky = {"day": 1.6, "evening": 0.12, "night": 0.01}[LIGHT]
w.node_tree.nodes["Background"].inputs["Strength"].default_value = (
    sky if fixed else sky * lrng.uniform(0.5, 1.6)
)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.angle = math.radians(1.5)
if fixed:
    sun_dir, sun_k, sun_e = mathutils.Vector((-0.55, -0.25, -0.62)), 5200, 7.0
else:  # in through the back-wall window: azimuth around -x, elevation 12 to 60 degrees
    az, el = math.radians(lrng.uniform(-55, 55)), math.radians(lrng.uniform(12, 60))
    sun_dir = mathutils.Vector(
        (-math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), -math.sin(el))
    )
    sun_k = lrng.uniform(3500, 6000) if el < math.radians(25) else lrng.uniform(4800, 6200)
    sun_e = lrng.uniform(3.0, 9.0)
sun.data.energy = sun_e if LIGHT == "day" else 0.0
sun.data.color = kelvin_rgb(sun_k)
sun.rotation_euler = sun_dir.to_track_quat("-Z", "Y").to_euler()
COL.objects.link(sun)
portal = bpy.data.objects.new("portal", bpy.data.lights.new("portal", "AREA"))
portal.data.shape = "RECTANGLE"
portal.data.size, portal.data.size_y = WIN_Y[1] - WIN_Y[0], WIN_Z[1] - WIN_Z[0]
portal.data.cycles.is_portal = True
portal.location = (BACK + T + 0.01, sum(WIN_Y) / 2, sum(WIN_Z) / 2)
portal.rotation_euler = (0, math.radians(-90), 0)
COL.objects.link(portal)
lamp = bpy.data.objects.new("ceiling_lamp", bpy.data.lights.new("ceiling_lamp", "AREA"))
lamp.data.shape = "DISK"
base_e = {"day": 60, "evening": 40, "night": 8}[LIGHT]
if fixed:
    lamp.data.size, lamp.data.energy, lamp_k = 0.35, base_e, 2700 if LIGHT == "night" else 3000
    lamp.location = (-0.4, 0.1, CEIL - 0.02)
else:
    lamp.data.size = lrng.uniform(0.15, 0.6)
    lamp.data.energy = base_e * lrng.uniform(0.5, 1.8)
    lamp_k = lrng.uniform(2600, 4200)
    lamp.location = (lrng.uniform(-1.3, 0.3), lrng.uniform(-1.4, 1.4), CEIL - 0.02)
lamp.data.color = kelvin_rgb(lamp_k)
COL.objects.link(lamp)
extra_lights = []
if not fixed and lrng.random() < 0.45:  # LED strip under the wall cabinet: hard local light
    strip = bpy.data.objects.new("under_cabinet", bpy.data.lights.new("under_cabinet", "AREA"))
    strip.data.shape = "RECTANGLE"
    strip.data.size, strip.data.size_y = 0.03, 0.9
    strip.data.energy = {"day": 15, "evening": 15, "night": 6}[LIGHT] * lrng.uniform(0.6, 1.6)
    strip.data.color = kelvin_rgb(lrng.uniform(2700, 5000))
    strip.location = (BACK - 0.28, lrng.uniform(-0.9, -0.2), 0.60)
    COL.objects.link(strip)
    extra_lights.append("under_cabinet")
if not fixed and lrng.random() < 0.4:  # light spilling in from a doorway at one side
    door = bpy.data.objects.new("doorway", bpy.data.lights.new("doorway", "AREA"))
    door.data.shape = "RECTANGLE"
    door.data.size, door.data.size_y = 0.8, 2.0
    side = lrng.choice([-1, 1])
    door.data.energy = {"day": 80, "evening": 60, "night": 20}[LIGHT] * lrng.uniform(0.5, 1.5)
    door.data.color = kelvin_rgb(lrng.uniform(2700, 4500))
    door.location = (lrng.uniform(-1.6, -0.6), side * 2.55, 0.1)
    door.rotation_euler = (side * math.radians(90), 0, 0)
    COL.objects.link(door)
    extra_lights.append("doorway")
LIGHT_META = {
    "preset": LIGHT,
    "hdri": hdri,
    "sun_dir": [round(v, 3) for v in sun_dir],
    "sun_kelvin": round(sun_k),
    "sun_energy": round(sun.data.energy, 2),
    "lamp_xy": [round(lamp.location.x, 2), round(lamp.location.y, 2)],
    "lamp_kelvin": round(lamp_k),
    "lamp_energy": round(lamp.data.energy, 1),
    "extra": extra_lights,
}
print("LIGHTING", LIGHT_META)


# ---------------- cameras ----------------
def camera(name, loc, target, lens, dof=None):
    cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    COL.objects.link(cam)
    cam.location = loc
    cam.rotation_euler = (
        (mathutils.Vector(target) - mathutils.Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    )
    cam.data.lens = lens
    if dof:
        cam.data.dof.use_dof = True
        cam.data.dof.focus_distance = dof
        cam.data.dof.aperture_fstop = 2.8
    return cam


MARGIN = 1.4  # robot renders are pinhole with a border; sensor.py applies the calibrated distortion
views = {}
if OPT.get("views", "all") == "all":
    ego = camera("ego", (-0.62, -0.42, 0.72), (0.30, 0.05, -0.02), 24, dof=1.05)
    views["ego"] = (ego, (1280, 720))
for c in arm.get("cameras", []):
    cam = bpy.data.objects.new(c["name"], bpy.data.cameras.new(c["name"]))
    COL.objects.link(cam)
    cam.location = c["pos"]
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = c["quat_wxyz"]
    cam.data.sensor_fit = "VERTICAL"
    f_px = 240 / math.tan(math.radians(c["fovy_deg"]) / 2)
    cam.data.angle_y = 2 * math.atan(240 * MARGIN / f_px)
    cam.data.clip_start = 0.005
    views[c["name"]] = (cam, (round(640 * MARGIN), round(480 * MARGIN)))

sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dv in prefs.devices:
    dv.use = dv.type == "OPTIX"
sc.cycles.device = "GPU"
sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 8
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
# fixed camera exposure, as on the bench (locked exposure): calibrated so the overview camera's
# mean grey is about 127 / 98 / 33 for day / evening / night, spanning the EPIC-KITCHENS range
sc.view_settings.exposure = -1.5
for name, (cam, res) in views.items():
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.filepath = os.path.join(OUT, f"kitchen_{name}.png")
    bpy.ops.render.render(write_still=True)
_mp = os.path.join(OUT, "scene_meta.json")
_m = json.load(open(_mp))
_m["lighting"] = LIGHT_META
json.dump(_m, open(_mp, "w"), indent=1)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "kitchen.blend"))
print("KITCHEN done", len(placed), "footprints")
