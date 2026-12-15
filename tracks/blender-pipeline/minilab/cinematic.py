"""Cinematic render of the SO-101 twin playing the MiniLab, from a `minilab-sim export-anim` folder.

    blender -b --factory-startup -P cinematic.py -- <anim_dir> <out_dir> [res=1920x1080]
        [engine=eevee|cycles] [samples=64] [frames=a-b] [hdri=christmas_photo_studio_01]

Every moving part is keyframed from the physics (`frames.npz`): nothing is animated by hand
except the cameras. Shots cut on phrase boundaries (two bars) and include the robot's own wrist
camera. Materials follow the blender-materials / blender-realistic-style skills (PBR values,
real scale), lights the blender-lighting skill (warm key, cool rim, HDRI fill), set dressing the
blender-set-dressing skill (a few props, out of focus, never between camera and subject).
Writes PNG frames to <out_dir>/frames/; `make_film.sh` adds sound and lyrics.
"""

import glob
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1 :]
ANIM, OUT = argv[0], argv[1]
OPT = dict(a.split("=", 1) for a in argv[2:] if "=" in a)
RES = [int(v) for v in OPT.get("res", "1920x1080").split("x")]
ENGINE = OPT.get("engine", "eevee")
SAMPLES = int(OPT.get("samples", 64))
HDRI = OPT.get("hdri", "christmas_photo_studio_01")
PH = "/data/assets/polyhaven"
os.makedirs(f"{OUT}/frames", exist_ok=True)

scene_def = json.load(open(f"{ANIM}/scene.json"))
meta = json.load(open(f"{ANIM}/meta.json"))
fr = np.load(f"{ANIM}/frames.npz")
POS, QUAT, T = fr["pos"], fr["quat"], fr["t"]
FPS, N = int(meta["fps"]), len(T)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = FPS
sc.frame_start, sc.frame_end = 1, N
if "frames" in OPT:
    a, b = OPT["frames"].split("-")
    sc.frame_start, sc.frame_end = int(a), int(b)
COL = sc.collection


# ---------------------------------------------------------------- materials
def principled(
    name,
    base,
    rough=0.5,
    metal=0.0,
    coat=0.0,
    sss=0.0,
    emit=None,
    emit_strength=0.0,
    transmission=0.0,
):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*base[:3], 1.0)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Subsurface Weight"].default_value = sss
    p.inputs["Transmission Weight"].default_value = transmission
    if emit is not None:
        p.inputs["Emission Color"].default_value = (*emit, 1.0)
        p.inputs["Emission Strength"].default_value = emit_strength
    return m


def printed_plastic(name, rgb):
    """FDM-printed PLA: satin, faint layer lines as a bump along the part's z."""
    m = principled(name, rgb, rough=0.42, sss=0.05)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.bands_direction = "Z"
    wave.inputs["Scale"].default_value = 2500.0  # ~0.2 mm layers at object scale (metres)
    wave.inputs["Distortion"].default_value = 0.5
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    return m


def ph_material(name):
    path = glob.glob(f"{PH}/textures/{name}/*.blend")[0]
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        dst.materials = list(src.materials)
    return dst.materials[0]


MAT = {
    "chassis": principled("minilab_chassis", (0.035, 0.035, 0.04), rough=0.45),
    "white_key": principled("white_key", (0.86, 0.85, 0.81), rough=0.22, coat=0.3),
    "black_key": principled("black_key", (0.015, 0.015, 0.017), rough=0.28, coat=0.5),
    "knob": principled("knob_rubber", (0.03, 0.03, 0.03), rough=0.75),
    "fader": principled("fader_cap", (0.08, 0.08, 0.09), rough=0.5),
    "servo": principled("sts3215", (0.025, 0.025, 0.028), rough=0.55),
}
SONG_KEYS = {int(k) for k in meta["key_tops"]}
KEY_MAT = {}
PAD_GLOW = [(0.9, 0.08, 0.05), (0.1, 0.8, 0.2)]  # Christmas red / green backlight
_plastics = {}


def material_for(g):
    n, rgba = g["body_name"] if g["body_name"].startswith("ml_") else g["name"], g["rgba"]
    if n.startswith("ml_key_"):
        note = int(n.rsplit("_", 1)[1])
        black = sum(rgba[:3]) < 0.6
        if note in SONG_KEYS:
            if note not in KEY_MAT:
                KEY_MAT[note] = principled(
                    f"key_{note}",
                    (0.015, 0.015, 0.017) if black else (0.86, 0.85, 0.81),
                    rough=0.22,
                    coat=0.3,
                    emit=(1.0, 0.55, 0.15),
                    emit_strength=0.0,
                )
            return KEY_MAT[note]
        return MAT["black_key"] if black else MAT["white_key"]
    if n.startswith("ml_pad_"):
        i = int(n.rsplit("_", 1)[1])
        key = f"pad{i % 2}"
        if key not in _plastics:
            _plastics[key] = principled(
                key, (0.6, 0.6, 0.62), rough=0.6, sss=0.3, emit=PAD_GLOW[i % 2], emit_strength=1.5
            )
        return _plastics[key]
    if n.startswith("ml_enc"):
        return MAT["knob"]
    if n.startswith("ml_fad"):
        return MAT["fader"]
    if n.startswith("ml_"):
        return MAT["chassis"]
    mat = (g.get("material") or "").lower()
    if "sts3215" in mat or "motor" in mat or sum(rgba[:3]) < 0.25:
        return MAT["servo"]
    key = tuple(round(c, 2) for c in rgba[:3])
    if key not in _plastics:
        _plastics[key] = printed_plastic(f"pla_{len(_plastics)}", rgba)
    return _plastics[key]


# ---------------------------------------------------------------- geometry from the physics model
def mesh_object(name, verts, faces):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.validate()
    for poly in me.polygons:
        poly.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    mod = ob.modifiers.new("smooth", "WEIGHTED_NORMAL")
    mod.keep_sharp = True
    return ob


def primitive(g):
    t, s = g["type"], g["size"]
    if t == 6:  # box
        bpy.ops.mesh.primitive_cube_add(size=2)
        ob = bpy.context.object
        ob.scale = s
        bpy.ops.object.transform_apply(scale=True)
        bev = ob.modifiers.new("bevel", "BEVEL")
        bev.width, bev.segments = min(0.0008, min(s) * 0.3), 2
    elif t in (5, 3):  # cylinder, capsule (capsule approximated with rounded cylinder)
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=s[0], depth=2 * s[1])
        ob = bpy.context.object
        bev = ob.modifiers.new("bevel", "BEVEL")
        bev.width, bev.segments = min(0.0008, s[0] * 0.3), 2
    elif t == 2:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=s[0])
        ob = bpy.context.object
    else:
        return None
    bpy.ops.object.shade_smooth()
    return ob


bodies = {}


def body_empty(b, name):
    if b not in bodies:
        e = bpy.data.objects.new(f"B_{name}", None)
        e.rotation_mode = "QUATERNION"
        COL.objects.link(e)
        bodies[b] = e
    return bodies[b]


for g in scene_def["geoms"]:
    e = body_empty(g["body"], g["body_name"])
    if g["type"] == 7:
        ob = mesh_object(g["name"], g["verts"], g["faces"])
    else:
        ob = primitive(g)
        if ob is None:
            continue
        ob.name = g["name"]
    if ob.name not in COL.objects:
        COL.objects.link(ob)
    ob.parent = e
    ob.location = g["pos"]
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = g["quat"]
    ob.data.materials.clear()
    ob.data.materials.append(material_for(g))

# keyframe every body that moves; place the static ones once
for b, e in bodies.items():
    p, q = POS[:, b], QUAT[:, b]
    e.location, e.rotation_quaternion = p[0].tolist(), q[0].tolist()
    if np.ptp(p, axis=0).max() < 1e-6 and np.ptp(q, axis=0).max() < 1e-6:
        continue
    for i in range(N):
        e.location = p[i].tolist()
        e.rotation_quaternion = q[i].tolist()
        e.keyframe_insert("location", frame=i + 1)
        e.keyframe_insert("rotation_quaternion", frame=i + 1)

# the key that sounds glows warm for a moment (onsets are the emitted MIDI, not the score)
for t_on, note in meta["notes_on"]:
    mat = KEY_MAT.get(note)
    if mat is None:
        continue
    sock = mat.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"]
    for dt, val in ((-0.04, 0.0), (0.0, 4.0), (0.30, 0.0)):
        sock.default_value = val
        sock.keyframe_insert("default_value", frame=(t_on + dt) * FPS + 1)

# ---------------------------------------------------------------- desk, world, props, lights
tz = meta["keyboard_pose"]["table_z"]
bpy.ops.mesh.primitive_plane_add(size=1, location=(0.25, 0.0, tz))
desk = bpy.context.object
desk.scale = (1.6, 1.4, 1)
bpy.ops.object.transform_apply(scale=True)
desk.data.materials.append(ph_material("wood_table_001"))
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.uv.cube_project(cube_size=0.8)
bpy.ops.object.mode_set(mode="OBJECT")

world = bpy.data.worlds.new("world")
sc.world = world
world.use_nodes = True
wn = world.node_tree.nodes
env = wn.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(glob.glob(f"{PH}/hdri/{HDRI}/*.hdr")[0])
mapping = wn.new("ShaderNodeMapping")
mapping.inputs["Rotation"].default_value[2] = math.radians(float(OPT.get("hdri_rot", 140)))
tco = wn.new("ShaderNodeTexCoord")
world.node_tree.links.new(tco.outputs["Generated"], mapping.inputs["Vector"])
world.node_tree.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
world.node_tree.links.new(env.outputs["Color"], wn["Background"].inputs["Color"])
wn["Background"].inputs["Strength"].default_value = 0.6


def prop(name, loc, rot_z=0.0, scale=1.0):
    path = glob.glob(f"{PH}/models/{name}/*.blend")
    if not path:
        return
    with bpy.data.libraries.load(path[0], link=False) as (src, dst):
        dst.objects = list(src.objects)
    for ob in dst.objects:
        if ob is None or ob.type not in ("MESH", "EMPTY"):
            continue
        COL.objects.link(ob)
        if ob.parent is None:
            ob.location = Vector(loc) + Vector(ob.location) * 0
            ob.rotation_euler = Euler((0, 0, rot_z))
            ob.scale = (scale, scale, scale)


# behind the keyboard, out of focus in the close shots
prop("brass_candleholders", (0.78, 0.30, tz), 0.4)
prop("Lantern_01", (0.62, -0.42, tz), -0.6)
prop("tea_set_01", (0.05, 0.48, tz), 1.2)


def area(name, loc, target, energy, size, kelvin_rgb):
    lt = bpy.data.lights.new(name, "AREA")
    lt.energy, lt.size, lt.color = energy, size, kelvin_rgb
    ob = bpy.data.objects.new(name, lt)
    ob.location = loc
    COL.objects.link(ob)
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    return ob


area("key", (0.05, -0.55, 0.65), (0.22, 0.0, 0.0), 30, 0.5, (1.0, 0.82, 0.62))
area("rim", (0.75, 0.45, 0.45), (0.15, 0.0, 0.05), 40, 0.3, (0.65, 0.78, 1.0))
area("fill", (-0.5, 0.3, 0.4), (0.2, 0.0, 0.0), 12, 1.0, (1.0, 0.95, 0.9))

# ---------------------------------------------------------------- cameras and shots
key_xyz = {int(k): Vector(v) for k, v in meta["key_tops"].items()}
kb_c = sum(key_xyz.values(), Vector()) / len(key_xyz)
finger_body = next(b for b, e in bodies.items() if e.name.startswith("B_pinc_right_finger"))
focus_tip = bpy.data.objects.new("focus_tip", None)
COL.objects.link(focus_tip)
focus_tip.parent = bodies[finger_body]
focus_tip.location = (0.03, 0.0, 0.0)


def camera(name, lens=35.0, fstop=4.0, focus=None):
    cd = bpy.data.cameras.new(name)
    cd.lens, cd.sensor_width = lens, 36.0
    cd.dof.use_dof = focus is not None
    if focus is not None:
        cd.dof.focus_object, cd.dof.aperture_fstop = focus, fstop
    ob = bpy.data.objects.new(name, cd)
    COL.objects.link(ob)
    return ob


def aim(ob, frame, loc, target):
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    ob.keyframe_insert("location", frame=frame)
    ob.keyframe_insert("rotation_euler", frame=frame)


def f_at(t):
    return max(1, min(N, int(round(t * FPS)) + 1))


onset0 = meta["onsets"][0]
bar = 4 * 60.0 / meta["bpm"]
cuts = [0.0] + [onset0 + 2 * bar * k + 0.0 for k in range(1, 8)] + [T[-1] + 1]
shots = []

# 1 wide push-in
c = camera("S1_wide", 32, 5.6, focus=focus_tip)
aim(c, f_at(cuts[0]), (0.02 + 0.55, -0.75, 0.42), (0.18, 0.0, 0.04))
aim(c, f_at(cuts[1]), (0.10 + 0.45, -0.55, 0.32), (0.18, 0.0, 0.03))
shots.append(c)
# 2 macro on the fingertips, low and to the side, focus follows the fingertip
c = camera("S2_macro", 65, 2.8, focus=focus_tip)
aim(c, f_at(cuts[1]), kb_c + Vector((0.14, -0.22, 0.10)), kb_c + Vector((0.0, 0.0, 0.01)))
aim(c, f_at(cuts[2]), kb_c + Vector((0.12, -0.18, 0.08)), kb_c + Vector((0.0, 0.01, 0.01)))
shots.append(c)
# 3 the robot's own view: the wrist camera, carried by the arm
wrist = next(e for e in bodies.values() if e.name == "B_camera_mount")
c = camera("S3_wrist", 16, 8.0, focus=focus_tip)
c.parent = wrist
ext = OPT.get("wrist", "config/extrinsics/wrist_mount.yaml")
rows = [ln.strip("- \n") for ln in open(ext) if ln.strip().startswith("-")]
vals = [float(v) for v in rows]
R_cv = np.array(vals[:9]).reshape(3, 3)  # columns = OpenCV camera axes in camera_mount
c.location = vals[9:12]
c.rotation_mode = "QUATERNION"
c.rotation_quaternion = Matrix((R_cv @ np.diag([1.0, -1.0, -1.0])).tolist()).to_quaternion()
shots.append(c)
# 4 slow orbit around the arm at mid height
c = camera("S4_orbit", 40, 4.0, focus=focus_tip)
n_or = 8
for k in range(n_or + 1):
    t = cuts[3] + (cuts[4] - cuts[3]) * k / n_or
    a = math.radians(-120 + 60 * k / n_or)
    aim(c, f_at(t), (0.12 + 0.55 * math.cos(a), 0.55 * math.sin(a), 0.25), (0.14, 0.0, 0.08))
shots.append(c)
# 5 top-down over the keys: which key is which, readable
c = camera("S5_top", 45, 5.6, focus=focus_tip)
aim(c, f_at(cuts[4]), kb_c + Vector((0.22, 0.02, 0.32)), kb_c + Vector((-0.01, 0.0, 0.0)))
aim(c, f_at(cuts[5]), kb_c + Vector((0.20, -0.02, 0.28)), kb_c + Vector((-0.01, 0.0, 0.0)))
shots.append(c)
# 6 low across the keyboard from the high-note end
c = camera("S6_low", 50, 2.8, focus=focus_tip)
aim(c, f_at(cuts[5]), kb_c + Vector((0.06, -0.32, 0.05)), kb_c + Vector((0.0, 0.0, 0.02)))
aim(c, f_at(cuts[6]), kb_c + Vector((0.09, -0.28, 0.06)), kb_c + Vector((0.0, 0.02, 0.02)))
shots.append(c)
# 7 over the shoulder of the arm
c = camera("S7_shoulder", 40, 5.6, focus=focus_tip)
aim(c, f_at(cuts[6]), (-0.12, -0.28, 0.46), kb_c + Vector((0.0, 0.0, 0.0)))
aim(c, f_at(cuts[7]), (-0.08, 0.26, 0.44), kb_c + Vector((0.0, 0.0, 0.0)))
shots.append(c)
# 8 crane up and pull back
c = camera("S8_end", 28, 5.6, focus=focus_tip)
aim(c, f_at(cuts[7]), (0.60, -0.55, 0.25), (0.16, 0.0, 0.05))
aim(c, f_at(cuts[8]), (0.85, -0.85, 0.70), (0.16, 0.0, 0.05))
shots.append(c)

for i, cam in enumerate(shots):
    mk = sc.timeline_markers.new(cam.name, frame=f_at(cuts[i]))
    mk.camera = cam
sc.camera = shots[0]

# ---------------------------------------------------------------- render settings
r = sc.render
r.resolution_x, r.resolution_y = RES
r.resolution_percentage = 100
r.use_motion_blur = True
r.motion_blur_shutter = 0.5
r.image_settings.file_format = "PNG"
r.filepath = f"{OUT}/frames/f_"
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
if ENGINE == "cycles":
    r.engine = "CYCLES"
    sc.cycles.device = "GPU"
    sc.cycles.samples = SAMPLES
    sc.cycles.use_denoising = True
else:
    r.engine = (
        "BLENDER_EEVEE_NEXT"
        if "BLENDER_EEVEE_NEXT"
        in {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
        else "BLENDER_EEVEE"
    )
    ee = sc.eevee
    ee.taa_render_samples = SAMPLES
    for attr, val in (("use_raytracing", True), ("use_shadows", True)):
        if hasattr(ee, attr):
            setattr(ee, attr, val)
json.dump(
    {"cuts_s": cuts, "shots": [s.name for s in shots], "frames": [sc.frame_start, sc.frame_end]},
    open(f"{OUT}/shots.json", "w"),
)
bpy.ops.wm.save_as_mainfile(filepath=f"{OUT}/minilab_cinematic.blend")
if "stills" in OPT:  # spot checks: one frame per listed number, camera chosen by the markers
    for f in [int(v) for v in OPT["stills"].split(",")]:
        sc.frame_set(f)
        sc.camera = max(
            (m for m in sc.timeline_markers if m.frame <= f), key=lambda m: m.frame
        ).camera
        r.filepath = f"{OUT}/frames/still_{f:04d}.png"
        bpy.ops.render.render(write_still=True)
else:
    bpy.ops.render.render(animation=True)
