"""Render paired previews from kitchen_counter.py's saved kitchen.blend.

blender -b kitchen.blend -P home_preview.py -- OUTPUT [camera] [seed] [samples] [labels]
Run in a fresh process. Only modifies the loaded scene in memory.
"""

import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
import realism  # noqa: E402


def residue(seed):
    """Planar dust film, wiped swath and incomplete dried cup marks, in metres."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-1.15:1.25:2400j, -0.12:0.55:670j].astype("f")
    grain = rng.random(x.shape, dtype="f")
    wipe = np.abs(y - rng.uniform(-0.15, 0.15) - 0.07 * np.sin(10 * x))
    film = (
        (
            0.08
            + 0.31 * np.clip((x - 0.33 + 0.04 * np.sin(23 * y) + 0.015 * np.sin(67 * y)) * 5, 0, 1)
            + 0.14 * x
        )
        * (0.4 + grain)
        * np.clip((wipe - 0.06) * 18, 0, 1)
    )
    film += (grain > 0.997) * 0.47
    for _ in range(5):
        cx, cy = rng.uniform([0.09, -0.46], [0.36, 0.41])
        r = np.hypot(x - cx, y - cy)
        ring = np.abs(r - rng.uniform(0.028, 0.044))
        angle = np.arctan2(y - cy, x - cx) + rng.uniform(0, 6.28)
        broken = np.clip(0.55 + 0.52 * np.sin(3 * angle) + 0.25 * np.cos(7 * angle), 0, 1)
        film += np.clip(1 - ring / 0.0024, 0, 1) * grain * broken * 0.85
    img = bpy.data.images.new(
        "Counter residue", width=x.shape[1], height=x.shape[0], float_buffer=True
    )
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.repeat(np.clip(film, 0, 1).astype("f").ravel(), 4))
    mat = bpy.data.objects["worktop"].active_material.copy()
    mat.name = "MAT_Quartz_Residue"
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tc.outputs["Generated"], tex.inputs["Vector"])
    normal = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(normal.outputs["True Normal"], sep.inputs[0])
    mask = realism._math(
        nt, "MULTIPLY", tex.outputs[0], realism._math(nt, "MAXIMUM", sep.outputs["Z"], 0)
    )
    bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    for key, color in [("Base Color", (0.24, 0.17, 0.10, 1)), ("Roughness", (0.9, 0.9, 0.9, 1))]:
        sock = bs.inputs[key]
        mix = nt.nodes.new("ShaderNodeMixRGB")
        nt.links.new(mask, mix.inputs[0])
        nt.links.new(sock.links[0].from_socket, mix.inputs[1])
        mix.inputs[2].default_value = color
        nt.links.new(mix.outputs[0], sock)
    return mat


def preview(out, camera="workspace_cam", seed="7", samples="16", mode=None):
    if mode not in (None, "labels") or (mode and camera == "ego"):
        raise ValueError("Use labels only with a robot camera")
    sc = bpy.context.scene
    objs = sc.objects
    sc.camera = objs[camera]
    sc.render.resolution_x, sc.render.resolution_y = (800, 450) if camera == "ego" else (896, 672)
    sc.render.resolution_percentage = 100
    sc.cycles.samples = int(samples)
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "OPTIX"
    sc.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"

    def render(label):
        sc.render.filepath = str(Path(out).resolve() / f"{camera}_{seed}_{label}.png")
        bpy.ops.render.render(write_still=True)

    def labels(label):
        if mode == "labels":
            from geometry_pass import capture

            capture(Path(out) / f"{camera}_{seed}_{label}.npz")

    render("original")
    sun = objs["sun"]
    sun.rotation_euler = Vector((-0.5, -0.65, -0.48)).to_track_quat("-Z", "Y").to_euler()
    sun.data.angle = math.radians(0.53)
    sun.data.energy = 9
    render("sun")
    rng = random.Random(int(seed))
    pitch = rng.uniform(0.052, 0.085)
    for z in np.arange(0.21, 0.90, pitch):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0.53, 0.70, z))
        ob = bpy.context.object
        ob.name = "Blind"
        ob.dimensions = (pitch * 0.49, 0.70, 0.003)
        ob.data.materials.append(objs["sill"].active_material)
    render("blinds")
    labels("blinds")
    objs["worktop"].active_material = residue(int(seed))
    render("blinds_residue")
    sun.data.energy = 0
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.025
    lamp = objs["ceiling_lamp"]
    lamp.data.size = 0.12
    lamp.data.color = (1, 0.46, 0.18)
    lamp.data.energy = 38
    render("lamp_residue")
    labels("lamp_residue")


preview(*sys.argv[sys.argv.index("--") + 1 :])
