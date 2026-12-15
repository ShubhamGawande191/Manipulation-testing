"""Out-of-place objects for long-tail scenes: things people leave where a robot does not expect.

Clean robot datasets almost never contain a sock on the counter, a phone beside the target, a
crumpled napkin on top of a box or a hair tie in the gripper's path. These procedural objects (no
assets, seeded) are dropped into the workspace by `scatter`, which also writes what it placed, how
(free / near the target / on top of another object) and the distance to the target, so a policy's
failures can later be explained by the anomaly that caused them.

Every object is a single mesh at the origin with its lowest point at z = 0, tagged with
ob["longtail"] (class) and ob["density"] (kg/m^3, for the physics settle).
"""

import math

import bpy
import mathutils
from realism import _mat, add_wear


def _finish(ob, cls, density, mat):
    ob.data.materials.append(mat)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    zmin = min((ob.matrix_world @ v.co).z for v in me.vertices)
    ev.to_mesh_clear()
    ob.location.z -= zmin
    ob["longtail"] = cls
    ob["density"] = density
    return ob


def _clouds(ob, scale, strength, name):
    tex = bpy.data.textures.new(name, "CLOUDS")
    tex.noise_scale = scale
    d = ob.modifiers.new(name, "DISPLACE")
    d.texture = tex
    d.strength = strength
    return d


def sock(rng):
    """A worn sock lying flat: flattened tube bent at the heel, knit stripes, a little lumpy."""
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.034, depth=0.24)
    ob = bpy.context.object
    ob.name = "sock"
    ob.rotation_euler.y = math.pi / 2
    bpy.ops.object.transform_apply(rotation=True)
    ob.scale = (1, 1, 0.28)
    bpy.ops.object.transform_apply(scale=True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=6)
    bpy.ops.object.mode_set(mode="OBJECT")
    bend = ob.modifiers.new("heel", "SIMPLE_DEFORM")
    bend.deform_method = "BEND"
    bend.deform_axis = "Z"
    bend.angle = math.radians(rng.uniform(50, 100))
    ob.modifiers.new("soft", "SUBSURF").levels = 2
    _clouds(ob, 0.03, 0.004, "sock_lumps")
    m = _mat("sock_knit", (0, 0, 0), 0.95)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = rng.uniform(4, 14)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    palette = [(0.05, 0.05, 0.06), (0.75, 0.74, 0.70), (0.10, 0.16, 0.35), (0.45, 0.08, 0.08)]
    c1, c2 = rng.sample(palette, 2)
    ramp.color_ramp.elements[0].color = (*c1, 1)
    ramp.color_ramp.elements[1].color = (*c2, 1)
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[1].position = rng.uniform(0.5, 0.85)
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Sheen Weight"].default_value = 0.6
    return _finish(ob, "sock", 250, m)


def phone(rng):
    """A smartphone face up or down: rounded slab, glossy black glass with fingerprints."""
    bpy.ops.mesh.primitive_cube_add(size=1)
    ob = bpy.context.object
    ob.name = "phone"
    ob.scale = (0.075, 0.155, 0.0085)
    bpy.ops.object.transform_apply(scale=True)
    bev = ob.modifiers.new("round", "BEVEL")
    bev.width = 0.004
    bev.segments = 4
    face_up = rng.random() < 0.6
    m = (
        _mat("phone_glass", (0.01, 0.01, 0.012), 0.06)
        if face_up
        else _mat(
            "phone_case", rng.choice([(0.05, 0.05, 0.05), (0.6, 0.15, 0.2), (0.2, 0.35, 0.5)]), 0.5
        )
    )
    add_wear(m, grime=0.1, smudge=0.35, scale=0.3)
    return _finish(ob, "phone", 1100, m)


def crumpled(rng, kind="napkin"):
    """Crumpled paper napkin / kitchen roll / receipt ball."""
    size = {"napkin": 0.035, "paper_ball": 0.028}[kind]
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=size)
    ob = bpy.context.object
    ob.name = kind
    ob.scale = (1, rng.uniform(0.8, 1.2), rng.uniform(0.5, 0.8))
    bpy.ops.object.transform_apply(scale=True)
    tex = bpy.data.textures.new(kind + "_crease", "VORONOI")
    tex.noise_scale = 0.012
    d = ob.modifiers.new("crease", "DISPLACE")
    d.texture = tex
    d.strength = size * 0.5
    _clouds(ob, 0.02, size * 0.25, kind + "_lumps")
    rgb = (0.94, 0.93, 0.90) if kind == "napkin" else (0.88, 0.86, 0.80)
    return _finish(ob, kind, 120, _mat(kind + "_paper", rgb, 0.9, subsurface=0.1))


def plastic_bag(rng):
    """A crumpled thin plastic bag, translucent."""
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=0.07)
    ob = bpy.context.object
    ob.name = "plastic_bag"
    ob.scale = (1.3, 1.0, 0.3)
    bpy.ops.object.transform_apply(scale=True)
    _clouds(ob, 0.025, 0.03, "bag_folds")
    rgb = rng.choice([(0.92, 0.92, 0.92), (0.25, 0.45, 0.85), (0.9, 0.85, 0.3)])
    return _finish(ob, "plastic_bag", 60, _mat("bag_film", rgb, 0.25, transmission=0.55, ior=1.5))


def hair_tie(rng):
    bpy.ops.mesh.primitive_torus_add(major_radius=0.014, minor_radius=0.0025)
    ob = bpy.context.object
    ob.name = "hair_tie"
    ob.scale = (1, rng.uniform(0.7, 1.0), 1)
    rgb = rng.choice([(0.02, 0.02, 0.02), (0.55, 0.1, 0.3), (0.6, 0.5, 0.4)])
    return _finish(ob, "hair_tie", 1100, _mat("elastic", rgb, 0.7))


def pen(rng):
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.0048, depth=0.142)
    ob = bpy.context.object
    ob.name = "pen"
    ob.rotation_euler.y = math.pi / 2
    bpy.ops.object.transform_apply(rotation=True)
    rgb = rng.choice([(0.05, 0.1, 0.5), (0.02, 0.02, 0.02), (0.85, 0.85, 0.85), (0.7, 0.1, 0.1)])
    return _finish(ob, "pen", 1000, _mat("pen_plastic", rgb, 0.35))


def coins(rng, n=3):
    """A few coins in one mesh, scattered within 4 cm."""
    me = bpy.data.meshes.new("coins")
    import bmesh

    bm = bmesh.new()
    for _ in range(n):
        r = rng.uniform(0.0095, 0.0125)
        geom = bmesh.ops.create_cone(
            bm, cap_ends=True, segments=24, radius1=r, radius2=r, depth=0.0018
        )
        off = mathutils.Vector((rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 0.0009))
        bmesh.ops.translate(bm, verts=geom["verts"], vec=off)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("coins", me)
    bpy.context.scene.collection.objects.link(ob)
    m = _mat("coin_metal", (0.8, 0.62, 0.35), 0.3)
    m.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 1.0
    add_wear(m, grime=0.6, smudge=0.2, scale=0.2)
    return _finish(ob, "coins", 7500, m)


MAKERS = {
    "sock": sock,
    "phone": phone,
    "napkin": lambda r: crumpled(r, "napkin"),
    "paper_ball": lambda r: crumpled(r, "paper_ball"),
    "plastic_bag": plastic_bag,
    "hair_tie": hair_tie,
    "pen": pen,
    "coins": coins,
}


def scatter(rng, k, region, target, placed, tops, blockers=(), modes=("free", "near", "on_top")):
    """Place k long-tail objects in the robot's workspace.

    region: (x0, x1, y0, y1) reachable counter area; target: (x, y, r) of the task object;
    placed: (x, y, r) footprints to avoid for 'free'/'near'; tops: (x, y, z_top, r, name) of
    objects that 'on_top' may land on (the highest one under the new object sets its height);
    blockers: (x, y, z) points of things above the counter (the posed arm) to keep clear of.
    Footprints are circumscribed circles here: physics needs no overlap, unlike rendering.
    Returns a list of (object, metadata dict).
    """
    out = []
    for i in range(k):
        cls = rng.choice(list(MAKERS))
        ob = MAKERS[cls](rng)
        ob.name = f"lt_{i}_{cls}"
        ob.rotation_euler.z = rng.uniform(0, 2 * math.pi)
        bpy.context.view_layer.update()
        dims = ob.dimensions
        r = 0.5 * math.hypot(dims.x, dims.y) + 0.003
        h = dims.z
        mode = rng.choice(modes) if tops else rng.choice([m for m in modes if m != "on_top"])
        z, on = 0.0, None
        for _ in range(200):
            if mode == "near":  # 0.5 to 4 cm gap from the target's footprint
                a, d = rng.uniform(0, 2 * math.pi), target[2] + r + rng.uniform(0.005, 0.04)
                x, y = target[0] + d * math.cos(a), target[1] + d * math.sin(a)
            elif mode == "on_top":
                x, y, _z, _r, on = rng.choice(tops)
                x, y = x + rng.uniform(-0.01, 0.01), y + rng.uniform(-0.01, 0.01)
                under = [t[2] for t in tops if math.hypot(x - t[0], y - t[1]) < r + t[3]]
                z = max(under) + 0.008
                if all(
                    math.hypot(x - bx, y - by) > r or bz > z + h + 0.01 for bx, by, bz in blockers
                ):
                    break
                continue
            else:
                x, y = rng.uniform(region[0], region[1]), rng.uniform(region[2], region[3])
            if any(math.hypot(x - bx, y - by) < r and bz < h + 0.01 for bx, by, bz in blockers):
                continue
            if mode == "free" and math.hypot(x - target[0], y - target[1]) < target[2] + r:
                continue
            if region[0] <= x <= region[1] and region[2] <= y <= region[3]:
                if all(math.hypot(x - px, y - py) >= r + pr for px, py, pr in placed):
                    break
        else:
            bpy.data.objects.remove(ob)
            print("LONGTAIL skip", cls, mode)
            continue
        ob.location.x, ob.location.y = x, y
        ob.location.z += z
        if mode != "on_top":
            placed.append((x, y, r))
        tops.append((x, y, z + h, r, ob.name))  # later objects can land on this one
        meta = {
            "name": ob.name,
            "class": cls,
            "mode": mode,
            "on": on,
            "xy": [round(x, 3), round(y, 3)],
            "dist_to_target": round(math.hypot(x - target[0], y - target[1]), 3),
        }
        print("LONGTAIL", meta)
        out.append((ob, meta))
    return out
