"""Real-world imperfections for Blender scenes: wear, dirt, smudges, crumbs, spills, cables, paper.

All procedural (no extra assets), seeded, and applied after the scene is built:
- add_wear(material, grime, smudge): darkens crevices by ambient occlusion with noisy grime, adds
  roughness smudges/wipe marks (visible in reflections, the usual tell of a clean CG surface), and
  dulls edges. Works whether the Principled inputs are textured or plain.
- worktop_dirt(material): dried water spots (matte rings), faint tea/coffee stains.
- crumbs(), spill(), cable(), towel(), receipt(): small objects people leave on counters.
"""

import math
import random

import bpy
import mathutils


def _src(nt, sock, default_node):
    """Socket feeding `sock`, or a constant node holding its default value."""
    if sock.is_linked:
        return sock.links[0].from_socket
    n = nt.nodes.new(default_node)
    if default_node == "ShaderNodeRGB":
        n.outputs[0].default_value = sock.default_value
    else:
        n.outputs[0].default_value = sock.default_value
    return n.outputs[0]


def _noise(nt, scale, detail=6.0, rough=0.6, w=None):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    return n.outputs["Fac"]


def _ramp(nt, fac, lo, hi):
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = lo
    mr.inputs["From Max"].default_value = hi
    nt.links.new(fac, mr.inputs["Value"])
    return mr.outputs["Result"]


def _math(nt, op, a, b):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    for i, x in enumerate((a, b)):
        if isinstance(x, (int, float)):
            n.inputs[i].default_value = x
        else:
            nt.links.new(x, n.inputs[i])
    return n.outputs[0]


def add_wear(mat, grime=0.6, smudge=0.12, grime_rgb=(0.23, 0.19, 0.14), scale=1.0):
    """Insert crevice grime and roughness smudges in front of every Principled BSDF of `mat`."""
    if mat is None or not mat.use_nodes or mat.get("worn"):
        return
    nt = mat.node_tree
    for b in [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.inputs["Distance"].default_value = 0.03 * scale
        cav = _math(nt, "SUBTRACT", 1.0, ao.outputs["AO"])  # 1 in crevices
        blot = _ramp(nt, _noise(nt, 18 / scale), 0.45, 0.75)
        mask = _math(
            nt, "MULTIPLY", _math(nt, "ADD", cav, _math(nt, "MULTIPLY", blot, 0.25)), grime
        )
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        nt.links.new(_math(nt, "MINIMUM", mask, 1.0), mix.inputs["Factor"])
        nt.links.new(_src(nt, b.inputs["Base Color"], "ShaderNodeRGB"), mix.inputs["A"])
        mix.inputs["B"].default_value = (*grime_rgb, 1)
        nt.links.new(mix.outputs["Result"], b.inputs["Base Color"])
        # smudges and wipe marks: stretched low-frequency noise on roughness
        sm = _ramp(nt, _noise(nt, 3.5 / scale, detail=8, rough=0.7), 0.35, 0.8)
        r = _math(
            nt,
            "ADD",
            _src(nt, b.inputs["Roughness"], "ShaderNodeValue"),
            _math(nt, "MULTIPLY", sm, smudge),
        )
        nt.links.new(_math(nt, "MINIMUM", r, 1.0), b.inputs["Roughness"])
    mat["worn"] = True


def worktop_dirt(mat, seed=0):
    """Dried water spots (matte voronoi rings) and faint brown stains on a worktop material."""
    nt = mat.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 9.0
    vor.voronoi_dimensions = "4D"  # W exists only in 4D
    vor.inputs["W"].default_value = seed
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    ring = _ramp(nt, vor.outputs["Distance"], 0.03, 0.0)  # thin rings at cell edges
    sparse = _ramp(nt, _noise(nt, 2.2), 0.58, 0.66)  # only in a few patches
    spots = _math(nt, "MULTIPLY", ring, sparse)
    r = _math(
        nt,
        "ADD",
        _src(nt, b.inputs["Roughness"], "ShaderNodeValue"),
        _math(nt, "MULTIPLY", spots, 0.35),
    )
    nt.links.new(r, b.inputs["Roughness"])
    stain = _math(nt, "MULTIPLY", _ramp(nt, _noise(nt, 1.3, detail=3), 0.66, 0.72), 0.35)
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(stain, mix.inputs["Factor"])
    nt.links.new(_src(nt, b.inputs["Base Color"], "ShaderNodeRGB"), mix.inputs["A"])
    mix.inputs["B"].default_value = (0.42, 0.28, 0.16, 1)
    nt.links.new(mix.outputs["Result"], b.inputs["Base Color"])


def _mat(name, rgb, rough, transmission=0.0, ior=1.45, subsurface=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Transmission Weight"].default_value = transmission
    b.inputs["IOR"].default_value = ior
    b.inputs["Subsurface Weight"].default_value = subsurface
    return m


def crumbs(center, radius, n, seed=0, rgb=(0.55, 0.36, 0.16), size=(0.0006, 0.0025)):
    """n flattened little rocks scattered around `center` (x, y) on the plane z=0, one mesh."""
    rng = random.Random(seed)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=1)
    proto = bpy.context.object
    me = bpy.data.meshes.new("crumbs")
    verts, faces = [], []
    pv = [v.co.copy() for v in proto.data.vertices]
    pf = [tuple(p.vertices) for p in proto.data.polygons]
    for _ in range(n):
        r = radius * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        s = rng.uniform(*size)
        c = mathutils.Vector((center[0] + r * math.cos(a), center[1] + r * math.sin(a), 0.4 * s))
        rot = mathutils.Euler([rng.uniform(0, 6.3) for _ in range(3)]).to_matrix()
        k = len(verts)
        for v in pv:
            w = rot @ mathutils.Vector((v.x * s * rng.uniform(0.7, 1.3), v.y * s, v.z * s * 0.55))
            verts.append(c + w)
        faces += [tuple(k + i for i in f) for f in pf]
    bpy.data.objects.remove(proto)
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new("crumbs", me)
    ob.data.materials.append(_mat("crumb", rgb, 0.8, subsurface=0.1))
    bpy.context.scene.collection.objects.link(ob)
    return ob


def spill(center, radius, seed=0):
    """A thin irregular water puddle (1 mm), refractive and glossy."""
    rng = random.Random(seed)
    k = 48
    pts = []
    for i in range(k):
        a = 2 * math.pi * i / k
        rr = radius * (
            1 + 0.25 * math.sin(3 * a + rng.random()) + 0.12 * math.sin(7 * a + rng.random())
        )
        pts.append((center[0] + rr * math.cos(a), center[1] + rr * math.sin(a)))
    verts = [(x, y, 0.0002) for x, y in pts] + [(x, y, 0.0012) for x, y in pts]
    faces = [tuple(range(k))[::-1], tuple(range(k, 2 * k))]
    faces += [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]
    me = bpy.data.meshes.new("spill")
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new("spill", me)
    ob.data.materials.append(_mat("water", (1, 1, 1), 0.02, transmission=1.0, ior=1.33))
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _catmull(points, per=24):
    """Dense Catmull-Rom samples through the control points (endpoints repeated)."""
    P = [mathutils.Vector(p) for p in points]
    P = [P[0]] + P + [P[-1]]
    out = []
    for k in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[k - 1], P[k], P[k + 1], P[k + 2]
        for t in [i / per for i in range(per)]:
            out.append(
                0.5
                * (
                    2 * p1
                    + (p2 - p0) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                    + (3 * p1 - p0 - 3 * p2 + p3) * t**3
                )
            )
    out.append(P[-2])
    return out


def obstacle_tree(objects):
    """One BVH in world coordinates over the evaluated meshes of `objects`."""
    from mathutils.bvhtree import BVHTree

    dg = bpy.context.evaluated_depsgraph_get()
    verts, polys = [], []
    for ob in objects:
        if ob.type != "MESH":
            continue
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        off = len(verts)
        verts += [ob.matrix_world @ v.co for v in me.vertices]
        polys += [[off + i for i in p.vertices] for p in me.polygons]
        ev.to_mesh_clear()
    return BVHTree.FromPolygons(verts, polys)


def _inside(tree, p):
    """Ray parity along +z (offset to avoid edges): odd number of crossings = inside."""
    d = mathutils.Vector((0.013, 0.007, 1.0)).normalized()
    o, n = p.copy(), 0
    for _ in range(64):
        loc, _nrm, _i, _dist = tree.ray_cast(o, d)
        if loc is None:
            break
        n += 1
        o = loc + d * 1e-5
    return n % 2 == 1


def cable(points, radius=0.0022, rgb=(0.02, 0.02, 0.02), name="cable", tree=None):
    """A cable through `points`, pushed out of every solid in `tree` so it lies on surfaces."""
    pts = _catmull(points)
    if tree is not None:
        for _ in range(12):
            pts = (
                [pts[0]]
                + [
                    0.25 * pts[k - 1] + 0.5 * pts[k] + 0.25 * pts[k + 1]
                    for k in range(1, len(pts) - 1)
                ]
                + [pts[-1]]
            )
            for k in range(1, len(pts) - 1):
                p = pts[k]
                loc, _n, _i, dist = tree.find_nearest(p)
                if loc is None:
                    continue
                if _inside(tree, p):
                    pts[k] = loc + (loc - p).normalized() * radius * 1.05 if dist > 1e-7 else loc
                elif dist < radius:
                    pts[k] = loc + (p - loc).normalized() * radius * 1.05
        bad = sum(_inside(tree, p) for p in pts[1:-1])
        print(f"CABLE {name}: {len(pts)} samples, {bad} inside a solid after projection")
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 4
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for sp_pt, p in zip(sp.points, pts):
        sp_pt.co = (p.x, p.y, p.z, 1.0)
    ob = bpy.data.objects.new(name, cu)
    ob.data.materials.append(_mat(name + "_rubber", rgb, 0.55))
    bpy.context.scene.collection.objects.link(ob)
    return ob


def towel(loc, yaw, fabric_mat, size=(0.26, 0.17, 0.012)):
    """A folded tea towel: soft box with bevelled, slightly lumpy edges."""
    bpy.ops.mesh.primitive_cube_add(size=1, location=(loc[0], loc[1], size[2] / 2))
    ob = bpy.context.object
    ob.name = "tea_towel"
    ob.scale = size
    ob.rotation_euler.z = yaw
    bpy.ops.object.transform_apply(scale=True)
    bev = ob.modifiers.new("bevel", "BEVEL")
    bev.width = 0.004
    bev.segments = 3
    sub = ob.modifiers.new("sub", "SUBSURF")
    sub.levels = sub.render_levels = 3
    tex = bpy.data.textures.new("lumps", "CLOUDS")
    tex.noise_scale = 0.05
    disp = ob.modifiers.new("lumps", "DISPLACE")
    disp.texture = tex
    disp.strength = 0.0025
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.cube_project(cube_size=0.4)
    bpy.ops.object.mode_set(mode="OBJECT")
    ob.data.materials.append(fabric_mat)
    return ob


def receipt(loc, yaw, length=0.16, width=0.058):
    """A curled paper receipt lying on the counter."""
    bpy.ops.mesh.primitive_plane_add(size=1, location=(loc[0], loc[1], 0.0004))
    ob = bpy.context.object
    ob.name = "receipt"
    ob.scale = (length, width, 1)
    ob.rotation_euler.z = yaw
    bpy.ops.object.transform_apply(scale=True)
    sub = ob.modifiers.new("sub", "SUBSURF")
    sub.subdivision_type = "SIMPLE"
    sub.levels = sub.render_levels = 4
    bend = ob.modifiers.new("curl", "SIMPLE_DEFORM")
    bend.deform_method = "BEND"
    bend.angle = math.radians(35)
    bend.deform_axis = "Y"
    ob.modifiers.new("thick", "SOLIDIFY").thickness = 0.0002
    ob.data.materials.append(_mat("paper", (0.93, 0.92, 0.88), 0.85, subsurface=0.05))
    return ob
