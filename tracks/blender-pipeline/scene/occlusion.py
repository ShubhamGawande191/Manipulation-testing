"""How much of the task object each camera sees, and what hides the rest.

For the paired long-tail / in-context study the obvious confound is occlusion: a sock lying on
the target hides it, whatever its class. target_visibility() samples points on the target's
surface, keeps those facing the camera and inside its view, and casts a ray from the camera to
each: the first object hit says whether the point is visible or which object covers it.
"""

import random

import bpy

NEAR = 0.01  # m, like the renders' near clip plus margin


def _samples(meshes, n, seed=0):
    """Area-weighted random points (world) with normals on the evaluated triangles of `meshes`."""
    dg = bpy.context.evaluated_depsgraph_get()
    tris = []
    for o in meshes:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        mw = o.matrix_world
        for t in me.loop_triangles:
            a, b, c = (mw @ me.vertices[i].co for i in t.vertices)
            area = (b - a).cross(c - a).length / 2
            if area > 0:
                tris.append((area, a, b, c))
        ev.to_mesh_clear()
    rng = random.Random(seed)
    picks = rng.choices(tris, weights=[t[0] for t in tris], k=n)
    out = []
    for _area, a, b, c in picks:
        r1, r2 = rng.random(), rng.random()
        if r1 + r2 > 1:
            r1, r2 = 1 - r1, 1 - r2
        out.append((a + r1 * (b - a) + r2 * (c - a), (b - a).cross(c - a).normalized()))
    return out


def _in_view(cam, p):
    from bpy_extras.object_utils import world_to_camera_view

    co = world_to_camera_view(bpy.context.scene, cam, p)
    return 0 <= co.x <= 1 and 0 <= co.y <= 1 and co.z > 0


def target_visibility(cam, target_meshes, groups, n=600):
    """Fraction of the target's camera-facing, in-view surface that is visible, and who hides it.

    groups: {label: set of object names} (e.g. long-tail objects); a hit on another object is
    counted as 'other'. Returns dict with n_considered, visible, and a fraction per occluder group.
    """
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    own = {o.name for o in target_meshes}
    eye = cam.matrix_world.translation
    counts = {"visible": 0, "other": 0, **{g: 0 for g in groups}}
    m = 0
    for p, nrm in _samples(target_meshes, n):
        d = p - eye
        if nrm.dot(d) >= 0 or not _in_view(cam, p):
            continue  # back-facing or outside the image
        m += 1
        u = d.normalized()  # start past the lens: the wrist camera sits inside its own housing
        hit, _loc, _n, _i, ob, _mx = sc.ray_cast(
            dg, eye + u * NEAR, u, distance=d.length - NEAR + 1e-3
        )
        name = ob.name if hit else None
        if name is None or name in own:
            counts["visible"] += 1
            continue
        for g, names in groups.items():
            if name in names:
                counts[g] += 1
                break
        else:
            counts["other"] += 1
    frac = {k: round(v / m, 3) if m else None for k, v in counts.items()}
    return {"n_considered": m, **frac}
