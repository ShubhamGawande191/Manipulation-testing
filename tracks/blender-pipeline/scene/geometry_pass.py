"""First-hit geometry labels for the kitchen's overscanned robot cameras.

Run inside Blender. Save optical-axis depth (m, NaN for misses) and mesh IDs.
Assumes opaque geometry and matching viewport/render visibility.
"""

from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def capture(path):
    sc = bpy.context.scene
    cam = sc.camera
    c = cam.data
    r = sc.render
    if (
        c.type != "PERSP"
        or c.sensor_fit != "VERTICAL"
        or c.shift_x
        or c.shift_y
        or r.pixel_aspect_x != r.pixel_aspect_y
        or r.resolution_percentage != 100
        or r.use_border
    ):
        raise ValueError("Expected centered vertical-fit robot camera at full resolution")
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    names = [""] + sorted(o.name for o in sc.objects)
    lookup = {name: i for i, name in enumerate(names)}
    w, h = r.resolution_x, r.resolution_y
    f = h * c.lens / c.sensor_height
    origin = cam.matrix_world.translation
    rotation = cam.matrix_world.to_quaternion()
    ids = np.zeros((h, w), np.int32)
    depth = np.full((h, w), np.nan, np.float32)
    for y in range(h):
        for x in range(w):
            ray = rotation @ Vector(((x + 0.5 - w / 2) / f, (h / 2 - y - 0.5) / f, -1))
            hit, p, _, _, obj, _ = sc.ray_cast(
                graph,
                origin + ray * c.clip_start,
                ray.normalized(),
                distance=(c.clip_end - c.clip_start) * ray.length,
            )
            if hit:
                ids[y, x] = lookup[obj.name]
                depth[y, x] = (p - origin).dot(ray) / ray.length_squared
    path = Path(path)
    np.savez_compressed(
        path, depth_m=depth, object_id=ids, names=names, focal_px=f, camera=cam.name
    )
