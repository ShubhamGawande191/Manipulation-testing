"""Add target-visibility metrics to a rendered scene's scene_meta.json (no re-render).

blender -b <scene_dir>/kitchen.blend -P scene_metrics.py -- <scene_dir>/scene_meta.json

For each robot camera: the fraction of the target's camera-facing surface that is visible, and the
fractions hidden by long-tail objects, by the robot, and by anything else.
"""

import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import occlusion  # noqa: E402

meta_path = sys.argv[sys.argv.index("--") + 1]
meta = json.load(open(meta_path))
target = bpy.data.objects[meta["target"]["name"]]
tm = [o for o in target.children_recursive if o.type == "MESH"] or [target]
groups = {
    "longtail": {o.name for o in bpy.data.objects if o.name.startswith("lt_")},
    "robot": {o.name for o in bpy.data.objects if o.name.startswith("g") and o.name[1:].isdigit()},
}
groups["robot"] |= {"column", "camera_arm"}
meta["target_visibility"] = {
    cam: occlusion.target_visibility(bpy.data.objects[cam], tm, groups)
    for cam in ("workspace_cam", "wrist_cam")
    if cam in bpy.data.objects
}
json.dump(meta, open(meta_path, "w"), indent=1)
print("METRICS", os.path.dirname(meta_path), json.dumps(meta["target_visibility"]))
