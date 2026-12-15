"""Dump the posed follower arm, its camera rig and cameras from a MuJoCo scene to JSON for Blender.

uv run python dump_arm.py src/robot_manipulator/sim/assets/so101/scene_bench.xml arm.json

Exports visual meshes of the follower (bodies under `base`; the leader arm is skipped), the
fixed box geoms of the camera rig (column, camera arm), and every camera with its world pose and
vertical field of view. MuJoCo and Blender cameras both look along -Z with +Y up, so the camera
quaternion carries over unchanged.
"""

import json
import sys

import mujoco
import numpy as np

xml, out = sys.argv[1], sys.argv[2]
m = mujoco.MjModel.from_xml_path(xml)
d = mujoco.MjData(m)
POSE = {
    "shoulder_pan": 0.25,
    "shoulder_lift": -0.6,
    "elbow_flex": 0.9,
    "wrist_flex": 0.7,
    "wrist_roll": 0.0,
    "gripper": 0.6,
}
for name, v in POSE.items():
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    if j >= 0:
        d.qpos[m.jnt_qposadr[j]] = v
mujoco.mj_forward(m, d)

base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")


def under_base(b):
    while b > 0:
        if b == base:
            return True
        b = m.body_parentid[b]
    return False


def quat_of(xmat):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, xmat)
    return q.tolist()


geoms, boxes = [], []
for g in range(m.ngeom):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"g{g}"
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] == 0:
        if not under_base(m.geom_bodyid[g]):
            continue
        mid = m.geom_dataid[g]
        f = m.mesh_pathadr[mid]
        path = bytes(m.paths[f:]).split(b"\0")[0].decode()
        v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        geoms.append(
            {
                "name": name,
                "file": path,
                "pos": d.geom_xpos[g].tolist(),
                "quat_wxyz": quat_of(d.geom_xmat[g]),
                "verts": m.mesh_vert[v0 : v0 + nv].tolist(),
                "faces": m.mesh_face[f0 : f0 + nf].tolist(),
            }
        )
    elif name in ("column", "camera_arm"):
        boxes.append(
            {"name": name, "pos": d.geom_xpos[g].tolist(), "half": m.geom_size[g].tolist()}
        )

cams = []
for c in range(m.ncam):
    cams.append(
        {
            "name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, c),
            "pos": d.cam_xpos[c].tolist(),
            "quat_wxyz": quat_of(d.cam_xmat[c]),
            "fovy_deg": float(m.cam_fovy[c]),
        }
    )
json.dump({"joints": POSE, "geoms": geoms, "boxes": boxes, "cameras": cams}, open(out, "w"))
print(len(geoms), "meshes,", len(boxes), "rig boxes, cameras:", [c["name"] for c in cams])
