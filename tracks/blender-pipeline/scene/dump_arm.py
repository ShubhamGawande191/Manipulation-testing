"""Dump world poses of the SO-101 visual mesh geoms (MuJoCo) to JSON for Blender."""

import json
import sys

import mujoco
import numpy as np

xml, out = sys.argv[1], sys.argv[2]
m = mujoco.MjModel.from_xml_path(xml)
d = mujoco.MjData(m)
q = {
    "shoulder_pan": 0.25,
    "shoulder_lift": -0.6,
    "elbow_flex": 0.9,
    "wrist_flex": 0.7,
    "wrist_roll": 0.0,
    "gripper": 0.6,
}
for name, v in q.items():
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    if j >= 0:
        d.qpos[m.jnt_qposadr[j]] = v
mujoco.mj_forward(m, d)
geoms = []
for g in range(m.ngeom):
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] != 0:
        continue  # visual meshes only
    mid = m.geom_dataid[g]
    f = m.mesh_pathadr[mid]
    path = bytes(m.paths[f:]).split(b"\0")[0].decode()
    R = d.geom_xmat[g].reshape(3, 3)
    qt = np.zeros(4)
    mujoco.mju_mat2Quat(qt, d.geom_xmat[g])
    # mesh vertices in MuJoCo are re-centred; send the compiled vertices instead of the STL
    v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
    geoms.append(
        {
            "name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"g{g}",
            "file": path,
            "pos": d.geom_xpos[g].tolist(),
            "quat_wxyz": qt.tolist(),
            "rgba": m.geom_rgba[g].tolist(),
            "verts": m.mesh_vert[v0 : v0 + nv].tolist(),
            "faces": m.mesh_face[f0 : f0 + nf].tolist(),
        }
    )
json.dump({"joints": q, "geoms": geoms}, open(out, "w"))
print(len(geoms), "visual mesh geoms;", sum(len(g["faces"]) for g in geoms), "faces")
