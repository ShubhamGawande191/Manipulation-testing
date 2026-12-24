"""The leader in the bench scene is the stock arm at its stow pose, and it is solid."""

import mujoco
import numpy as np
import yaml

from robot_manipulator.profile import REPO
from robot_manipulator.sim.model import JOINTS, joint_qpos_adr, load_model


def _meshes(m, d, geoms):
    """Centre of the vertices of every mesh geom in ``geoms``, world frame."""
    out = []
    for g in geoms:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i] : m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            out.append((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]).mean(0))
    return np.array(out)


def test_leader_parts_are_where_the_joints_put_them():
    """Mesh offsets were applied twice: parts lay 2-65 mm off and the arm looked like a heap."""
    bench, arm = load_model("scene_bench.xml"), load_model("scene.xml")
    db, da = mujoco.MjData(bench), mujoco.MjData(arm)
    pose = yaml.safe_load((REPO / "config" / "leader_stow.yaml").read_text())["stow_pose_deg"]
    da.qpos[joint_qpos_adr(arm, JOINTS)[:5]] = np.radians(pose[:5])
    mujoco.mj_forward(bench, db)
    mujoco.mj_forward(arm, da)
    body = bench.body("leader")
    got = _meshes(bench, db, [g for g in range(bench.ngeom) if bench.geom_bodyid[g] == body.id])
    want = _meshes(arm, da, [g for g in range(arm.ngeom) if arm.geom_bodyid[g]])
    assert len(got) == len(want) > 15
    assert np.abs(got - body.pos - want).max() < 1e-4


def test_leader_is_solid():
    m = load_model("scene_bench.xml")
    leader = m.geom_bodyid == m.body("leader").id
    assert np.sum(leader & (m.geom_contype > 0)) > 10
