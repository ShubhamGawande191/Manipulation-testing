"""Stateless, simulation-only browser actions. No hardware backend."""

import threading
from functools import cache

import mujoco as mj
import numpy as np

from robot_manipulator.ik.analytic import AnalyticIK
from robot_manipulator.sim.model import ASSET_DIR, JOINTS, actuator_ids, joint_qpos_adr
from robot_manipulator.vision.workspace import WorkspaceCamera

LOCK = threading.Lock()
HALF = 0.012


@cache
def setup():
    spec = mj.MjSpec.from_file(str(ASSET_DIR / "scene_pinc.xml"))
    cube = spec.worldbody.add_body(name="demo_cube")
    cube.add_freejoint(name="cube_free")
    cube.add_geom(
        type=mj.mjtGeom.mjGEOM_BOX, size=[HALF] * 3, mass=0.015, friction=[1, 0.005, 0.0001]
    )
    return spec.compile(), AnalyticIK(), WorkspaceCamera.from_config()


def plan(ik, xy, floor):
    poses = []
    for i, (x, y) in enumerate(xy):
        for pitch in np.linspace(np.pi / 2, np.pi / 4, 10):
            pair = [
                ik.solve([x, y, floor + z], pitch, -np.pi / 2, margin=0.05) for z in (0.09, 0.009)
            ]
            if all(q is not None for q in pair):
                break
        else:
            raise ValueError(
                f"Marker {i + 1} at ({x * 1000:.0f}, {y * 1000:.0f}) mm has no joint solution "
                "for both hover and grasp at the tested angles. Try another point."
            )
        high, low = pair
        for label, q, grip in zip(
            (
                ["Approach", "Lower", "Close", "Lift"]
                if not i
                else ["Carry", "Lower", "Release", "Withdraw"]
            ),
            [high, low, low, high],
            ([-1.78, -1.78, -0.05, -0.05] if not i else [-0.05, -0.05, -1.78, -1.78]),
            strict=True,
        ):
            poses.append((label, np.r_[q[:5], grip]))
    return poses


def run(request):
    with LOCK:
        m, ik, cam = setup()
        floor = m.geom("floor").pos[2]

        def frame(label, q, cube=None):
            tip = ik.fk.tip(q)
            anchors = [ik.fk.d.xanchor[ik.fk.m.joint(j).id].copy() for j in JOINTS[:4]]
            return dict(
                label=label, q=q.tolist(), links=np.vstack([anchors, tip]).tolist(), cube=cube
            )

        if set(request) == {"pose"}:
            q = np.asarray(request["pose"], float)
            if (
                q.shape != (6,)
                or not np.isfinite(q).all()
                or (q < ik.lo).any()
                or (q > ik.hi).any()
            ):
                raise ValueError("Outside simulated joint limits.")
            return dict(frames=[frame("Joint preview", q)], names=JOINTS)
        if set(request) != {"workspace_px"}:
            raise ValueError("Expected workspace markers or a preview pose.")
        points = np.asarray(request["workspace_px"], float)
        if points.shape != (2, 2) or not np.all((points >= 0) & (points < cam.size)):
            raise ValueError("Invalid marker pair.")
        xy = cam.pixel_to_plane(points, floor)[:, :2]
        if np.linalg.norm(xy[0] - xy[1]) < 0.04:
            raise ValueError("Select points at least 40 mm apart.")
        poses = plan(ik, xy, floor)
        d = mj.MjData(m)
        adr = joint_qpos_adr(m)
        ids = actuator_ids(m)
        prev = poses[0][1]
        d.qpos[adr] = prev
        d.joint("cube_free").qpos[:3] = np.r_[xy[0], floor + HALF + 0.001]
        frames = []
        for label, q in poses:
            steps = max(1, int(np.max(abs(q - prev)) / 1.5 / m.opt.timestep))
            for i in range(1, steps + 1):
                d.ctrl[ids] = prev + (q - prev) * (i / steps)
                mj.mj_step(m, d)
            mj.mj_step(m, d, nstep=int(0.35 / m.opt.timestep))
            prev = q
            frames.append(frame(label, d.qpos[adr], d.joint("cube_free").qpos[:3].tolist()))
        error = np.linalg.norm(np.array(frames[-1]["cube"]) - np.r_[xy[1], floor + HALF])
        lifted = frames[3]["cube"][2] > floor + HALF + 0.035
        return dict(
            frames=frames,
            names=JOINTS,
            targets=xy.tolist(),
            lifted=bool(lifted),
            error_mm=round(error * 1000),
            placed=bool(lifted and error < 0.02),
        )
