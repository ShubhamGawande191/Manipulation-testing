"""What does the wrist camera see from different starting poses? (twin only)

MUJOCO_GL=egl uv run python tracks/start-poses/start_poses.py
"""

import os
from multiprocessing import get_context

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

from robot_manipulator.sim.envs import cube_place as cp
from robot_manipulator.sim.model import apply_joint_couplings

POSES, SCENES = 240, 20
W = {}  # one twin per worker


def start_worker() -> None:
    env = cp.CubePlaceEnv(cp.CubeDR(enabled=False))
    env.reset(seed=1)
    renderer = mujoco.Renderer(env.model, 60, 80)
    renderer.enable_segmentation_rendering()
    W.update(env=env, renderer=renderer, cam=env.model.camera("wrist_cam").id)


def put(q: np.ndarray, cube) -> None:
    env, d = W["env"], W["env"].data
    d.qpos[env.be._qpos[:5]], d.qpos[env.be._qpos[5]] = q[:5], cp.GRIP_OPEN
    d.qpos[env._qa : env._qa + 7] = [*cube, cp.TABLE_Z + cp.SIDE / 2, 1, 0, 0, 0]
    apply_joint_couplings(env.model, d)
    mujoco.mj_forward(env.model, d)


def sample(seed: int) -> list[tuple[float, np.ndarray]]:
    """Random joint angles that keep the fingertip over the table, touch nothing and hold the
    picture upright: (camera angle below the horizon in degrees, joints)."""
    env, r, found = W["env"], np.random.default_rng(seed), []
    for _ in range(4000):
        q = env.q_ready.copy()
        q[0] += r.uniform(-0.6, 0.6)
        q[1:4] = r.uniform(env.lo[1:4], env.hi[1:4])
        q[4] += r.uniform(-0.5, 0.5)
        x, y, z = env.ik.fk.tip(q)
        if not (0.06 < z - cp.TABLE_Z < 0.28 and 0.08 < x < 0.34 and abs(y) < 0.2):
            continue
        put(q, (-0.5, 0.5))  # the cube out of the way
        d = env.data
        if any(c.dist < 0 and env._geom not in (c.geom1, c.geom2) for c in d.contact):
            continue
        axes = d.cam_xmat[W["cam"]].reshape(3, 3)
        if axes[2, 1] > -0.1:
            found.append((float(np.degrees(np.arcsin(axes[2, 2]))), q))
    return found


def seen(job) -> float:
    """Share of scenes in which the wrist picture shows the cube (3 of 80 x 60 pixels or more)."""
    q, cubes = job
    hits = 0
    for cube in cubes:
        put(q, cube)
        W["renderer"].update_scene(W["env"].data, camera="wrist_cam")
        s = W["renderer"].render()
        mine = (s[..., 0] == W["env"]._geom) & (s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        hits += mine.sum() >= 3
    return hits / len(cubes)


def main() -> None:
    r = np.random.default_rng(48992)
    cubes = [(r.uniform(*cp.AREA_X), r.uniform(*cp.AREA_Y)) for _ in range(SCENES)]
    with get_context("spawn").Pool(4, start_worker) as pool:
        found = sum(pool.map(sample, [11, 12, 13, 14], chunksize=1), [])
        found = [found[i] for i in r.permutation(len(found))[:POSES]]
        share = np.array(pool.map(seen, [(q, cubes) for _, q in found], chunksize=5))
    angle = np.array([a for a, _ in found])
    print("| camera below the horizon | poses | cube in view | see it in 90 % of scenes | never |")
    print("|---|---|---|---|---|")
    for lo, hi in ((-90, 30), (30, 45), (45, 60), (60, 75), (75, 90)):
        s = share[(angle >= lo) & (angle < hi)]
        print(
            f"| {lo} to {hi} deg | {len(s)} | {100 * s.mean():.0f} % "
            f"| {(s >= 0.9).sum()} | {(s == 0).sum()} |"
        )


if __name__ == "__main__":
    main()
