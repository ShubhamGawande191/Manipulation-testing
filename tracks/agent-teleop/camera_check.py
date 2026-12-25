"""Issue 005: two cameras disagree about the cube. Which one has moved? Turn the wrist and see.

    MUJOCO_GL=egl uv run python tracks/agent-teleop/camera_check.py --start 74000 --n 20

Uses only what the real arm has: both pictures, both calibrations and its joint angles.
"""

import argparse
import copy
from multiprocessing import get_context

import cv2
import mujoco
import numpy as np

from robot_manipulator.assistant.teleop import Session, SimScene
from robot_manipulator.eval.stats import fmt_rate
from robot_manipulator.sim.envs.cube_place import SIDE, TABLE_Z
from robot_manipulator.sim.model import apply_joint_couplings
from robot_manipulator.vision.cube import find_cubes

TURNS = (20, 65, 110, 155)
MOVED = 10.0  # mm


class WristView:
    """Wrist pixel to table point, by the calibrated mount and the measured joint angles."""

    def __init__(self, env):
        self.m, self.d = copy.copy(env.model), mujoco.MjData(env.model)  # before anything moved
        self.qpos, self.cam = env.be._qpos, self.m.camera("wrist_cam").id

    def pose(self, q):
        self.d.qpos[self.qpos] = q
        apply_joint_couplings(self.m, self.d)
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        return self.d.cam_xpos[self.cam].copy(), self.d.cam_xmat[self.cam].reshape(3, 3).copy()

    def point(self, px, shape, q, z):
        pos, axes = self.pose(q)
        f = shape[0] / 2 / np.tan(np.radians(self.m.cam_fovy[self.cam]) / 2)
        ray = axes @ [(px[0] - shape[1] / 2 + 0.5) / f, -(px[1] - shape[0] / 2 + 0.5) / f, -1.0]
        return (pos + ray * (z - pos[2]) / ray[2])[:2], np.arctan2(axes[1, 0], axes[0, 0])


def dark_blob(bgr):
    """Centre of the cube in the wrist picture: dark, and not cut by the edge as the fingers are."""
    mask = (bgr.max(axis=2) < 60).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    h, w = mask.shape
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        inside = x > 1 and y > 1 and x + bw < w - 1 and y + bh < h - 1
        square = 0.5 < bw / bh < 2 and area > 0.45 * bw * bh
        if inside and square and area > 500 and (best is None or area > best[0]):
            best = (area, centres[i])
    return None if best is None else best[1]


def solve(turns, diffs):
    """Least squares for diff = a + R(turn) b. Returns a and b."""
    rows = []
    for t in turns:
        c, s = np.cos(t), np.sin(t)
        rows += [[1, 0, c, -s], [0, 1, s, c]]
    x = np.linalg.lstsq(np.array(rows), np.concatenate(diffs), rcond=None)[0]
    return x[:2], x[2:]


def read(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def check(s: Session, view: WristView):
    """(a, b) in mm and how many turns could be used, or None."""
    s.command({"do": "aside"})
    # a camera that moved may show the cube outside the usual area
    found = find_cubes(read(s.pictures()["workspace"]), s.cam, SIDE, TABLE_Z, grow=0.04)
    if not found:
        return None
    seen, turns, diffs = found[0].xy, [], []
    aim = np.clip(1e3 * seen, [180, -100], [260, 100])  # reachable; near enough to see the cube
    for turn in TURNS:
        r = s.command({"do": "move", "x": aim[0], "y": aim[1], "z": 75, "turn": turn})
        if r["result"] != "arrived":
            continue
        img = read(s.pictures()["wrist"])
        px = dark_blob(img)
        if px is None:
            continue
        xy, angle = view.point(px, img.shape, s.arm.q, TABLE_Z + SIDE / 2)
        turns.append(angle)
        diffs.append(1e3 * (xy - seen))
    if len(turns) < 3:
        return None
    return *solve(turns, diffs), len(turns)


def seen_offset(view, q, knock):
    """How far the cube seems to move, in the turning frame, when the camera moves by ``knock``."""
    pos, axes = view.pose(q)
    move = axes[:, :2] @ knock
    ray = -axes[:, 2]
    shift = -(move[:2] - ray[:2] / ray[2] * move[2])
    t = np.arctan2(axes[1, 0], axes[0, 0])
    return np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) @ shift


def episode(job):
    seed, moved = job
    t = np.random.default_rng(seed).uniform(0, 2 * np.pi)
    shift = 28 * np.array([np.cos(t), np.sin(t)])
    fault = {"none": {}, "workspace": {"camera_mm": shift}, "wrist": {"wrist_mm": shift}}[moved]
    view = WristView(SimScene(seed).env)
    s = Session(SimScene(seed, fault=fault))
    out = check(s, view)
    if out is None:
        return seed, moved, "no answer", None, 0
    a, b, n = out
    size = {"workspace": np.linalg.norm(a), "wrist": np.linalg.norm(b)}
    worst = max(size, key=size.get)
    said = worst if size[worst] > MOVED else "none"
    # moving a camera by +shift makes everything it sees come out at -shift
    knocked = np.linalg.norm(b - seen_offset(view, s.arm.q, shift))
    wrong = {
        "none": None,
        "workspace": np.linalg.norm(a - shift),
        "wrist": knocked,
    }
    return seed, moved, said, wrong[moved], n, a.round(1), b.round(1), shift.round(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, default=74000)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--all", action="store_true", help="print every scene, not only the wrong ones")
    a = p.parse_args()
    cases = ("none", "workspace", "wrist")
    jobs = [(s, c) for c in cases for s in range(a.start, a.start + a.n)]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=4) as pool:
        rows = []
        for r in pool.imap(episode, jobs):
            rows.append(r)
            if a.all or r[1] != r[2]:
                print(*r, flush=True)
    for c in cases:
        r = [x for x in rows if x[1] == c]
        err = [x[3] for x in r if x[3] is not None]
        note = f"offset wrong by {np.median(err):.1f} mm (median)" if err else ""
        print(c, "right:", fmt_rate(sum(x[2] == c for x in r), len(r)), note)
    print("all", fmt_rate(sum(x[1] == x[2] for x in rows), len(rows)))


if __name__ == "__main__":
    main()
