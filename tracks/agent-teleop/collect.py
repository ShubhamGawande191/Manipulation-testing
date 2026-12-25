"""Issue 008: the same pick and the same place, driven by a script or by the MPC, recorded.

    MUJOCO_GL=egl uv run python tracks/agent-teleop/collect.py --skill pick --start 80000 --n 100

Both movers get the same scene, the same outline (with the camera's error) and the same choice of
grip, so what differs is only how the arm gets there. Pick and place are separate episodes: a place
starts with the thing in the jaws, somewhere above the table. Each episode is one .npz with what the
arm could know (joints, commands, outline, goal) and, for drawing pictures later, the simulator's
full state (`qpos`).
"""

import argparse
import gc
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from robot_manipulator.assistant.grips import different, grips
from robot_manipulator.assistant.mpc import MpcSession
from robot_manipulator.assistant.teleop import GAP, Session, SimScene, X, Y
from robot_manipulator.eval.stats import fmt_rate
from robot_manipulator.rig.arm import GRIP_OPEN
from robot_manipulator.rig.scripted import PITCHES, roll_for
from robot_manipulator.sim.envs.cube_place import PAN_X, TABLE_Z
from robot_manipulator.sim.objects import HELD_OUT, TRAIN, corners, thing

WIDE = -GAP * GRIP_OPEN  # mm


class Recorder:
    """Every control tick: joints measured and commanded, and the simulator's state."""

    def __init__(self, s):
        self.s, self.on, self.rows, tick = s, False, [], s._tick

        def ticked(q):
            before = s.arm.q.copy()
            tick(q)
            if self.on:
                self.rows.append((before, s.arm.cmd.copy(), s.scene.env.data.qpos.copy()))

        s._tick = ticked

    def arrays(self):
        q, cmd, qpos = (np.array(c) for c in zip(*self.rows))
        return dict(q=q.astype("f4"), cmd=cmd.astype("f4"), qpos=qpos.astype("f4"))


def outline(scene):
    """What the camera says of the thing: outline and height, shifted by this scene's error."""
    env = scene.env
    p = corners(env.model, env.data, env.model.body("cube").id)
    return p[:, :2] + env.cube_est[:2] - env.cube()[:2], float(p[:, 2].max() - TABLE_Z)


def grip_height(height):
    """Fingertip height above the table (mm): a little under the middle, never far up."""
    return float(np.clip(420 * height, 5, 14))


def upright(arm, xy, turn, high, low):
    """Steepest pitch (deg) that reaches both heights (mm) with the jaws closing along ``turn``.
    A leaning hand touches the table with one finger before the other."""
    for ph in PITCHES:
        ends = [np.r_[xy, TABLE_Z + z / 1e3] for z in (high, low)]
        roll = roll_for(arm, ends[1], ph, turn)
        if roll is not None and all(
            arm.ik.solve(p, ph, roll, margin=0.05) is not None for p in ends
        ):
            return float(np.degrees(ph))
    return None


def go(s, xy, z, **more):
    return s.command({"do": "move", "x": 1e3 * xy[0], "y": 1e3 * xy[1], "z": z, **more})["result"]


def pick(s, pts, height):
    """Returns (what happened, grip point) after one attempt."""
    middle = (pts.min(0) + pts.max(0)) / 2
    high = max(60, 1e3 * height + 25)
    for _, t, at, width in different(grips(pts, middle)):
        pitch = upright(s.arm, at, t, high, grip_height(height))
        if pitch is None:
            continue
        s.command({"do": "grip", "width": float(np.clip(1e3 * width + 26, 40, 70))})
        r = go(s, at, high, turn=float(np.degrees(t)), pitch=pitch)
        if r == "arrived":
            break
    else:
        return "no grip in reach", None
    r = go(s, at, grip_height(height), speed=40)
    if r != "arrived":
        return f"down: {r}", at
    s.command({"do": "grip", "close": True})
    r = s.command({"do": "move", "by": [0, 0, 60]})
    return ("picked" if r["jaw_gap_mm"] > 3 else "closed on nothing"), at


def place(s, goal, at, middle, pan, height):
    """Put it down so that its middle, not the fingertip, ends up at ``goal``."""
    tip = goal.copy()
    for _ in range(8):  # the thing turns with the base while it is carried
        a = np.arctan2(tip[1], tip[0] - PAN_X) - pan
        c, k = np.cos(a), np.sin(a)
        tip = goal + np.array([[c, -k], [k, c]]) @ (at - middle)
    tip = np.clip(tip, [X[0], Y[0]], [X[1], Y[1]])
    r = go(s, tip, 60)
    r = go(s, tip, grip_height(height) + 1, speed=40) if r == "arrived" else r
    if r not in ("arrived", "resistance"):
        return f"place: {r}"
    s.command({"do": "grip", "width": min(WIDE, 60)})
    s.command({"do": "move", "by": [0, 0, 60]})
    return "placed"


def spread(work, jobs, workers):
    """``work`` over all jobs. Unlike multiprocessing.Pool, stops with an error if a worker dies."""
    ctx = get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, max_tasks_per_child=40) as pool:
        return list(pool.map(work, jobs))


def scene_for(seed, families, twin="train"):
    gc.collect()  # a session and its recorder hold each other, and with them a whole simulator
    family = families[np.random.default_rng([seed, 5]).integers(len(families))]
    scene = SimScene(seed, thing=thing(family, seed), twin=twin)
    scene.env.model.vis.quality.shadowsize = 0
    return scene


def held_up(scene):
    return bool(scene._held() and scene.env.cube()[2] - TABLE_Z - scene.env.side / 2 > 0.03)


def episode(job):
    seed, skill, mover, families, twin, folder = job
    scene = scene_for(seed, families, twin)
    first = Session if skill == "place" or mover == "script" else MpcSession
    s = first(scene)
    env, rec = scene.env, Recorder(s)
    pts, height = outline(scene)
    middle, goal = (pts.min(0) + pts.max(0)) / 2, env.place_est[:2].copy()
    off = middle - env.cube_est[:2]  # the judge measures from the body's origin
    rec.on, held = skill == "pick", np.zeros(3)
    row = dict(seed=seed, skill=skill, mover=mover, thing=env.thing.name, twin=twin)
    try:
        said, at = pick(s, pts, height)
        if skill == "pick":
            ok = held_up(scene)
        elif not held_up(scene):  # both movers lose this scene, so it is no test of placing
            return {**row, "said": f"no start: {said}", "success": None}
        else:
            pan = np.arctan2(at[1], at[0] - PAN_X)
            held = np.r_[at - env.cube_est[:2], pan]  # fingertip from its middle, base angle then
            r = np.random.default_rng([seed, 6])  # start anywhere, not only where picks end
            start = np.array([r.uniform(0.17, 0.27), r.uniform(-0.11, 0.11)])
            go(s, start, r.uniform(50, 80))
            if not held_up(scene):
                return {**row, "said": "no start: dropped", "success": None}
            if mover == "mpc":
                s = MpcSession(scene)
                rec = Recorder(s)
            rec.on = True
            said = place(s, goal, at, env.cube_est[:2], pan, height)
            out = s.command({"do": "done"})
            ok = out["success"]
            row["error_mm"] = out["error_mm"]
    except (RuntimeError, ValueError) as exc:
        said, ok = f"error: {exc}", False
    rec.on = False
    data = rec.arrays()
    acc = np.abs(np.diff(data["cmd"][:, :5], 2, axis=0)).max(1) * 2500
    row |= dict(said=said, success=bool(ok), seconds=len(data["q"]) / 50,
                acc=float(np.percentile(acc, 99)), press_n=float(scene.press))  # fmt: skip
    if folder:
        name = Path(folder) / f"{skill}-{mover}-{twin}-{seed}.npz"
        np.savez_compressed(name, **data, outline=pts.astype("f4"), height=height, goal=goal,
                            held=held, off=off, row=json.dumps(row))  # fmt: skip
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill", choices=["pick", "place"], required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--mover", nargs="+", default=["script", "mpc"])
    p.add_argument("--objects", choices=["train", "held_out"], default="train")
    p.add_argument("--twin", default="train")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", help="folder for the recordings")
    a = p.parse_args()
    families, t0 = TRAIN if a.objects == "train" else HELD_OUT, time.time()
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [
        (s, a.skill, m, families, a.twin, a.out)
        for s in range(a.start, a.start + a.n)
        for m in a.mover
    ]
    rows = spread(episode, jobs, a.workers)
    if a.out:
        with open(Path(a.out) / f"{a.skill}-{a.twin}-{a.start}.json", "w") as f:
            json.dump(rows, f)
    print(f"{time.time() - t0:.0f} s")
    for m in a.mover:
        mine = [r for r in rows if r["mover"] == m and r["success"] is not None]
        mid = {k: round(float(np.median([r[k] for r in mine])), 1) for k in ("seconds", "acc")}
        print(m, fmt_rate(sum(r["success"] for r in mine), len(mine)), mid)
        print("   ", dict(Counter(r["said"] for r in rows if r["mover"] == m)))
        by = Counter(r["thing"].split("-")[0] for r in mine if not r["success"])
        print("    failed:", dict(by))


if __name__ == "__main__":
    main()
