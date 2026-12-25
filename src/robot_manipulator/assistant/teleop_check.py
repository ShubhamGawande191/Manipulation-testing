"""Do the teleoperation commands themselves work? A plain rule gives them, from the pictures only.

    MUJOCO_GL=egl uv run python -m robot_manipulator.assistant.teleop_check --start 72000 --n 100

It finds the cube in the photo, hovers, lowers, closes, checks the jaw gap, carries and looks again;
after a miss it tries once more from a new photo. This is the baseline an agent has to beat.
"""

import argparse
import json
from multiprocessing import get_context

import cv2
import numpy as np

from robot_manipulator.assistant.teleop import GOAL, HZ, Session, SimScene
from robot_manipulator.eval.stats import fmt_rate
from robot_manipulator.sim.envs.cube_place import SIDE, TABLE_Z
from robot_manipulator.vision.cube import find_cubes


def cube_seen(s: Session):
    s.command({"do": "aside"})
    jpeg = np.frombuffer(s.pictures()["workspace"], np.uint8)
    found = find_cubes(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), s.cam, SIDE, TABLE_Z)
    return (1e3 * found[0].xy, np.degrees(found[0].yaw)) if found else None


def pick_and_place(s: Session, tries: int = 2, offset=(0.0, 0.0), high: float = 60) -> str:
    """``offset``: known error of the camera's mm, added to everything it says. ``high``: mm above
    the table for hovering and carrying."""
    up = {"do": "move", "by": [0, 0, high]}
    look = s.command({"do": "look"})
    assert look["goal"] == GOAL
    place = s.command({"do": "where", "px": look["place_px"]})
    place = {"x": place["x"] + offset[0], "y": place["y"] + offset[1]}
    for _ in range(tries):
        seen = cube_seen(s)
        if seen is None:
            return "cube not seen"
        (x, y), yaw = seen
        x, y = x + offset[0], y + offset[1]
        s.command({"do": "grip", "width": 50})
        for turn in (yaw, yaw + 90):
            r = s.command({"do": "move", "x": x, "y": y, "z": high, "turn": turn})
            if r["result"] == "arrived":
                break
        else:
            return f"hover {r['result']}"
        r = s.command({"do": "move", "x": x, "y": y, "z": 10, "speed": 30})
        if r["result"] != "arrived":
            s.command(up)
            continue
        r = s.command({"do": "grip", "close": True})
        s.command(up)
        if r["jaw_gap_mm"] < 12:
            continue
        r = s.command({"do": "move", "x": place["x"], "y": place["y"], "z": high})
        if r["result"] != "arrived":
            return f"carry {r['result']}"
        s.command({"do": "move", "x": place["x"], "y": place["y"], "z": 12, "speed": 30})
        s.command({"do": "grip", "width": 50})
        s.command(up)
        return "placed"
    return "missed"


def episode(job) -> dict:
    """``job``: seed, joint cap (rad/s), mover ("rule", "high" = the rule carrying at 100 mm, or
    "mpc") and mm between cube and ring with a post in the middle (0 = no post)."""
    seed, max_vel, mover, post = job
    scene = SimScene(seed, max_vel, fault={"post_mm": post} if post else None)
    if mover == "mpc":
        from robot_manipulator.assistant.mpc import MpcSession

        s = MpcSession(scene, posts=[scene.post] if scene.post else [])
    else:
        s = Session(scene)
    sent, tick = [], s._tick
    s._tick = lambda q: (tick(q), sent.append(s.arm.cmd[:5].copy()))[0]
    extra = {}
    try:
        said = pick_and_place(s, high=100 if mover == "high" else 60)
    except (RuntimeError, ValueError) as exc:
        said = f"error: {exc}"
    jolt = np.abs(np.diff(sent, 2, axis=0)).max(1) * HZ**2  # rad/s^2 the command asks for
    extra["acc"] = round(float(np.percentile(jolt, 99)), 1)
    if mover == "mpc":
        extra["plan_ms"] = [round(float(v), 1) for v in np.percentile(s.planner.ms, [50, 95, 100])]
    return dict(seed=seed, mover=mover, said=said, **extra, **s.command({"do": "done"}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--max-vel", type=float, default=1.0, help="joint cap in rad/s, 0.1 when live")
    p.add_argument("--mover", nargs="+", default=["rule"], choices=["rule", "high", "mpc"])
    p.add_argument("--post", type=float, default=0, help="mm between cube and ring, post between")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()
    with get_context("spawn").Pool(a.workers, maxtasksperchild=3) as pool:
        seeds = range(a.start, a.start + a.n)
        rows = pool.map(episode, [(s, a.max_vel, m, a.post) for s in seeds for m in a.mover], 1)
    for r in rows:
        r["clean"] = bool(r["success"] and not r.get("touched_post"))
        if not r["clean"]:
            print(r)
    for m in a.mover:
        mine = [r for r in rows if r["mover"] == m]
        mid = {k: float(np.median([r[k] for r in mine])) for k in ("error_mm", "seconds", "acc")}
        print(m, fmt_rate(sum(r["clean"] for r in mine), len(mine)), "median", mid)
        if m == "mpc":
            worst = np.max([r["plan_ms"] for r in mine], axis=0)
            print("  planning ms (50, 95, 100 %, slowest scene)", worst)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, default=float)


if __name__ == "__main__":
    main()
