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

from robot_manipulator.assistant.teleop import GOAL, Session, SimScene
from robot_manipulator.eval.stats import fmt_rate
from robot_manipulator.sim.envs.cube_place import SIDE, TABLE_Z
from robot_manipulator.vision.cube import find_cubes


def cube_seen(s: Session):
    s.command({"do": "aside"})
    jpeg = np.frombuffer(s.pictures()["workspace"], np.uint8)
    found = find_cubes(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), s.cam, SIDE, TABLE_Z)
    return (1e3 * found[0].xy, np.degrees(found[0].yaw)) if found else None


def pick_and_place(s: Session, tries: int = 2, offset=(0.0, 0.0)) -> str:
    """``offset``: known error of the camera's mm, added to everything it says."""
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
            r = s.command({"do": "move", "x": x, "y": y, "z": 60, "turn": turn})
            if r["result"] == "arrived":
                break
        else:
            return f"hover {r['result']}"
        r = s.command({"do": "move", "x": x, "y": y, "z": 10, "speed": 30})
        if r["result"] != "arrived":
            s.command({"do": "move", "by": [0, 0, 60]})
            continue
        r = s.command({"do": "grip", "close": True})
        s.command({"do": "move", "by": [0, 0, 60]})
        if r["jaw_gap_mm"] < 12:
            continue
        r = s.command({"do": "move", "x": place["x"], "y": place["y"], "z": 60})
        if r["result"] != "arrived":
            return f"carry {r['result']}"
        s.command({"do": "move", "x": place["x"], "y": place["y"], "z": 12, "speed": 30})
        s.command({"do": "grip", "width": 50})
        s.command({"do": "move", "by": [0, 0, 60]})
        return "placed"
    return "missed"


def episode(job) -> dict:
    seed, max_vel = job
    s = Session(SimScene(seed, max_vel))
    try:
        said = pick_and_place(s)
    except (RuntimeError, ValueError) as exc:
        said = f"error: {exc}"
    return dict(seed=seed, said=said, **s.command({"do": "done"}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--max-vel", type=float, default=1.0, help="joint cap in rad/s, 0.1 when live")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()
    with get_context("spawn").Pool(a.workers, maxtasksperchild=5) as pool:
        rows = list(pool.map(episode, [(s, a.max_vel) for s in range(a.start, a.start + a.n)]))
    for r in rows:
        if not r["success"]:
            print(r)
    good = sum(r["success"] for r in rows)
    print(fmt_rate(good, len(rows)), "median error", np.median([r["error_mm"] for r in rows]), "mm")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f)


if __name__ == "__main__":
    main()
