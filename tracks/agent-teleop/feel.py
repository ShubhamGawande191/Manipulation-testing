"""Issue 012: pick with a camera that is wrong. One try against four, and jaws fully open from the
first try on (`--first wide`), on the same scenes.

    MUJOCO_GL=egl uv run python tracks/agent-teleop/feel.py --start 48900 --n 20 --off 10

``--off``: the camera is off by so many mm, in a direction drawn per scene (0: the twin's own).

`pick` answers a finger that landed on the thing, or jaws that came up empty, by opening the jaws as
wide as they go and trying the same spot again. "Landed" is the fingertip falling behind its
command, so no force sensor is needed.
"""

import argparse
import json
from collections import Counter

import numpy as np
from collect import held_up, outline, spread

from robot_manipulator.assistant.grips import different, grips, upright
from robot_manipulator.assistant.mpc import MpcSession
from robot_manipulator.assistant.teleop import HZ, Session, SimScene
from robot_manipulator.eval.stats import fmt_rate
from robot_manipulator.sim.envs.cube_place import TABLE_Z
from robot_manipulator.sim.objects import HELD_OUT, TRAIN, thing

OPENED = 70.0  # mm, the jaws as wide as they go: room for being wrong


def low(height):
    return float(np.clip(420 * height, 5, 14))


def rise(s, mm):
    """Up by ``mm``. Slow motors trail a free lift by as much as a small push does, so one that was
    stopped goes on from there, twice at most and never pushing harder."""
    goal, r = 1e3 * s.arm.tip()[2] + mm, "arrived"
    for _ in range(3):
        left = goal - 1e3 * s.arm.tip()[2]
        if left < 5:
            return "arrived"
        r = s.command({"do": "move", "by": [0, 0, float(left)]})["result"]
        if r != "resistance":
            break
    return r


def pick(s, pts, height, tries=4, wide=False, low_=False, other=False):
    """Pick with up to ``tries`` attempts from one look. ``wide``: jaws fully open from the first
    try on, for a thing with nothing beside it. ``low_``: close just above the table. ``other``:
    after a grip that slipped take another one. Returns (what happened, where it was gripped)."""
    deep = {"low": True} if low_ else {}
    high, said, at = max(60.0, 1e3 * height + 25), "no grip in reach", None
    ways = different(grips(pts, (pts.min(0) + pts.max(0)) / 2))
    for n in range(tries):
        for way in ways:
            _, turn, xy, width = way
            pitch = upright(s.arm, xy, turn, high, low(height))
            if pitch is None:
                continue
            gap = OPENED if n or wide else float(np.clip(1e3 * width + 26, 40, OPENED))
            s.command({"do": "grip", "width": gap})
            to = {"do": "move", "x": 1e3 * xy[0], "y": 1e3 * xy[1]}
            how = {"pitch": pitch, "turn": float(np.degrees(turn))}
            if s.command({**to, "z": high, **how})["result"] == "arrived":
                break
        else:
            return said, at
        rest = [w for w in ways if w is not way]
        ways, at = [way] + (rest if other else []), xy
        r = s.command({**to, "z": low(height), "speed": 40})["result"]
        if r == "arrived":
            shut, z = s.command({"do": "grip", "close": True, **deep})["jaw_gap_mm"], s.arm.tip()[2]
            rise(s, 60)
            if s.state()["jaw_gap_mm"] > 3:
                up = s.arm.tip()[2] - z > 0.04
                return ("picked" if up else "held, but it does not come up"), at
            said = "slipped" if shut > 3 else "closed on nothing"
            if other and rest:
                ways = [*rest, way]
        else:
            said = f"down: {r}"
            rise(s, high - 1e3 * (s.arm.tip()[2] - TABLE_Z))
    return said, at


def episode(job):
    import gc

    seed, tries, first, mover, close, twin, off, families = job
    gc.collect()
    family = families[np.random.default_rng([seed, 5]).integers(len(families))]
    r = np.random.default_rng([seed, 7])
    way, fault = r.uniform(0, 2 * np.pi), None
    if off:
        fault = dict(bias_xy=(1e-3 * off * np.cos(way), 1e-3 * off * np.sin(way)))
    scene = SimScene(seed, fault=fault, thing=thing(family, seed), twin=twin)
    scene.env.model.vis.quality.shadowsize = 0
    s = (MpcSession if mover == "mpc" else Session)(scene)
    pts, height = outline(scene)
    try:
        said, _ = pick(s, pts, height, tries, first == "wide", "low" in close, "other" in close)
        ok = held_up(scene)
    except (RuntimeError, ValueError) as exc:
        said, ok = f"error: {exc}", False
    return dict(seed=seed, tries=tries, first=first, mover=mover, close=close, twin=twin, off=off,
                said=said, success=bool(ok), thing=scene.env.thing.name, seconds=s.ticks / HZ,
                press_n=float(scene.press))  # fmt: skip


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--tries", type=int, nargs="+", default=[1, 4])
    p.add_argument("--first", nargs="+", default=["fitted"], choices=["fitted", "wide"])
    p.add_argument("--families", nargs="+", default=TRAIN + HELD_OUT)
    p.add_argument("--mover", nargs="+", default=["mpc"])
    p.add_argument("--close", nargs="+", default=["high"],
                   choices=["high", "low", "other", "low-other"])  # fmt: skip
    p.add_argument("--twin", default="shifted")
    p.add_argument("--off", type=float, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()
    seeds = range(a.start, a.start + a.n)
    ways = [
        (h, f, m, c) for m in a.mover for c in a.close for f in a.first for h in a.tries
    ]
    jobs = [(s, *w, a.twin, a.off, a.families) for s in seeds for w in ways]
    rows = spread(episode, jobs, a.workers)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f)
    for w in ways:
        v = [r for r in rows if (r["tries"], r["first"], r["mover"], r["close"]) == w]
        ok, t = sum(r["success"] for r in v), np.median([r["seconds"] for r in v])
        why = dict(Counter(r["said"][:30] for r in v if not r["success"]))
        hard = sum(r["press_n"] > 5 for r in v)
        print(*w, fmt_rate(ok, len(v)), f"{t:.1f} s, press > 5 N: {hard}", why)


if __name__ == "__main__":
    main()
