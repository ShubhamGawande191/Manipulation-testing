"""Issue 012: pick with a camera that is wrong. One try against four, and jaws fully open from the
first try on (`--first wide`), on the same scenes.

    MUJOCO_GL=egl uv run python tracks/agent-teleop/feel.py --start 48900 --n 20 --off 10

``--off``: the camera is off by so many mm, in a direction drawn per scene (0: the twin's own).
"""

import argparse
import json
from collections import Counter

import numpy as np
from collect import held_up, outline, spread

from robot_manipulator.assistant.feel import pick
from robot_manipulator.assistant.mpc import MpcSession
from robot_manipulator.assistant.teleop import HZ, Session, SimScene
from robot_manipulator.eval.stats import fmt_rate
from robot_manipulator.sim.objects import HELD_OUT, TRAIN, thing


def episode(job):
    import gc

    seed, tries, first, mover, twin, off, families = job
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
        said, _ = pick(s, pts, height, tries, first == "wide", first != "noshift")
        ok = held_up(scene)
    except (RuntimeError, ValueError) as exc:
        said, ok = f"error: {exc}", False
    return dict(seed=seed, tries=tries, first=first, mover=mover, twin=twin, off=off, said=said,
                success=bool(ok), thing=scene.env.thing.name, seconds=s.ticks / HZ,
                press_n=float(scene.press))  # fmt: skip


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--tries", type=int, nargs="+", default=[1, 4])
    p.add_argument("--first", nargs="+", default=["fitted"], choices=["fitted", "wide", "noshift"])
    p.add_argument("--families", nargs="+", default=TRAIN + HELD_OUT)
    p.add_argument("--mover", nargs="+", default=["mpc"])
    p.add_argument("--twin", default="shifted")
    p.add_argument("--off", type=float, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()
    seeds = range(a.start, a.start + a.n)
    ways = [(h, f, m) for m in a.mover for f in a.first for h in a.tries]
    jobs = [(s, *w, a.twin, a.off, a.families) for s in seeds for w in ways]
    rows = spread(episode, jobs, a.workers)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f)
    for w in ways:
        v = [r for r in rows if (r["tries"], r["first"], r["mover"]) == w]
        ok, t = sum(r["success"] for r in v), np.median([r["seconds"] for r in v])
        why = dict(Counter(r["said"][:30] for r in v if not r["success"]))
        hard = sum(r["press_n"] > 5 for r in v)
        print(*w, fmt_rate(ok, len(v)), f"{t:.1f} s, press > 5 N: {hard}", why)


if __name__ == "__main__":
    main()
