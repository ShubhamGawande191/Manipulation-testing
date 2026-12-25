"""Issue 012: pick with a camera that is wrong, by feel. Every way gets the same scenes.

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

    seed, how, mover, twin, off = job
    gc.collect()
    families = TRAIN + HELD_OUT
    family = families[np.random.default_rng([seed, 5]).integers(10)]
    r = np.random.default_rng([seed, 7])
    way, fault = r.uniform(0, 2 * np.pi), None
    if off:
        fault = dict(bias_xy=(1e-3 * off * np.cos(way), 1e-3 * off * np.sin(way)))
    scene = SimScene(seed, fault=fault, thing=thing(family, seed), twin=twin)
    scene.env.model.vis.quality.shadowsize = 0
    s = (MpcSession if mover == "mpc" else Session)(scene)
    pts, height = outline(scene)
    miss = scene.env.cube()[:2] - scene.env.cube_est[:2]  # what the hand should find out
    tries = 1 if how == "once" else 4
    try:
        said, _, where = pick(s, pts, height, tries, "belief" if how == "once" else how)
        ok, guess = held_up(scene), where.middle
    except (RuntimeError, ValueError) as exc:
        said, ok, guess = f"error: {exc}", False, np.zeros(2)
    return dict(seed=seed, how=how, mover=mover, twin=twin, off=off, said=said, success=bool(ok),
                thing=scene.env.thing.name, seconds=s.ticks / HZ, press_n=float(scene.press),
                miss_mm=1e3 * float(np.linalg.norm(miss)),
                left_mm=1e3 * float(np.linalg.norm(miss - guess)))  # fmt: skip


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--how", nargs="+", default=["once", "same", "wide", "sides", "blind", "belief"])
    p.add_argument("--mover", nargs="+", default=["mpc"])
    p.add_argument("--twin", default="shifted")
    p.add_argument("--off", type=float, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()
    seeds = range(a.start, a.start + a.n)
    jobs = [(s, h, m, a.twin, a.off) for s in seeds for m in a.mover for h in a.how]
    rows = spread(episode, jobs, a.workers)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f)
    for m in a.mover:
        for h in a.how:
            v = [r for r in rows if r["how"] == h and r["mover"] == m]
            t = {k: round(float(np.median([r[k] for r in v])), 1)
                 for k in ("seconds", "miss_mm", "left_mm")}  # fmt: skip
            print(m, h.ljust(6), fmt_rate(sum(r["success"] for r in v), len(v)), t,
                  "press>5N", sum(r["press_n"] > 5 for r in v),
                  dict(Counter(r["said"][:30] for r in v if not r["success"])))  # fmt: skip


if __name__ == "__main__":
    main()
