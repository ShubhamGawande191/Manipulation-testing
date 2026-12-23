"""Issue 002: sounds on neighbouring keys against every other key, on misplaced keyboards.

uv run python tracks/minilab/spacing_study.py [out.json]     (about 2 min on 4 cores)
"""

import json
import sys
from math import comb
from multiprocessing import get_context

import numpy as np

from robot_manipulator.sim import minilab as ml
from robot_manipulator.sim import minilab_remix as rx
from robot_manipulator.sim.minilab_melody import MelodyParams, MelodyPlayer, Song
from robot_manipulator.sim.minilab_press import perturb_pose

POSES = 10
KEYS = ("clean", "on_time", "notes", "audible_extra", "extra")


def setup(layout: str, vel: float):
    raw, cfg, pp = rx.load_remix("oncall"), ml.load_config(), MelodyParams(max_vel=vel)
    white = [k.note for k in ml.keys(cfg) if not k.black]
    gaps = rx.gap_matrix(cfg, white, pp)
    plan = rx.best_layout(raw, gaps, white, raw["bpm"], 1 if layout == "packed" else 2)
    notes = tuple(int(plan["keys"][s]) for s, _ in raw["notes"])
    song = Song(layout, notes, tuple(float(b) for _, b in raw["notes"]))
    return cfg, MelodyPlayer(cfg, song, raw["bpm"], pp), set(notes)


def score(perf, mapped) -> dict:
    s = perf.summary()
    s["audible_extra"] = rx.audible_extras(perf.events, s["played"], mapped)
    s["clean"] = s["on_time"] == s["notes"] and s["audible_extra"] == 0
    return s


def nominal(job):
    _, player, mapped = setup(*job)
    perf = player.practise(6)[-1]
    return job, score(perf, mapped), (player.leads, player.overs, player.shifts)


def misplaced(job):
    layout, vel, pose, learned = job
    cfg, player, mapped = setup(layout, vel)
    player.leads, player.overs, player.shifts = (a.copy() for a in learned)
    rng = np.random.default_rng(0)
    true = [perturb_pose(cfg, rng, 2.0, 1.0) for _ in range(POSES)][pose]
    hist = player.practise(3, true)
    return {
        "layout": layout,
        "vel": vel,
        "pose": pose,
        "first": score(hist[0], mapped),
        "practised": score(hist[-1], mapped),
    }


def sign_p(wins: int, losses: int) -> float:
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n) if n else 1.0


if __name__ == "__main__":
    conds = [(lay, v) for v in (1.0, 2.0) for lay in ("packed", "spaced")]
    with get_context("spawn").Pool(4) as pool:
        nom = pool.map(nominal, conds, chunksize=1)
        jobs = [(*c, i, learned) for c, _, learned in nom for i in range(POSES)]
        rows = pool.map(misplaced, jobs, chunksize=1)
    for (lay, v), s, _ in nom:
        timing = f"on time {s['on_time']}/{s['notes']}"
        print(f"nominal {lay} {v:g} rad/s: {timing}, extra {s['audible_extra']}")
    for v in (1.0, 2.0):
        for stage in ("first", "practised"):
            by = {
                lay: [r[stage] for r in rows if r["layout"] == lay and r["vel"] == v]
                for lay in ("packed", "spaced")
            }
            for lay, rs in by.items():
                n = {k: sum(int(r[k]) for r in rs) for k in KEYS}
                print(
                    f"{v:g} rad/s {stage:9} {lay}: clean {n['clean']}/{POSES}, on time "
                    f"{n['on_time']}/{n['notes']}, audible extra {n['audible_extra']}, "
                    f"all extra {n['extra']}"
                )
            for what, sign in (("clean", 1), ("on_time", 1), ("audible_extra", -1)):
                d = [
                    sign * (int(s[what]) - int(p[what]))
                    for p, s in zip(by["packed"], by["spaced"], strict=True)
                ]
                w, lo = sum(x > 0 for x in d), sum(x < 0 for x in d)
                print(f"    {what}: spaced better {w}, worse {lo}, sign p {sign_p(w, lo):.3f}")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump({"nominal": [(c, s) for c, s, _ in nom], "poses": rows}, f, indent=1)
