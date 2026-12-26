"""Issue 007: the cube, or the point to place on, moves while the arm moves.

    MUJOCO_GL=egl uv run python tracks/agent-teleop/moving_targets.py --what place --start 76000

Three movers get the same information: `ahead` (waypoints to where it should be on arrival), `servo`
(chases it without planning) and `mpc` (chases it with the planner). `servo_slow` sinks at 10 mm/s
instead of 30.
"""

import argparse
import json
from collections import deque
from multiprocessing import get_context

import numpy as np
from camera_check import WristView, dark_blob

from robot_manipulator.assistant.mpc import MpcSession
from robot_manipulator.assistant.teleop import GAP, HZ, Session, SimScene, X, Y
from robot_manipulator.assistant.teleop_check import cube_seen
from robot_manipulator.eval.stats import fmt_rate
from robot_manipulator.sim.envs.cube_place import SIDE, TABLE_Z
from robot_manipulator.vision.cube import find_cubes

EVERY, LATE = 5, 5  # ticks between sightings, and until one is known
WINDOW = 0.6  # s of sightings a speed is taken from
OPEN = -50 / GAP  # rad, 50 mm


class Track:
    """Position and speed of something from its last few sightings."""

    def __init__(self):
        self.seen = deque(maxlen=int(WINDOW * HZ / EVERY))

    def add(self, t, xy):
        self.seen.append((t, *xy))

    def fresh(self, t):
        return len(self.seen) >= 4 and t - self.seen[-1][0] < 0.4

    def __call__(self, t):
        rows = np.array(self.seen)
        if len(rows) < 4:
            return rows[-1, 1:]
        t0 = rows[-1, 0]
        fit = np.polyfit(rows[:, 0] - t0, rows[:, 1:], 1)
        return fit[1] + fit[0] * (t - t0)


class Eyes:
    """What the driver knows about the target, updated while the arm moves."""

    def __init__(self, s: Session, what: str):
        self.s, self.what, self.view = s, what, WristView(s.scene.env) if what == "cube" else None
        self.far, self.near, self.due = Track(), Track(), deque()
        self.t, self.open, tick = 0, what == "place", s._tick

        def ticked(q):
            tick(q)
            self.t += 1
            self.look()

        s._tick = ticked

    def now(self):
        return self.t / HZ

    def look(self):
        while self.due and self.due[0][0] <= self.t:
            _, track, t, xy = self.due.popleft()
            track.add(t, xy)
        if self.t % EVERY or not self.open:
            return
        scene, t = self.s.scene, self.now()
        if self.what == "place":  # a person points: whole pixels
            xy = self.s.cam.pixel_to_plane([np.round(scene.place_px)], TABLE_Z)[0, :2]
            self.due.append((self.t + LATE, self.far, t, xy))
        else:
            if not self.near.fresh(t):  # rendering is slow here, so the photo only when needed
                photo = scene.env.photo(self.s.cam)[:, :, ::-1].copy()
                found = find_cubes(photo, self.s.cam, SIDE, TABLE_Z)
                if found:
                    self.due.append((self.t + LATE, self.far, t, found[0].xy))
            wrist = scene.wrist()[:, :, ::-1].copy()
            px = dark_blob(wrist)
            known = self.near.fresh(t) or self.far.fresh(t) or self.near.seen
            if px is not None and known:  # other dark things look like a cube too
                xy, _ = self.view.point(px, wrist.shape, self.s.arm.q, TABLE_Z + SIDE / 2)
                if np.linalg.norm(xy - self.aim(t)) < 0.04:
                    self.due.append((self.t + LATE, self.near, t, xy))

    def aim(self, t):
        """The wrist camera when it sees it (nothing hides the cube from it), else the photo."""
        track = max(self.near, self.far, key=lambda k: k.seen[-1][0] if k.seen else -1)
        return (self.near if self.near.fresh(self.now()) else track)(t)


def go(s, xy, z, speed, turn=None):
    xy = np.clip(xy, [X[0], Y[0]], [X[1], Y[1]])
    c = {"do": "move", "x": 1e3 * xy[0], "y": 1e3 * xy[1], "z": z, "speed": speed}
    return s.command(c if turn is None else {**c, "turn": turn})["result"]


def ahead(s, eyes, z, speed, turn=None):
    """One move to where the target will be when the arm gets there."""
    t = 0.5
    for _ in range(4):
        far = np.r_[eyes.aim(eyes.now() + t), TABLE_Z + z / 1e3] - s.arm.tip(s.arm.cmd)
        t = np.linalg.norm(far) / (speed / 1e3)
        if z < 30:  # sinks as fast as the others do, however far it goes sideways meanwhile
            t = abs(far[2]) / 0.03
            speed = float(np.clip(1e3 * np.linalg.norm(far) / t, 30, 150))
        t += 0.5  # to settle and let the fingers move
    return go(s, eyes.aim(eyes.now() + t), z, speed, turn)


def meet(s, eyes, mover, z, width, turn=None):
    """Get above the target, come down on it and set the gripper."""
    eyes.open = True
    for _ in range(35):  # watch it for a moment before setting off
        s._tick(s.arm.cmd)
    if not eyes.far.seen and not eyes.near.seen:
        return "lost: not seen in any picture"
    if mover == "ahead":
        for t in (turn, None):
            r = ahead(s, eyes, 60, 100, t)
            if r != "arrived":
                return r
        r = ahead(s, eyes, z, 30)
        if r == "arrived":
            s.command({"do": "grip", "width": width} if width else {"do": "grip", "close": True})
        return r
    r = go(s, eyes.aim(eyes.now() + 1.0), 60, 100, turn)
    if r != "arrived":
        return r
    slow = {"sink": 0.01} if mover == "servo_slow" else {}
    return s.chase(eyes.aim, eyes.now, z / 1e3, -width / GAP, plan=mover == "mpc", **slow)


def pick_and_place(s, what, mover):
    eyes, up = Eyes(s, what), {"do": "move", "by": [0, 0, 60]}
    place = s.cam.pixel_to_plane([s.scene.place_px], TABLE_Z)[0, :2]
    for s.tries in (1, 2):
        seen = cube_seen(s)
        if seen is None:
            return "cube not seen"
        s.command({"do": "grip", "width": 50})
        for turn in (seen[1], seen[1] + 90):
            if what == "cube":
                r = meet(s, eyes, mover, 10, 0, turn)
            else:
                r = go(s, seen[0] / 1e3, 60, 100, turn)
            if not r.startswith("unreach"):
                break
        else:
            return f"hover {r}"
        if what == "place" and r == "arrived":
            r = go(s, seen[0] / 1e3, 10, 30)
            s.command({"do": "grip", "close": True})
        eyes.open = what == "place"
        gap = s.command(up)["jaw_gap_mm"]
        if r != "arrived" or gap < 12:
            eyes.far, eyes.near = Track(), Track()
            eyes.due.clear()
            continue
        if what == "cube":
            r = go(s, place, 60, 100)
            r = go(s, place, 12, 30) if r == "arrived" else r
            s.command({"do": "grip", "width": 50})
        else:
            r = meet(s, eyes, mover, 12, 50)
        s.command(up)
        return "placed" if r == "arrived" else f"carry {r}"
    return "missed"


def episode(job):
    seed, what, mover, speed, cap = job
    fault = {"slide": what, "slide_speed": speed} if speed else {}
    scene = SimScene(seed, cap, fault=fault)
    # without a GPU, shadows are three quarters of the time a picture takes
    scene.env.model.vis.quality.shadowsize = 0
    s = (Session if mover == "ahead" else MpcSession)(scene)
    sent, tick = [], s._tick
    s._tick = lambda q: (tick(q), sent.append(s.arm.cmd[:5].copy()))[0]
    try:
        said = pick_and_place(s, what, mover)
    except (RuntimeError, ValueError) as exc:
        said = f"error: {exc}"
    acc = np.abs(np.diff(sent, 2, axis=0)).max(1) * HZ**2
    row = dict(
        seed=seed,
        mover=mover,
        said=said,
        tries=s.tries,
        acc=round(float(np.percentile(acc, 99)), 1),
    )
    return {**row, **s.command({"do": "done"})}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--what", choices=["place", "cube"], required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--speed", type=float, default=20)
    p.add_argument("--max-vel", type=float, default=1.0, help="joint cap in rad/s, 0.1 when live")
    p.add_argument("--mover", nargs="+", default=["ahead", "servo", "mpc"])
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out")
    a = p.parse_args()
    jobs = [
        (s, a.what, m, a.speed, a.max_vel) for s in range(a.start, a.start + a.n) for m in a.mover
    ]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=3) as pool:
        rows = pool.map(episode, jobs, 1)
    for r in rows:
        if not r["success"]:
            print({k: r[k] for k in ("seed", "mover", "said", "error_mm", "lifted_mm")})
    by = {m: {r["seed"]: r for r in rows if r["mover"] == m} for m in a.mover}
    for m, mine in by.items():
        mid = {k: float(np.median([r[k] for r in mine.values()])) for k in ("seconds", "acc")}
        err = np.percentile([r["error_mm"] for r in mine.values() if r["success"]] or [np.nan], 50)
        won = sum(r["success"] for r in mine.values())
        first = sum(r["success"] and r["tries"] == 1 for r in mine.values())
        print(
            m,
            fmt_rate(won, len(mine)),
            f"({first} at the first try)",
            f"error when placed {err:.1f} mm",
            mid,
        )
    rng = np.random.default_rng(0)
    for m in a.mover[:-1]:
        ours, other = by[a.mover[-1]], by[m]
        only = [
            sum(x[s]["success"] and not y[s]["success"] for s in x)
            for x, y in ((ours, other), (other, ours))
        ]
        d = [
            ours[s]["error_mm"] - other[s]["error_mm"]
            for s in ours
            if ours[s]["said"] == other[s]["said"] == "placed"
        ]
        if d:
            lo, hi = np.percentile(np.median(rng.choice(d, (5000, len(d))), axis=1), [2.5, 97.5])
            print(
                f"{a.mover[-1]} - {m}: error {np.median(d):+.1f} mm [{lo:.1f}, {hi:.1f}] "
                f"(n={len(d)} placed by both), only one succeeded {only[0]} to {only[1]}"
            )
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, default=float)


if __name__ == "__main__":
    main()
