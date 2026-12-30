"""Issue 009: somebody moves the thing, takes it out of the jaws, or points somewhere else.

    MUJOCO_GL=egl uv run python tracks/agent-teleop/reactive.py --start 48900 --n 10

Three drivers with the same skills (`assistant/chain.py`): `once` looks once and runs through,
`again` looks after every skill and tries again, `watch` also breaks a skill off while it runs.
"""

import argparse
import json
from collections import Counter

import mujoco
import numpy as np
from collect import spread

from robot_manipulator.assistant.chain import Chain
from robot_manipulator.assistant.mpc import MpcSession
from robot_manipulator.assistant.teleop import HZ, Session, SimScene
from robot_manipulator.eval.stats import fmt_rate
from robot_manipulator.sim.envs.cube_place import AREA_X, AREA_Y, TABLE_Z
from robot_manipulator.sim.objects import HELD_OUT, TRAIN, WIDER, corners, thing

EVENTS = ("none", "approach", "descend", "snatch", "goal")
DRIVERS = {  # watch, look again, close just above the table
    "once": (False, False, False),
    "again": (False, True, False),
    "watch": (True, True, False),
    "low": (True, True, True),
}
EVERY, LATE = 5, 5  # ticks between pictures, and until one is understood
AWAY = 0.8  # s the thing is in the person's hand


class Person:
    """Interferes once: takes the thing while the arm comes (approach, descend) or carries it
    (snatch) and puts it down elsewhere, or points at another place while it is carried (goal)."""

    def __init__(self, scene, event, seed):
        self.scene, self.event, self.rng = scene, event, np.random.default_rng([seed, 9])
        self.first = scene.env.first
        self.home = self.first[:2].copy()
        self.left, self.done = -1, event == "none"  # it starts in the person's hand

    def _free(self, others):
        for _ in range(500):
            p = np.array([self.rng.uniform(*AREA_X), self.rng.uniform(*AREA_Y)])
            if all(np.linalg.norm(p - o) > 0.07 for o in others):
                return p
        raise RuntimeError("no free spot")

    def _now(self):
        env, tip = self.scene.env, self.scene.arm.tip()
        far = np.linalg.norm(tip[:2] - env.cube()[:2])
        if self.event == "approach":
            return far < 0.08
        if self.event == "descend":  # the fingers are about to go around it
            top = env.cube()[2] + self.scene.env.side / 2
            return far < 0.03 and tip[2] < top + 0.02 and self.scene.arm.cmd[5] < -0.5
        way = np.linalg.norm(env.cube()[:2] - self.home)
        return self.scene.top > TABLE_Z + env.side / 2 + 0.03 and way > 0.03 and far < 0.05

    def put(self, pose):
        env = self.scene.env
        env.data.qvel[env._da : env._da + 6] = 0
        env.data.qpos[env._qa : env._qa + 7] = pose
        mujoco.mj_forward(env.model, env.data)
        self.left, self.scene.top = 0, env.cube()[2]

    def tick(self):
        env = self.scene.env
        if self.left:
            self.left -= 1
            env.data.qvel[env._da : env._da + 6] = 0
            env.data.qpos[env._qa : env._qa + 3] = [0.0, -0.6, 0.3]
            if not self.left:
                xy = self._free([env.place, self.home, self.scene.arm.tip()[:2]])
                a = self.rng.uniform(-np.pi, np.pi) / 2
                self.put([*xy, TABLE_Z + env.side / 2 + 0.001, np.cos(a), 0, 0, np.sin(a)])
        elif not self.done and self._now():
            self.done = True
            if self.event == "goal":
                env.place = self._free([env.place, self.home, env.cube()[:2]])
            else:
                self.left = int(AWAY * HZ)


class Eyes:
    """The workspace camera 10 times a second, 0.1 s late, with this scene's error and a little
    jitter. It sees nothing of the thing while the arm hides more than 40 % of it."""

    def __init__(self, scene, person, seed):
        env = scene.env
        self.scene, self.person, self.rng = scene, person, np.random.default_rng([seed, 8])
        m, d, self.body = env.model, env.data, env.model.body("cube").id
        self.local = (corners(m, d, self.body) - d.xpos[self.body]) @ d.xmat[self.body].reshape(
            3, 3
        )
        self.place_err = env.place_est[:2] - env.place
        self.err = env.cube_est[:2] - env.first[:2]
        self.cam = m.cam_pos[m.camera("workspace_cam").id].copy()
        self.pick = self.rng.choice(len(self.local), 24)
        self.t, self.due, self.thing, self.gone = 0, [], None, 0
        self.goal = env.place_est[:2].copy()

    def _look(self):
        m, d = self.scene.env.model, self.scene.env.data
        if self.person.left:
            return "gone"
        p = d.xpos[self.body] + self.local @ d.xmat[self.body].reshape(3, 3).T
        geom, clear = np.zeros(1, np.int32), 0
        for q in p[self.pick]:
            ray = q - self.cam
            hit = mujoco.mj_ray(m, d, self.cam, ray, None, 1, self.body, geom)
            clear += hit < 0 or hit > 0.99 or m.geom_bodyid[geom[0]] == 0
        if clear < 0.6 * len(self.pick):
            return "hidden"
        jitter = self.rng.normal(0, 0.0007, 2)
        return p[:, :2] + self.err + jitter, float(p[:, 2].max() - TABLE_Z)

    def update(self):
        self.t += 1
        if self.t % EVERY == 0:
            self.due.append((self.t + LATE, self._look(), self.scene.env.place + self.place_err))
        while self.due and self.due[0][0] <= self.t:
            _, what, self.goal = self.due.pop(0)
            self.thing = None if isinstance(what, str) else what
            # an empty spot in plain view, twice in a row, is not the arm being in the way
            self.gone = self.gone + 1 if isinstance(what, str) and what == "gone" else 0

    @property
    def goal(self):
        return self._goal

    @goal.setter
    def goal(self, v):
        self._goal = np.asarray(v, float)


class Handling:
    """What the thing goes through, from the simulator: nobody but the report sees it."""

    def __init__(self, scene, person):
        self.person = person
        self.scene, self.force, self.lean, self.fall, self.high = scene, [], 0.0, 0.0, None
        m = scene.env.model
        self.body = m.body("cube").id
        names = [f"pinc_{s}_{p}" for s in ("left", "right") for p in ("finger", "arm")]
        self.fingers = {m.body(n).id for n in names}

    def tick(self):
        m, d, f, total = self.scene.env.model, self.scene.env.data, np.zeros(6), 0.0
        for i in range(d.ncon):
            pair = {m.geom_bodyid[g] for g in d.contact.geom[i]}
            if self.body in pair and pair & self.fingers:
                mujoco.mj_contactForce(m, d, i, f)
                total += f[0]
        if self.person.left:  # in the person's hand: not our doing
            self.high = None
            return
        z = 1e3 * (self.scene.env.cube()[2] - TABLE_Z - self.scene.env.side / 2)
        if total > 0:
            self.force.append(total / 2)  # two fingers push against each other
            self.high = z
            if z > 5:
                up = d.xmat[self.body][8]
                self.lean = max(self.lean, float(np.degrees(np.arccos(np.clip(up, -1, 1)))))
        elif self.high is not None:
            self.fall, self.high = max(self.fall, self.high), None

    def row(self):
        f = np.array(self.force or [0.0])
        return dict(hold_n=round(float(np.median(f)), 1), peak_n=round(float(f.max()), 1),
                    lean_deg=round(self.lean), fall_mm=round(self.fall))  # fmt: skip


def episode(job):
    import gc

    gc.collect()
    seed, families, event, driver, mover, twin, torque = job
    family = families[np.random.default_rng([seed, 5]).integers(len(families))]
    fault = {"grip_force": (torque, torque)} if torque else None
    scene = SimScene(seed, fault=fault, thing=thing(family, seed), twin=twin)
    person, tick = Person(scene, event, seed), scene.tick
    eyes = Eyes(scene, person, seed)
    felt = Handling(scene, person)
    scene.tick = lambda: (tick(), person.tick(), felt.tick())[0]
    # the arm waits aside, as on the bench: tall things would not fit under its usual start
    s = (MpcSession if mover == "mpc" else Session)(scene)
    s.command({"do": "aside"})
    person.put(person.first)
    s.ticks = 0
    watch, again, low = DRIVERS[driver]
    chain = Chain(s, eyes, watch, again, low=low)
    row = dict(seed=seed, thing=scene.env.thing.name, event=event, driver=driver, mover=mover)
    try:
        said = chain.run()
    except (RuntimeError, ValueError) as exc:
        said = f"error: {exc}"
    out = s.command({"do": "done"})
    return {**row, "said": said, "log": chain.log, "happened": person.done, **out, **felt.row()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--event", nargs="+", default=EVENTS)
    p.add_argument("--driver", nargs="+", default=["once", "again", "watch"])
    p.add_argument("--mover", default="script", choices=["script", "mpc"])
    p.add_argument("--objects", default="all", choices=["all", "small", "wider", "scan", "stones"])
    p.add_argument("--twin", default="train")
    p.add_argument("--torque", type=float, help="gripper torque limit, share of stall torque; "
                   "not given: 0.3 to 1, drawn per scene, as in training")  # fmt: skip
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()
    small = TRAIN + HELD_OUT
    families = dict(all=small + WIDER, small=small, wider=WIDER, scan=("scan",),
                    stones=("gem", "pebble"))[a.objects]  # fmt: skip
    jobs = [
        (s, families, e, d, a.mover, a.twin, a.torque)
        for s in range(a.start, a.start + a.n)
        for e in a.event
        for d in a.driver
    ]
    rows = spread(episode, jobs, a.workers)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, default=float)
    for e in a.event:
        for d in a.driver:
            mine = [r for r in rows if (r["event"], r["driver"]) == (e, d)]
            won = [r for r in mine if r["success"]]
            sec = np.median([r["seconds"] for r in won]) if won else np.nan
            lost = Counter(r["thing"].split("-")[0] for r in mine if not r["success"])
            hit = sum(r["happened"] for r in mine)
            print(f"{e:9}{d:6}", fmt_rate(len(won), len(mine)), f"{sec:.0f} s, event in {hit}",
                  f"press>20N {sum(r['press_n'] > 20 for r in mine)}",
                  {k: float(np.median([r[k] for r in mine]))
                   for k in ("hold_n", "peak_n", "lean_deg", "fall_mm")}, dict(lost))  # fmt: skip


if __name__ == "__main__":
    main()
