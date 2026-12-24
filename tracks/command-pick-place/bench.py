"""Open-table pick and place in the bench twin: scene, perception levels, one scripted transfer, and
a score per stage. Simulation only.

    export MUJOCO_GL=egl
    uv run python tracks/command-pick-place/bench.py why --seed 30000     # factor study
    uv run python tracks/command-pick-place/bench.py check --seed 30000   # sanity runs

Gates and results: BLOG-NOTES.md. The oracle ladder is `LADDER`.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import mujoco
import numpy as np

from robot_manipulator.eval.stats import fmt_rate, mcnemar_p
from robot_manipulator.harness.backend import SimBackend
from robot_manipulator.ik.analytic import AnalyticIK
from robot_manipulator.rig.scripted import best_pitch, grip_opening, roll_for
from robot_manipulator.sim.envs.reach import HOME_ARM
from robot_manipulator.sim.model import ASSET_DIR, JOINTS, apply_joint_couplings, joint_ranges
from robot_manipulator.sim.randomize import DRConfig

TABLE = -0.0275
REACH = np.array([[0.16, -0.14], [0.29, 0.14]])  # the physical planner's box (assistant.transfer)
HOVER = 0.09
TRIES = 8  # grasps an oracle may try: 4 jaw angles x 2 heights
G = mujoco.mjtGeom


# ------------------------------------------------------------------ objects
def box(*s, at=(0, 0, 0)):
    return (G.mjGEOM_BOX, s, at, (1, 0, 0, 0))


def _part(kind, *s, at=(0, 0, 0), quat=(1, 0, 0, 0)):
    return (kind, s, at, quat)


LYING = (0.7071, 0, 0.7071, 0)  # cylinder / capsule axis along x
BALL, EGG, CAN, PILL = G.mjGEOM_SPHERE, G.mjGEOM_ELLIPSOID, G.mjGEOM_CYLINDER, G.mjGEOM_CAPSULE
# name: (parts, mass). Split by shape family, frozen 2026-12-24 before any training.
SEEN = {
    "cube24": ([box(0.012, 0.012, 0.012)], 0.015),
    "cube35": ([box(0.0175, 0.0175, 0.0175)], 0.03),
    "brick": ([box(0.03, 0.015, 0.012)], 0.04),
    "ball30": ([_part(BALL, 0.015)], 0.015),
    "dome": ([_part(EGG, 0.022, 0.022, 0.016)], 0.03),
    "tpiece": ([box(0.025, 0.0075, 0.01), box(0.0075, 0.015, 0.01, at=(0, 0.0225, 0))], 0.03),
}
HELD_OUT = {
    "can": ([_part(CAN, 0.018, 0.025)], 0.05),
    "marker": ([_part(CAN, 0.007, 0.05, quat=LYING)], 0.02),
    "pill": ([_part(PILL, 0.013, 0.02, quat=LYING)], 0.03),
    "slab": ([box(0.03, 0.02, 0.006)], 0.03),
    "bracket": ([box(0.025, 0.007, 0.012), box(0.007, 0.018, 0.012, at=(0.018, 0.025, 0))], 0.03),
    "mug": (
        [_part(CAN, 0.02, 0.025), box(0.008, 0.004, 0.015, at=(0.027, 0, 0))],
        0.06,
    ),
}

# New shape families for the ladder, frozen 2026-12-24 before any run on them. Not for debugging.
_HEX = [
    _part(G.mjGEOM_BOX, 0.016, 0.00924, 0.012, quat=(np.cos(a / 2), 0, 0, np.sin(a / 2)))
    for a in (0, np.pi / 3, 2 * np.pi / 3)
]
FRESH = {
    "spool": (
        [_part(CAN, 0.02, 0.003, at=(0, 0, z)) for z in (-0.015, 0.015)]
        + [_part(CAN, 0.01, 0.015)],
        0.03,
    ),
    "plus": ([box(0.028, 0.008, 0.009), box(0.008, 0.028, 0.009)], 0.03),
    "hexnut": (_HEX, 0.05),
    "egg": ([_part(EGG, 0.028, 0.018, 0.018)], 0.04),
    "dumbbell": (
        [_part(BALL, 0.014, at=(x, 0, 0)) for x in (-0.025, 0.025)]
        + [_part(PILL, 0.006, 0.02, quat=LYING)],
        0.04,
    ),
    "step": ([box(0.025, 0.018, 0.008), box(0.0125, 0.018, 0.008, at=(-0.0125, 0, 0.016))], 0.04),
    "bottle": ([_part(CAN, 0.016, 0.025), _part(CAN, 0.007, 0.01, at=(0, 0, 0.035))], 0.05),
    "channel": (
        [box(0.025, 0.02, 0.004)]
        + [box(0.025, 0.004, 0.01, at=(0, y, 0.014)) for y in (-0.016, 0.016)],
        0.03,
    ),
}


def make_model(objects: dict, timestep: float) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(ASSET_DIR / "scene_bench.xml"))
    for g in spec.geoms:
        if g.name in ("column", "camera_arm"):  # as in sim/rig.py: hulls touch, the real arm clears
            g.contype = g.conaffinity = 0
    for i, (name, (parts, mass)) in enumerate(objects.items()):
        b = spec.worldbody.add_body(
            name=name, pos=[1.0 + 0.2 * i, 1, -0.44]
        )  # parked on the room floor
        b.add_freejoint(name=name)
        for kind, size, at, quat in parts:
            b.add_geom(
                type=kind,
                size=list(size) + [0] * (3 - len(size)),
                pos=at,
                quat=quat,
                mass=mass / len(parts),
                friction=[0.6, 0.005, 0.002],
                condim=6,
                solref=[0.01, 1],
                rgba=[0.15 + 0.12 * i, 0.3, 0.8 - 0.12 * i, 1],
            )
    m = spec.compile()
    m.opt.timestep = timestep
    return m


@dataclass(frozen=True)
class Cfg:
    objects: str = "seen"  # seen | held_out | fresh | one object's name
    clutter: int = 0  # distractors
    see: str = "truth"  # truth | centre | mask+height | mask | click
    noise: float = 0.0  # m, extra detection error (sd per axis)
    aim: str = "pads"  # pads | tip: what is steered onto the object
    align: bool = True  # turn the jaws across the short side
    opening: str = "wide"  # wide | fit (object + 22 mm, as rig.scripted)
    trim: bool = True  # cancel sag from the encoders before closing
    speed: float = 0.5  # rad/s, the real arm's cap
    dr: bool = True  # actuator, play, friction and mass randomisation
    yaw: bool = True  # random object yaw
    timestep: float = 0.001
    solref: float = 0.002  # s, finger contact time constant (the shared model has 0.01)
    squeeze: float = 0.25  # rad commanded past the stalled jaw; None closes with full force
    friction: tuple = (0.5, 1.0)  # finger on object, assumed: measure it on the real fingers
    grasp: str = "script"  # script | oracle: best of TRIES | retry: script's grasp, TRIES jitters


class Abort(Exception):
    pass


class Bench:
    def __init__(self, cfg: Cfg):
        self.cfg = cfg
        pool = {**SEEN, **HELD_OUT, **FRESH}
        self.objects = {"seen": SEEN, "held_out": HELD_OUT, "fresh": FRESH}.get(cfg.objects) or {
            cfg.objects: pool[cfg.objects]
        }
        self.m = make_model(self.objects, cfg.timestep)
        dr = DRConfig(enabled=cfg.dr, joint_bias=0.01, link_mass=(1.0, 1.0))
        self.be = SimBackend(model=self.m, dr=dr)
        self.d = self.be.data
        self.ik = AnalyticIK()
        self.fk = self.ik.fk
        lo, hi = joint_ranges(self.fk.m, JOINTS)
        self.lo, self.hi = lo + 0.05, hi - 0.05
        self.bid = {n: self.m.body(n).id for n in self.objects}
        self.geoms = {
            n: [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == b]
            for n, b in self.bid.items()
        }
        self.renderer = None
        # the finger geoms have contact priority: their solref and friction decide every grasp
        fb = [self.m.body(n).id for n in ("pinc_left_finger", "pinc_right_finger")]
        self.fgeoms = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in fb]
        self.m.geom_solref[self.fgeoms, 0] = cfg.solref
        if cfg.solref < 0.01:
            self.m.geom_solimp[self.fgeoms, :3] = [0.95, 0.99, 0.0005]

    # -------------------------------------------------------------- scene
    def points(self, name):
        """Points on the object's surface in the base frame."""
        out = []
        u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 24), np.linspace(-np.pi / 2, np.pi / 2, 9))
        ball = np.c_[
            (np.cos(v) * np.cos(u)).ravel(), (np.cos(v) * np.sin(u)).ravel(), np.sin(v).ravel()
        ]
        for g in self.geoms[name]:
            s, t = self.m.geom_size[g], self.m.geom_type[g]
            if t == G.mjGEOM_BOX:
                p = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T * s
            elif t == G.mjGEOM_CYLINDER:
                c = np.c_[np.cos(u[0]), np.sin(u[0])] * s[0]
                p = np.vstack([np.c_[c, np.full(24, z)] for z in (-s[1], s[1])])
            elif t == G.mjGEOM_CAPSULE:
                p = ball * s[0] + np.c_[np.zeros((len(ball), 2)), np.sign(ball[:, 2]) * s[1]]
            else:
                p = ball * (s if t == G.mjGEOM_ELLIPSOID else s[0])
            out.append(self.d.geom_xpos[g] + p @ self.d.geom_xmat[g].reshape(3, 3).T)
        return np.vstack(out)

    def pos(self, name):
        return self.d.body(name).xpos.copy()

    def reset(self, seed: int):
        c, m = self.cfg, self.m
        # separate streams, so changing one factor leaves the other draws alone
        layout, phys, self.see_rng = (np.random.default_rng([seed, k]) for k in range(3))
        self.be.rng = np.random.default_rng([seed, 9])
        self.home = np.r_[HOME_ARM, 0.0]
        self.home[0] = 1.2  # out of the camera's view of the reach box
        self.be.reset(self.home)
        self.be._play[:] = 0
        names = list(self.objects)
        self.target = names[layout.integers(len(names))]
        others = [n for n in layout.permutation(names) if n != self.target][: c.clutter]
        active = [self.target, *others]
        self.pen = 0.0
        m.geom_friction[self.fgeoms, 0] = phys.uniform(*c.friction) if c.dr else np.mean(c.friction)
        if c.dr:
            self.be._play[:5] = np.radians([0.3, 1, 1, 0.7, 0]) * phys.uniform(0.5, 1.5)
        for n in names:
            k = phys.uniform(0.8, 1.5)
            if c.dr:
                m.body_mass[self.bid[n]] *= k
                m.body_inertia[self.bid[n]] *= k
        mujoco.mj_forward(m, self.d)
        spots, radii = [], []
        for n in active:
            adr = m.joint(n).qposadr[0]
            p = self.points(n) - self.pos(n)
            r = np.linalg.norm(p[:, :2], axis=1).max()
            for _ in range(500):
                xy = layout.uniform(*REACH)
                if all(np.linalg.norm(xy - q) > r + s + 0.012 for q, s in zip(spots, radii)):
                    break
            else:
                raise RuntimeError(f"no room for {n}, seed {seed}")
            spots.append(xy)
            radii.append(r)
            yaw = layout.uniform(-np.pi, np.pi)
            yaw = yaw if c.yaw else 0.0
            self.d.qpos[adr : adr + 7] = [
                *xy, TABLE - p[:, 2].min() + 0.001, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
            ]  # fmt: skip
        while True:  # free destination, at least 6 cm from the pick
            self.goal = layout.uniform(*REACH)
            gaps = [np.linalg.norm(self.goal - q) - s - radii[0] for q, s in zip(spots, radii)]
            if min(gaps[1:], default=1) > 0.012 and np.linalg.norm(self.goal - spots[0]) > 0.06:
                break
        for _ in range(20):
            self.be.command(self.home)
        self.cmd = self.home.copy()
        self.others0 = {n: self.pos(n) for n in others}
        self.z0 = self.pos(self.target)[2]
        for n in active:
            if self.points(n)[:, 2].min() < TABLE - 0.003:
                raise RuntimeError(f"{n} is not resting on the table, seed {seed}")

    # -------------------------------------------------------------- perception
    def cam_rays(self, uv):
        c = self.m.camera("workspace_cam").id
        f = 240 / np.tan(np.radians(self.m.cam_fovy[c]) / 2)
        d = np.c_[(uv[:, 0] - 319.5) / f, -(uv[:, 1] - 239.5) / f, -np.ones(len(uv))]
        return self.d.cam_xpos[c], d @ self.d.cam_xmat[c].reshape(3, 3).T

    def mask(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, 480, 640)
            self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.d, camera="workspace_cam")
        seg = self.renderer.render()
        geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        return np.isin(seg[..., 0], self.geoms[self.target]) & geom

    def perceive(self):
        """Where the script believes the object is: xy, height, long/short side, long-axis angle."""
        c = self.cfg
        pts = self.points(self.target)
        height = pts[:, 2].max() - TABLE
        if c.see == "truth":
            xy = pts[:, :2]
        else:
            ys, xs = np.nonzero(self.mask())
            if len(xs) < 20:
                raise Abort("not_visible")
            z = {"mask+height": height / 2, "mask": 0.015, "centre": 0.015, "click": 0.0}[c.see]
            uv = np.c_[xs, ys].astype(float)
            o, r = self.cam_rays(uv.mean(0, keepdims=True) if c.see == "click" else uv)
            xy = (o + r * ((TABLE + z - o[2]) / r[:, 2])[:, None])[:, :2]
            if c.see not in ("mask+height", "centre"):
                height = 0.024  # nothing measured: the panel's cube
        if c.see == "click":
            est = dict(xy=xy[0], long=0.024, short=0.024, angle=0.0)
        else:
            (x, y), (w, h), ang = cv2.minAreaRect((1000 * xy).astype(np.float32))
            est = dict(xy=np.array([x, y]) / 1000, long=max(w, h) / 1000, short=min(w, h) / 1000)
            est["angle"] = np.radians(ang + (90 if w < h else 0))
        if c.see == "centre":  # true centre and height, outline still from the image
            box = cv2.minAreaRect((1000 * pts[:, :2]).astype(np.float32))
            est["xy"] = np.array(box[0]) / 1000
        est["xy"] = est["xy"] + self.see_rng.normal(0, 1, 2) * c.noise
        est["height"] = height
        return est

    # -------------------------------------------------------------- motion
    def tick(self, q):
        self.cmd = q.copy()
        self.be.command(q)
        if any(w.number for w in (self.d.warning[k] for k in (4, 5, 6))):  # bad qpos, qvel, qacc
            raise Abort("unstable")
        for i in range(self.d.ncon):  # deepest finger-object contact, a validity check
            k = self.d.contact[i]
            bodies = {self.m.geom_bodyid[k.geom1], self.m.geom_bodyid[k.geom2]}
            if self.bid[self.target] in bodies and {k.geom1, k.geom2} & set(self.fgeoms):
                self.pen = max(self.pen, -k.dist)

    def close(self):
        """Close until the measured jaw stalls, then hold with a bounded squeeze."""
        if self.cfg.squeeze is None:
            return self.grip(-0.05)
        last = None
        for i in range(120):
            q = self.cmd.copy()
            q[5] = min(-0.05, q[5] + 0.02)
            self.tick(q)
            jaw = self.be.read()["q"][5]
            if i % 5 == 4:
                if last is not None and i > 10 and jaw - last < 0.02 and q[5] - jaw > 0.1:
                    break
                last = jaw
        q[5] = min(-0.05, jaw + self.cfg.squeeze)
        self.grip(q[5])

    def joints(self, goal):
        dist = np.abs(goal - self.cmd)
        n = max(1, int(np.ceil(max(dist[:5].max(), dist[5] / 4) / self.cfg.speed * 50)))
        for q in np.linspace(self.cmd, goal, n + 1)[1:]:
            self.tick(q)

    def grip(self, value):
        q = self.cmd.copy()
        q[5] = value
        self.joints(q)
        for _ in range(20):
            self.tick(q)

    def solve(self, p, pitch, roll):
        q = self.ik.solve(np.asarray(p, float), pitch, roll, seed=self.cmd, margin=0.05)
        if q is None:
            raise Abort("no_ik")
        return np.r_[q[:5], self.cmd[5]]

    def line(self, p, pitch, roll):
        a = self.fk.tip(self.cmd)
        for s in np.linspace(0, 1, max(2, int(np.linalg.norm(p - a) / 0.004)))[1:]:
            self.joints(self.solve(a + s * (p - a), pitch, roll))

    def settle(self, goal, pitch, roll):
        """Hold until still; with `trim`, integrate the encoder tip error into the command."""
        p = np.array(goal, float)
        for _ in range(10):
            q = self.cmd.copy()
            meas = []
            for _ in range(5):
                self.tick(q)
                meas.append(self.fk.tip(self.be.read()["q"]))
            err = goal - np.mean(meas[2:], axis=0)
            if not self.cfg.trim:
                if _ >= 3:
                    break
                continue
            if np.linalg.norm(err) < 0.002:
                break
            new = np.clip(p + 0.6 * err, goal - 0.02, goal + 0.02)
            try:
                q = self.solve(new, pitch, roll)
            except Abort:  # the correction is out of reach, the goal is not: keep the last one
                break
            p = new
            self.joints(q)
        return p - goal

    def fingers(self, q, grip):
        """Points of each finger relative to the IK tip (base frame) at gripper angle ``grip``."""
        m = self.fk.m
        if not hasattr(self, "_f"):
            self._fd, self._f = mujoco.MjData(m), []
            self._fadr = [m.joint(j).qposadr[0] for j in JOINTS]
            for n in ("pinc_left_finger", "pinc_right_finger"):
                for g in range(m.ngeom):
                    if m.geom_bodyid[g] == m.body(n).id and m.geom_contype[g]:
                        e = m.geom_dataid[g]
                        a = m.mesh_vertadr[e]
                        self._f.append((g, m.mesh_vert[a : a + m.mesh_vertnum[e]].copy()))
        d = self._fd
        d.qpos[self._fadr] = q = np.r_[q[:5], grip]
        apply_joint_couplings(m, d)
        mujoco.mj_kinematics(m, d)
        tip = self.fk.tip(q)
        return [d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T - tip for g, v in self._f]

    def plan(self, xy, height, theta, short):
        """(pitch, roll, tip point, finger height difference) for a grasp centred on xy.

        aim="pads": the fingertips swing up as they close, so the height comes from their lowest
        point over the whole closing motion, just above the table (higher only on tall objects)."""
        pads = self.cfg.aim == "pads"
        p = np.r_[xy, TABLE + 0.009]
        level = 0.0
        for _ in range(3 if pads else 1):
            up = np.r_[p[:2], TABLE + HOVER]
            pitch = best_pitch(self, p, also=(up,))
            if pitch is None:
                raise Abort("no_ik")
            roll = -np.pi / 2 if theta is None else roll_for(self, p, pitch, theta, also=(up,))
            if roll is None:
                raise Abort("no_ik")
            if pads:
                q = self.solve(p, pitch, roll)
                shut = grip_opening(short - 0.022)[0]  # jaws touching the object
                f = self.fingers(q, shut)
                ends = [x[x[:, 2] < x[:, 2].min() + 0.015].mean(0) for x in f]
                lows = [x[:, 2].min() for x in f]
                level = abs(lows[0] - lows[1])
                low = min(x[:, 2].min() for g in (-1.78, shut) for x in self.fingers(q, g))
                z = TABLE + max(0.0025, height / 2 - 0.008) - low
                p = np.r_[xy - ((ends[0] + ends[1]) / 2)[:2], z]
        return pitch, roll, p, level

    def grasp(self, e):
        """The script's plan, or with ``self.turn`` a grasp turned and raised by that much."""
        if self.turn is None:
            return self.script_grasp(e)
        turn, up = self.turn
        t = e["angle"] + np.pi / 2 + turn
        width = abs(e["short"] * np.cos(turn)) + abs(e["long"] * np.sin(turn))
        plan = self.plan(e["xy"], e["height"], t, min(width, 0.06))
        plan[2][2] += up
        return (*plan, t)

    def script_grasp(self, e):
        """Best plan over the allowed jaw directions: across the short side, or either side when
        the outline is nearly square; the one with the most level fingers wins."""
        if not self.cfg.align:
            return self.plan(e["xy"], e["height"], None, e["short"])
        th = [e["angle"] + np.pi / 2]
        if self.cfg.aim == "pads" and e["long"] < 1.2 * e["short"]:
            th.append(e["angle"])
        plans = []
        for t in th:
            try:
                plans.append((*self.plan(e["xy"], e["height"], t, e["short"]), t))
            except Abort:
                continue
        if not plans:
            raise Abort("no_ik")
        return min(plans, key=lambda x: x[3])

    # -------------------------------------------------------------- one attempt
    def run(self, seed: int) -> dict:
        """One seed. The oracle replays the same seed (same physics, same estimate) per grasp."""
        row, first = None, None
        for k in range(1 if self.cfg.grasp == "script" else TRIES):
            self.turn, self.jitter = None, np.zeros(3)
            if k and self.cfg.grasp == "oracle":
                self.turn = (np.pi / 4 * (k % 4), 0.006 * (k // 4))
            elif k:
                sd = [0.001, 0.001, np.radians(2)]
                self.jitter = np.random.default_rng([seed, 100 + k]).normal(0, sd)
            row = self.attempt(seed)
            first = first or row
            if row["end"] == "placed":
                return dict(row, tries=k + 1)
        return dict(first, tries=TRIES)

    def attempt(self, seed: int) -> dict:
        self.reset(seed)
        true = self.points(self.target)
        (tx, ty), _, _ = cv2.minAreaRect((1000 * true[:, :2]).astype(np.float32))
        row = dict(seed=seed, target=self.target, end="", loc_mm=None, place_mm=None)
        try:
            e = self.perceive()
            row["loc_mm"] = round(1000 * float(np.linalg.norm(e["xy"] - [tx / 1000, ty / 1000])), 1)
            row["height_mm"] = round(1000 * float(e["height"] - true[:, 2].max() + TABLE), 1)
            e["xy"], e["angle"] = e["xy"] + self.jitter[:2], e["angle"] + self.jitter[2]
            self.transfer(e)
            row["end"] = "placed"
        except Abort as err:
            row["end"] = str(err)
        x = self.points(self.target)
        self.d.qvel[:] = 0
        row["place_mm"] = round(
            1000 * float(np.linalg.norm(self.pos(self.target)[:2] - self.goal)), 1
        )
        moved = [np.linalg.norm(self.pos(n)[:2] - p[:2]) for n, p in self.others0.items()]
        row["pen_mm"] = round(1000 * float(self.pen), 1)
        row["others_mm"] = round(1000 * float(max(moved, default=0)), 1)
        if row["end"] == "placed" and (row["place_mm"] > 20 or x[:, 2].min() > TABLE + 0.01):
            row["end"] = "misplaced"
        return row

    def lifted(self, dz=0.03):
        return self.pos(self.target)[2] > self.z0 + dz

    def transfer(self, e):
        c = self.cfg
        wide = -1.78 if c.opening == "wide" else grip_opening(e["short"])[0]
        a = self.grasp(e)
        try:
            b = self.plan(self.goal, e["height"], a[4] if c.align else None, e["short"])
        except Abort:  # the object's final yaw is not part of the command: any reachable one
            b = self.plan(self.goal, e["height"], None, e["short"])
        b[2][2] += 0.003
        up, over = np.zeros(3), np.zeros(3)
        up[2], over[2] = TABLE + HOVER - a[2][2], TABLE + HOVER - b[2][2]
        self.grip(wide)
        self.joints(self.solve(a[2] + up, a[0], a[1]))
        self.settle(a[2] + up, a[0], a[1])
        self.line(a[2], a[0], a[1])
        shift = self.settle(a[2], a[0], a[1])
        self.close()
        self.line(a[2] + up + shift, a[0], a[1])
        self.settle(a[2] + up, a[0], a[1])
        if not self.lifted():
            raise Abort("not_grasped")
        self.joints(self.solve(b[2] + over, b[0], b[1]))
        self.settle(b[2] + over, b[0], b[1])
        if not self.lifted():
            raise Abort("dropped")
        self.line(b[2], b[0], b[1])
        self.settle(b[2], b[0], b[1])
        # open past the width we hold: a fixed opening kept wide objects in the jaws
        self.grip(max(-1.78, min(-1.2, self.be.read()["q"][5] - 0.5)))
        self.line(b[2] + over, b[0], b[1])
        self.settle(b[2] + over, b[0], b[1])


# ---------------------------------------------------------------------- studies
# both setups as they were: soft fingers, full squeeze, finger friction always 1.0
SOFT = dict(solref=0.01, squeeze=None, friction=(1.0, 1.0))
PANEL = Cfg("cube24", aim="tip", align=False, trim=False, speed=1.5, dr=False, yaw=False, **SOFT)
RIG = Cfg(
    "cube35", aim="tip", align=True, trim=False, speed=0.5, dr=True, yaw=True, opening="fit", **SOFT
)
WHY = {
    "panel": PANEL,
    "panel, 35 mm cube": replace(PANEL, objects="cube35"),
    "panel, random yaw": replace(PANEL, yaw=True),
    "panel, yaw + aligned jaws": replace(PANEL, yaw=True, align=True),
    "panel, narrow opening": replace(PANEL, opening="fit"),
    "panel, real speed": replace(PANEL, speed=0.5),
    "panel, randomised physics": replace(PANEL, dr=True),
    "panel, 6 mm noise": replace(PANEL, noise=0.006),
    "panel, stiff fingers": replace(PANEL, solref=0.002),
    "rig-like": RIG,
    "rig-like, wide opening": replace(RIG, opening="wide"),
    "rig-like, pads + trim": replace(RIG, aim="pads", trim=True),
    "rig-like, stiff fingers": replace(RIG, solref=0.002),
}
BASE = Cfg()
CHECK = {"seen, truth": BASE}  # held-out shapes are not for debugging
CONTACT = {
    f"solref {r}, {'full force' if q is None else 'bounded'}": replace(BASE, solref=r, squeeze=q)
    for r in (0.01, 0.004, 0.002)
    for q in (None, 0.25)
}
STEP = {f"{1000 * t:g} ms step": replace(BASE, timestep=t) for t in (0.001, 0.0005)}
EYES = Cfg(
    "fresh", see="mask", noise=0.004
)  # one camera: outline, assumed height, 4 mm calibration
LADDER = {
    "script": EYES,
    "+ perfect location": replace(EYES, see="centre", noise=0.0),
    "+ perfect grasp": replace(EYES, grasp="oracle"),
    "+ both": replace(EYES, see="centre", noise=0.0, grasp="oracle"),
    "+ retries only (luck)": replace(EYES, grasp="retry"),
    "+ location + outline": replace(EYES, see="truth", noise=0.0),
}
# how large must the camera error get before location is the weak stage? (exploratory)
BLUR = {f"{1000 * e:g} mm per axis": replace(EYES, noise=e) for e in (0.008, 0.012, 0.016)}


def chunk(job):
    cfg, seeds = job
    b = Bench(cfg)
    return [b.run(s) for s in seeds]


def study(arms, n, seed, workers, out):
    step = 10
    jobs = [
        (c, range(seed + i, seed + min(i + step, n)))
        for c in arms.values()
        for i in range(0, n, step)
    ]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(chunk, jobs))
    k = len(parts) // len(arms)
    res = {a: sum(parts[i * k : (i + 1) * k], []) for i, a in enumerate(arms)}
    if out:
        Path(out).write_text(json.dumps(res))
    first = np.array([r["end"] == "placed" for r in next(iter(res.values()))])
    for a, rows in res.items():
        ok = np.array([r["end"] == "placed" for r in rows])
        held = sum(r["end"] in ("placed", "misplaced", "dropped") for r in rows)
        b, c = int((ok & ~first).sum()), int((~ok & first).sum())
        loc = np.median([r["loc_mm"] for r in rows if r["loc_mm"] is not None])
        print(f"{a:28s} placed {fmt_rate(int(ok.sum()), n)}  lifted {held}/{n}  loc {loc:.0f} mm")
        ends = dict(Counter(r["end"] for r in rows))
        pen = np.percentile([r["pen_mm"] for r in rows], [50, 95])
        print(f"{'':28s} finger sinks into object: median {pen[0]:.1f}, p95 {pen[1]:.1f} mm")
        print(f"{'':28s} vs first {b}/{c} p={mcnemar_p(b, c):.2g}  {ends}")
        if len({r["target"] for r in rows}) > 1:
            t = Counter(r["target"] for r in rows)
            w = Counter(r["target"] for r in rows if r["end"] == "placed")
            print(f"{'':28s} {dict((x, f'{w[x]}/{t[x]}') for x in sorted(t))}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("why", "check", "contact", "step", "ladder", "blur"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--objects", help="override the object set, e.g. seen for a dry run")
    a = ap.parse_args()
    arms = dict(why=WHY, check=CHECK, contact=CONTACT, step=STEP, ladder=LADDER, blur=BLUR)[a.what]
    if a.objects:
        arms = {k: replace(c, objects=a.objects) for k, c in arms.items()}
    study(arms, a.n, a.seed, a.workers, a.out)
