"""Open-table pick and place in the bench twin: scene, perception levels, one scripted transfer, and
a score per stage. Simulation only.

    export MUJOCO_GL=egl
    uv run python tracks/command-pick-place/bench.py why --seed 30000     # factor study
    uv run python tracks/command-pick-place/bench.py check --seed 30000   # sanity runs

Gates and results: BLOG-NOTES.md. The oracle ladder is `LADDER`.
"""

import argparse
import gc
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import clear
import cv2
import mujoco
import numpy as np

from robot_manipulator.eval.stats import fmt_rate, mcnemar_p
from robot_manipulator.harness.backend import SimBackend
from robot_manipulator.ik.analytic import AnalyticIK
from robot_manipulator.rig.scripted import PITCHES, best_pitch, grip_opening, roll_for
from robot_manipulator.sim.envs.reach import HOME_ARM
from robot_manipulator.sim.model import ASSET_DIR, JOINTS, apply_joint_couplings, joint_ranges
from robot_manipulator.sim.randomize import DRConfig

TABLE = -0.0275
REACH = np.array([[0.16, -0.14], [0.29, 0.14]])  # the physical planner's box (assistant.transfer)
HOVER = 0.09
# free gap between the fingertip meshes at each jaw angle (not rig.scripted.GRIP_TABLE, which says
# up to 18 mm more; which one is right for the real gripper is not measured yet)
GAP_RAD = np.array([0.05, 0.2, 0.4, 0.8, 1.2, 1.78])
GAP_M = np.array([0.0018, 0.0072, 0.0146, 0.0302, 0.0462, 0.0687])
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

# Second clean set, frozen 2026-12-24 before any run on it, for the smarter-grip test.
_TRI = [
    _part(
        G.mjGEOM_BOX, 0.024, 0.006, 0.01,
        at=(-0.0139 * np.sin(a), 0.0139 * np.cos(a), 0),
        quat=(np.cos(a / 2), 0, 0, np.sin(a / 2)),
    )
    for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)
]  # fmt: skip
FRESH2 = {
    "key": (
        [_part(CAN, 0.015, 0.004, at=(-0.02, 0, 0)), box(0.022, 0.005, 0.004, at=(0.012, 0, 0))],
        0.02,
    ),
    "tee": ([box(0.03, 0.006, 0.008), box(0.006, 0.02, 0.008, at=(0, -0.026, 0))], 0.03),
    "zigzag": (
        [box(0.018, 0.009, 0.01, at=(x, -0.75 * x, 0)) for x in (-0.012, 0.012)],
        0.035,
    ),
    "tri": (_TRI, 0.03),
    "mushroom": (
        [_part(CAN, 0.009, 0.014), _part(EGG, 0.021, 0.021, 0.011, at=(0, 0, 0.018))],
        0.03,
    ),
    "pear": ([_part(BALL, 0.019), _part(BALL, 0.012, at=(0.024, 0, -0.007))], 0.04),
    "drum": ([_part(CAN, 0.022, 0.014)], 0.05),
    "handle": (
        [_part(PILL, 0.009, 0.026, quat=LYING), box(0.006, 0.016, 0.009, at=(0.024, 0, 0))],
        0.035,
    ),
}


def stands_still(parts, mass) -> bool:
    """Tilted by 3 degrees and let go: does it come back? An egg on its tip does not."""
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=G.mjGEOM_PLANE, size=[1, 1, 0.1], friction=[0.6, 0.005, 0.002])
    b = spec.worldbody.add_body(name="x", pos=[0, 0, 0.1])
    b.add_freejoint()
    for kind, size, at, quat in parts:
        b.add_geom(type=kind, size=list(size) + [0] * (3 - len(size)), pos=at, quat=quat,
                   mass=mass / len(parts), friction=[0.6, 0.005, 0.002], condim=6)  # fmt: skip
    m = spec.compile()
    m.opt.timestep = 0.002
    for a in np.radians([37, 127, 217, 307]):
        d = mujoco.MjData(m)
        d.qpos[3:] = np.cos(0.026), np.sin(0.026) * np.cos(a), np.sin(0.026) * np.sin(a), 0
        mujoco.mj_forward(m, d)
        while d.ncon == 0 and d.qpos[2] > 0:  # lower it until it touches
            d.qpos[2] -= 0.0005
            mujoco.mj_forward(m, d)
        mujoco.mj_step(m, d, 5000)
        up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)  # cosine of the remaining tilt
        if np.linalg.norm(d.qpos[:2]) > 0.004 or up < np.cos(np.radians(2)):
            return False
    return True


@lru_cache
def random_shapes(seed: int, n: int = 16) -> dict:
    """n random objects of 1-3 rounded or square parts that this gripper can hold: an endless
    supply of shapes nobody has looked at. Largest outline side 25-75 mm, height 10-45 mm."""
    rng, out = np.random.default_rng([seed, 77]), {}
    while len(out) < n:
        h, parts = rng.uniform(0.005, 0.02), []
        for k in range(rng.integers(1, 4)):
            a = rng.uniform(0, np.pi) if k else 0.0
            at = (*(rng.uniform(-0.018, 0.018, 2) if k else (0, 0)), 0)
            long, half = rng.uniform(0.01, 0.034), rng.uniform(0.005, 0.02)
            kind = rng.integers(3)
            if kind == 0:
                quat = (np.cos(a / 2), 0, 0, np.sin(a / 2))
                parts.append(_part(G.mjGEOM_BOX, long, half, h, at=at, quat=quat))
            elif kind == 1:
                parts.append(_part(CAN, half, h, at=at))
            else:
                parts.append(_part(EGG, max(half, 0.008), max(half, 0.008), h, at=at))
        xy = []
        for kind, size, at, quat in parts:
            u = np.linspace(0, 2 * np.pi, 40)
            c = np.c_[np.cos(u), np.sin(u)]
            if kind == G.mjGEOM_BOX:
                c = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], float) * size[:2]
                a = 2 * np.arctan2(quat[3], quat[0])
                c = c @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            else:
                c = c * size[0]
            xy.append(c + at[:2])
        _, wh, _ = cv2.minAreaRect((1000 * np.vstack(xy)).astype(np.float32))
        if min(wh) < 45 and 25 < max(wh) < 75 and min(wh) > 10:
            mass = rng.uniform(0.015, 0.05)
            if stands_still(parts, mass):
                out[f"r{seed}_{len(out)}"] = (parts, mass)
    return out


@lru_cache
def simple_shapes(seed: int, n: int = 16) -> dict:
    """n random boxes and cans, like most things on a desk: 16-40 mm across, 12-40 mm high."""
    rng, out = np.random.default_rng([seed, 78]), {}
    while len(out) < n:
        h, half = rng.uniform(0.006, 0.02), rng.uniform(0.008, 0.02)
        if rng.random() < 0.65:
            parts = [_part(G.mjGEOM_BOX, rng.uniform(half, 0.03), half, h)]
        else:
            parts = [_part(CAN, half, h)]
        mass = rng.uniform(0.015, 0.05)
        if stands_still(parts, mass):
            out[f"s{seed}_{len(out)}"] = (parts, mass)
    return out


def make_model(objects: dict, timestep: float) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(ASSET_DIR / "scene_bench.xml"))
    for g in spec.geoms:
        if g.name in ("column", "camera_arm"):  # as in sim/rig.py: hulls touch, the real arm clears
            g.contype = g.conaffinity = 0
    for i, (name, (parts, mass)) in enumerate(objects.items()):
        b = spec.worldbody.add_body(
            name=name, pos=[1.0 + 0.2 * (i % 8), 1 + 0.2 * (i // 8), -0.44]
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
    objects: str = "seen"  # seen | held_out | fresh | fresh2 | dev | one object's name
    clutter: int = 0  # neighbours, placed close around the target
    gap: tuple = (0.004, 0.03)  # m, free space between the target's and a neighbour's circles
    packed: bool = False  # neighbours flush against the target's sides (convex shapes only)
    limit: float | None = (
        None  # N on a neighbour at which the arm stops and backs off (ideal guard)
    )
    clear: str = ""  # touching neighbours: none | random | push | aside | coin | switch (clear.py)
    budget: int = 6  # actions per episode in touching scenes: grip, push or set aside
    persist: bool = (
        False  # after a missed grip, clear another close neighbour before gripping again
    )
    blocks: str = (
        "both"  # what neighbours do: both | view (photo) | touch (contact) | none (same layout)
    )
    room: str = "ignore"  # ignore | plan: choose grip and opening to miss the neighbours seen
    see: str = "truth"  # truth | centre | mask+height | mask | click
    park: float = 1.2  # rad, base angle while a photo is taken; at 1.2 the gripper hides a corner
    split: str = ""  # neighbours from pixels: "" one patch for all | lump | sam (one by one)
    ask: str = ""  # a second click in later photos: "" never | unsure | random | always
    eyes: str = "ideal"  # ideal outlines | from pixels: diff | sam (see eyes.py)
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
    obj_solref: float = 0.01  # s, the same for the objects among themselves and on the table
    squeeze: float = 0.25  # rad commanded past the stalled jaw; None closes with full force
    friction: tuple = (0.5, 1.0)  # finger on object, assumed: measure it on the real fingers
    grasp: str = "script"  # script | oracle: best of TRIES | retry: script's grasp, TRIES jitters
    level: bool = False  # straighten the wrist on the way down: hover and grasp pitch may differ
    pick: str = "side"  # side: across the short side | flat: flattest pair of outline edges
    looks: int = 1  # attempts within one episode; misses are noticed from the jaw encoder
    again: str = "photo"  # between attempts: photo (new estimate, checks the result) | blind


class Abort(Exception):
    pass


class QuickIK(AnalyticIK):
    """Same answers, less work: skip the polish of poses > 2 rad outside the joint limits, and
    remember recent solutions. Planning was 60 % of an episode's time."""

    def __init__(self):
        super().__init__()
        self.poses = lru_cache(20000)(self._poses)

    def _poses(self, p, phi, roll):
        at, near = np.array(p), []
        for q in self.branches(at, phi, roll):
            if self.within_limits(q, -2.0):  # closer ones can jump back into the limits
                near.append(self.polish(q, np.r_[at, phi]))
        return near

    def solve(self, p, phi, roll=0.0, seed=None, margin=0.0, polish=True):
        if not polish:
            return super().solve(p, phi, roll, seed, margin, polish)
        sols = self.poses(tuple(np.asarray(p, float).tolist()), float(phi), float(roll))
        sols = [q.copy() for q in sols if self.within_limits(q, margin)]
        if seed is not None:
            sols.sort(key=lambda q: float(np.abs(q[:5] - seed[:5]).max()))
        return sols[0] if sols else None


class Bench:
    Abort = Abort

    def __init__(self, cfg: Cfg, seed: int | None = None):
        """With ``seed``, the model holds only the objects that seed uses (faster)."""
        self.cfg, self.eyes = cfg, None
        pool = {**SEEN, **HELD_OUT, **FRESH, **FRESH2}
        self.objects = {
            "seen": SEEN,
            "held_out": HELD_OUT,
            "fresh": FRESH,
            "fresh2": FRESH2,
            "dev": {**SEEN, **HELD_OUT, **FRESH},
        }.get(cfg.objects) or {cfg.objects: pool.get(cfg.objects)}
        if ":" in cfg.objects:  # random:<seed> or simple:<seed>
            kind, k = cfg.objects.split(":")
            self.objects = dict(random=random_shapes, simple=simple_shapes)[kind](int(k))
        self.names = list(self.objects)
        if seed is not None:
            use = self.draw(np.random.default_rng([seed, 0]))
            self.objects = {n: self.objects[n] for n in use}
        self.m = make_model(self.objects, cfg.timestep)
        self.photo = mujoco.MjData(self.m)  # what the camera sees may differ from what is there
        dr = DRConfig(enabled=cfg.dr, joint_bias=0.01, link_mass=(1.0, 1.0))
        self.be = SimBackend(model=self.m, dr=dr)
        self.d = self.be.data
        self.ik = QuickIK()
        self.fk = self.ik.fk
        lo, hi = joint_ranges(self.fk.m, JOINTS)
        self.lo, self.hi = lo + 0.05, hi - 0.05
        self.bid = {n: self.m.body(n).id for n in self.objects}
        self.geoms = {
            n: [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == b]
            for n, b in self.bid.items()
        }
        self.owner = {g: n for n, gs in self.geoms.items() for g in gs}
        self.guard, self.press, self.hardest = True, [], 0.0
        self.renderer = None
        # the finger geoms have contact priority: their solref and friction decide every grasp
        fb = [self.m.body(n).id for n in ("pinc_left_finger", "pinc_right_finger")]
        self.fgeoms = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in fb]
        self.m.geom_solref[self.fgeoms, 0] = cfg.solref
        for g in self.geoms.values():
            self.m.geom_solref[g, 0] = cfg.obj_solref
        if cfg.solref < 0.01:
            self.m.geom_solimp[self.fgeoms, :3] = [0.95, 0.99, 0.0005]

    # -------------------------------------------------------------- scene
    def draw(self, layout):
        """The target and its neighbours, by name."""
        target = self.names[layout.integers(len(self.names))]
        others = [n for n in layout.permutation(self.names) if n != target]
        return [target, *(str(n) for n in others[: self.cfg.clutter])]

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
        self.seed, self.seen_iou = seed, []
        self.gripped = True  # was the last action a grip of the target?
        self.clicks, self.coin = 0, np.random.default_rng([seed, 9])  # its own dice: until it
        # asks, an episode is identical to the one that never asks
        self.picks, self.jaw, self.held = [], [], []  # what later photos were judged by
        self.seen_near = []  # was each true neighbour outlined, photo by photo
        if self.eyes is not None:
            self.eyes.close()
        self.eyes = None
        # separate streams, so changing one factor leaves the other draws alone
        layout, phys, self.see_rng = (np.random.default_rng([seed, k]) for k in range(3))
        self.be.rng = np.random.default_rng([seed, 9])
        # calibration error: one offset per episode, the same in every photo
        self.cam_err = self.see_rng.normal(0, 1, 2) * c.noise
        self.home = np.r_[HOME_ARM, 0.0]
        self.home[0] = c.park  # beside the table, out of the camera's view
        self.be.reset(self.home)
        self.be._play[:] = 0
        active = self.draw(layout)
        self.target, others = active[0], active[1:]
        self.pen = 0.0
        m.geom_friction[self.fgeoms, 0] = phys.uniform(*c.friction) if c.dr else np.mean(c.friction)
        if c.dr:
            self.be._play[:5] = np.radians([0.3, 1, 1, 0.7, 0]) * phys.uniform(0.5, 1.5)
        for n in self.names:
            k = phys.uniform(0.8, 1.5)
            if c.dr and n in self.bid:
                m.body_mass[self.bid[n]] *= k
                m.body_inertia[self.bid[n]] *= k
        mujoco.mj_forward(m, self.d)
        if not any(self.lay_out(active, layout) for _ in range(200)):
            raise RuntimeError(f"no layout, seed {seed}")
        self.active, self.shown = active, self.d.qpos.copy()
        if c.blocks in ("view", "none"):  # not really there: put them back on the floor
            for n in others:
                adr = m.joint(n).qposadr[0]
                self.d.qpos[adr : adr + 7] = m.qpos0[adr : adr + 7]
        for _ in range(20):
            self.be.command(self.home)
        self.cmd = self.home.copy()
        self.others0 = {n: self.pos(n) for n in others}
        self.z0 = self.pos(self.target)[2]
        for n in active if c.blocks in ("both", "touch") else active[:1]:
            if self.points(n)[:, 2].min() < TABLE - 0.003:
                raise RuntimeError(f"{n} is not resting on the table, seed {seed}")

    def lay_out(self, active, layout) -> bool:
        """Put the target, its neighbours and the destination down; False if they do not fit."""
        c, m = self.cfg, self.m
        spots, radii = [], []
        if c.packed:
            flat = [clear.hull((self.points(n) - self.pos(n))[:, :2]) for n in active]
            pack = clear.pack(flat, layout, REACH)
            if pack is None:
                return False
        for k, n in enumerate(active):
            adr = m.joint(n).qposadr[0]
            p = self.points(n) - self.pos(n)
            r = np.linalg.norm(p[:, :2], axis=1).max()
            for _ in range(2000):
                if c.packed:
                    xy = pack[k][0]
                    break
                xy = layout.uniform(*REACH)
                if spots:  # neighbours: in a ring around the target, anywhere on the table
                    a = layout.uniform(-np.pi, np.pi)
                    d = radii[0] + r + layout.uniform(*c.gap)
                    xy = spots[0] + d * np.array([np.cos(a), np.sin(a)])
                    if not (0.12 < xy[0] < 0.36 and abs(xy[1]) < 0.2):
                        continue
                if all(np.linalg.norm(xy - q) > r + s + 0.004 for q, s in zip(spots, radii)):
                    break
            else:
                return False
            spots.append(xy)
            radii.append(r)
            yaw = layout.uniform(-np.pi, np.pi)
            yaw = pack[k][1] if c.packed else yaw if c.yaw else 0.0
            self.d.qpos[adr : adr + 7] = [
                *xy, TABLE - p[:, 2].min() + 0.001, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
            ]  # fmt: skip
        for _ in range(500):  # free destination, at least 6 cm from the pick
            self.goal = layout.uniform(*REACH)
            gaps = [np.linalg.norm(self.goal - q) - s - radii[0] for q, s in zip(spots, radii)]
            if min(gaps[1:], default=1) > 0.025 and np.linalg.norm(self.goal - spots[0]) > 0.06:
                return True
        return False

    # -------------------------------------------------------------- perception
    def cam_rays(self, uv):
        c = self.m.camera("workspace_cam").id
        f = 240 / np.tan(np.radians(self.m.cam_fovy[c]) / 2)
        d = np.c_[(uv[:, 0] - 319.5) / f, -(uv[:, 1] - 239.5) / f, -np.ones(len(uv))]
        return self.d.cam_xpos[c], d @ self.d.cam_xmat[c].reshape(3, 3).T

    def to_photo(self, p):
        c = self.m.camera("workspace_cam").id
        q = (p - self.d.cam_xpos[c]) @ self.d.cam_xmat[c].reshape(3, 3)
        f = 240 / np.tan(np.radians(self.m.cam_fovy[c]) / 2)
        return 319.5 - f * q[0] / q[2], 239.5 + f * q[1] / q[2]

    def see_scene(self, parked=False):
        """What the camera sees; ``parked``: the table before anything was put on it."""
        d, floor = self.photo, self.m.qpos0
        d.qpos[:] = self.d.qpos
        for n in self.active if parked else self.active[1:]:
            i = slice(self.m.joint(n).qposadr[0], self.m.joint(n).qposadr[0] + 7)
            if parked or self.cfg.blocks in ("touch", "none"):
                d.qpos[i] = floor[i]
            elif self.cfg.blocks == "view":
                d.qpos[i] = self.shown[i]
        mujoco.mj_forward(self.m, d)
        return d

    def masks(self):
        """Pixels of each active object, as an ideal segmenter would give them."""
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, 480, 640)
            self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.see_scene(), camera="workspace_cam")
        seg = self.renderer.render()
        geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        return {n: np.isin(seg[..., 0], self.geoms[n]) & geom for n in self.active}

    def look(self):
        """Target outline and the rest of the table from a photo. The person clicks once; for a
        later photo the script has to find the object again by itself."""
        import eyes

        true = self.masks()
        if self.eyes is None:
            if np.count_nonzero(true[self.target]) < 20:
                raise Abort("not_visible")
            self.eyes = eyes.Eyes(self, self.seed)
            rgb = self.eyes.shot()
            uv = self.eyes.click(true[self.target])
        else:
            rgb = self.eyes.shot()
            goal = self.to_photo(np.r_[self.goal, TABLE + 0.01])
            if self.cfg.split:
                uv = self.eyes.find_among(rgb, goal, self.gripped)
            else:
                uv = self.eyes.find_again(rgb, goal)
            if self.cfg.split:
                right = uv is not None and bool(true[self.target][uv[1], uv[0]])
                self.picks.append(
                    [right, self.gripped, [round(c, 2) for c in self.eyes.costs[:3]]]
                    + [self.jaw, self.held, int(np.count_nonzero(true[self.target]))]
                )
                if self.ask(uv):
                    self.clicks += 1
                    if np.count_nonzero(true[self.target]) < 20:
                        raise Abort("not_visible")
                    uv = self.eyes.click(true[self.target])
            if uv is None:
                raise Abort("lost")
        mask, fore = self.eyes.outline(rgb, uv, self.cfg.eyes)
        self.eyes.remember(rgb, mask, uv)
        self.seen_iou.append(round(eyes.iou(mask, true[self.target]), 2))
        if not self.cfg.split:
            return mask, [fore & ~mask]
        rest = self.eyes.neighbours(rgb, fore, mask, self.cfg.split)
        for n in self.active[1:]:
            self.seen_near.append(max((eyes.iou(true[n], m) for m in rest), default=0) > 0.5)
        return mask, rest

    def ask(self, uv):
        """Should the person click the target again in this photo? unsure: nothing fits well, or the
        jaws carried something and yet the target's old place has not changed."""
        if self.cfg.ask == "random":  # as often as "unsure", at moments that mean nothing
            return self.coin.random() < ASK_RATE
        if self.cfg.ask == "unsure":
            costs = self.eyes.costs
            return uv is None or (costs[0] > 1.5 if costs else len(self.jaw) == 2 and self.gripped)
        return self.cfg.ask == "always"

    def to_table(self, mask, z):
        ys, xs = np.nonzero(mask)
        o, ray = self.cam_rays(np.c_[xs, ys].astype(float))
        return (o + ray * ((TABLE + z - o[2]) / ray[:, 2])[:, None])[:, :2]

    def perceive(self):
        """Where the script believes the object is: xy, height, long/short side, long-axis angle."""
        c = self.cfg
        pts = self.points(self.target)
        height = pts[:, 2].max() - TABLE
        if c.see == "truth":
            xy = pts[:, :2]
        else:
            if c.eyes == "ideal":
                seen = self.masks()
                target, rest = seen[self.target], [seen[n] for n in self.active[1:]]
            else:
                target, rest = self.look()
            ys, xs = np.nonzero(target)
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
            xy = xy + np.array(box[0]) / 1000 - est["xy"]
            est["xy"] = np.array(box[0]) / 1000
        est["xy"] = est["xy"] + self.cam_err
        est["pts"] = xy + self.cam_err
        est["others"] = np.zeros((0, 2))
        if c.see != "truth" and c.clutter:
            pts = [self.to_table(m, 0.015) for m in rest]
            est["others"] = np.vstack([*pts, np.zeros((0, 2))]) + self.cam_err
            est["each"] = [p + self.cam_err for p in pts if len(p) >= 20]
        est["height"] = height
        return est

    def estimate(self, pts):
        """What the script needs to know to grip the thing with this outline."""
        (x, y), (w, h), ang = cv2.minAreaRect((1000 * pts).astype(np.float32))
        return dict(
            xy=np.array([x, y]) / 1000, long=max(w, h) / 1000, short=min(w, h) / 1000,
            angle=np.radians(ang + (90 if w < h else 0)), pts=pts, height=0.024,
        )  # fmt: skip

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
        if self.cfg.limit and self.guard:
            self.press = [*self.press[-1:], self.push_force()]
            self.hardest = max(self.hardest, min(self.press))
            if len(self.press) == 2 and min(self.press) > self.cfg.limit:  # 40 ms, not a tap
                self.press = []
                raise Abort("pressed")

    def push_force(self):
        """Largest force (N) of the gripper on any one neighbour, from the simulator."""
        by, f = {}, np.zeros(6)
        for i in range(self.d.ncon):
            k = self.d.contact[i]
            for g, h in ((k.geom1, k.geom2), (k.geom2, k.geom1)):
                n = self.owner.get(g)
                if n is not None and n != self.target and h in self.fgeoms:
                    mujoco.mj_contactForce(self.m, self.d, i, f)
                    sign = 1 if g == k.geom2 else -1
                    by[n] = by.get(n, 0) + sign * (k.frame.reshape(3, 3).T @ f[:3])
        return max((float(np.linalg.norm(v)) for v in by.values()), default=0.0)

    def back_off(self):
        """After a stop: straight up as far as it goes, without the guard."""
        self.guard = False
        try:
            self.line(self.fk.tip(self.cmd) + [0, 0, 0.05], *self.att)
        except Abort as e:
            if str(e) == "unstable":
                raise
        finally:
            self.guard = True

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
        a, (ph, ro) = self.fk.tip(self.cmd), self.att
        for s in np.linspace(0, 1, max(2, int(np.linalg.norm(p - a) / 0.004)))[1:]:
            tool = ph + s * (pitch - ph), ro + s * (roll - ro)
            self.joints(self.solve(a + s * (p - a), *tool))
        self.att = pitch, roll

    def go(self, p, pitch, roll):
        """Joint-space move to a hover point, then hold still."""
        self.joints(self.solve(p, pitch, roll))
        self.att = pitch, roll
        self.settle(p, pitch, roll)

    def settle(self, goal, pitch, roll):
        """Hold until still; with `trim`, integrate the encoder tip error into the command."""
        p = np.array(goal, float)
        for _ in range(10):
            q = self.cmd.copy()
            meas = []
            for _ in range(5):
                self.tick(q)
                now = self.be.read()["q"]  # each read draws noise: do not read again for the jaw
                self.felt = float(now[5])
                meas.append(self.fk.tip(now))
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
        """(pitch, roll, tip point, finger height difference, hover tilt) for a grasp at xy.

        aim="pads": the fingertips swing up as they close, so the height comes from their lowest
        point over the whole closing motion, just above the table (higher only on tall objects)."""
        pads = self.cfg.aim == "pads"
        p = np.r_[xy, TABLE + 0.009]
        level = 0.0
        for _ in range(3 if pads else 1):
            up = np.r_[p[:2], TABLE + HOVER]
            also = () if self.cfg.level else (up,)
            pitch = best_pitch(self, p, also=also)
            if pitch is None:
                raise Abort("no_ik")
            roll = -np.pi / 2 if theta is None else roll_for(self, p, pitch, theta, also=also)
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
        hover = self.hover(p, theta, roll) if self.cfg.level else (pitch, roll)
        return pitch, roll, p, level, hover

    def hover(self, p, theta, roll):
        """Steepest (pitch, roll) above p with the same jaw direction, without a wrist flip."""
        up = np.r_[p[:2], TABLE + HOVER]
        for ph in PITCHES:
            if theta is None:
                ok = self.ik.solve(up, ph, roll, margin=0.05) is not None
                best = roll if ok else None
            else:
                best = roll_for(self, up, ph, theta)
            if best is not None and abs(best - roll) < 1.0:
                return ph, best
        raise Abort("no_ik")

    def grasp(self, e):
        """The script's plan, or with ``self.turn`` a grasp turned and raised by that much."""
        if self.turn is None:
            if self.cfg.pick == "flat":
                return self.flat_grasp(e, self.skip)
            return self.script_grasp(e)
        turn, up = self.turn
        t = e["angle"] + np.pi / 2 + turn
        width = abs(e["short"] * np.cos(turn)) + abs(e["long"] * np.sin(turn))
        plan = self.plan(e["xy"], e["height"], t, min(width, 0.06))
        plan[2][2] += up
        return (*plan, t)

    def flat_grips(self, e):
        """Grips ranked by how flat the outline is where the two pads touch it.

        A pad pair 24 mm wide (22 mm fingertips and some margin) slides over the outline: every
        10 deg, up to 25 mm off centre. The cost (mm) is the mean gap between each pad and the
        outline, plus a little for gripping off centre and for wide grips. Returns
        (cost, closing direction, grip centre, width, jaw angle to open to)."""
        rel, out = e["pts"] - e["xy"], []
        near = e["others"] - e["xy"] if self.cfg.room == "plan" else np.zeros((0, 2))
        for t in np.radians(np.arange(0, 180, 10)):
            a = rel @ [np.cos(t), np.sin(t)]  # along the closing direction
            b = rel @ [-np.sin(t), np.cos(t)]  # along the pads
            for off in np.arange(-0.025, 0.026, 0.005):
                cells = np.floor((b - off + 0.012) / 0.004).astype(int)
                edge = [(a[cells == i].max(), a[cells == i].min()) for i in range(6) if i in cells]
                if len(edge) < 3:
                    continue
                hi, lo = np.array(edge).T
                w = hi.max() - lo.min()
                if w > 0.056:
                    continue
                gap = (hi.max() - hi).mean() + (lo - lo.min()).mean() + 0.002 * (6 - len(edge))
                cost = 1000 * (gap + 0.15 * abs(off) + 0.1 * max(0, w - 0.04))
                mid = (hi.max() + lo.min()) / 2
                at = e["xy"] + mid * np.array([np.cos(t), np.sin(t)])
                extra, jaw = self.fit_between(near, t, off, mid, w) if len(near) else (0.0, -1.78)
                centre = at + off * np.array([-np.sin(t), np.cos(t)])
                out.append((cost + extra, t, centre, w, jaw))
        return sorted(out, key=lambda x: x[0])

    def fit_between(self, near, t, off, mid, w):
        """(cost, jaw angle): the widest opening whose fingers come down on free table.

        Fingers are 24 mm wide and 20 mm thick, plus 4 mm. A narrow opening costs up to 10 mm
        because a small aiming error then lands a finger on the object itself."""
        a = near @ [np.cos(t), np.sin(t)] - mid
        b = near @ [-np.sin(t), np.cos(t)] - off
        a = np.abs(a[np.abs(b) < 0.016])
        best = None
        for jaw in (-1.78, -1.6, -1.4, -1.2, -1.0, -0.8, -0.6):
            gap = np.interp(-jaw, GAP_RAD, GAP_M)
            side = (gap - w) / 2
            if side < 0.004:
                break
            hit = np.count_nonzero((a > gap / 2 - 0.004) & (a < gap / 2 + 0.024))
            cost = 10 * max(0.0, 1 - side / 0.02) + (30 + 0.05 * hit if hit else 0)
            if best is None or cost < best[0]:
                best = (cost, jaw)
        return best or (60.0, -1.78)

    def flat_grasp(self, e, skip=0):
        """Best reachable flat grip; ``skip`` leaves out that many clearly different better ones."""
        kept, plans = [], []
        for cost, t, at, w, jaw in self.flat_grips(e):
            if any(
                abs((t - u + np.pi / 2) % np.pi - np.pi / 2) < np.radians(25)
                and np.linalg.norm(at - v) < 0.012
                for u, v in kept
            ):
                continue
            try:
                plan = self.plan(at, e["height"], t, w)
            except Abort:
                continue
            kept.append((t, at))
            plans.append((cost + 500 * plan[3], (*plan, t, at, jaw)))  # level fingers count too
            if len(plans) == 4:
                break
        if not plans:
            return self.script_grasp(e)
        plans.sort(key=lambda x: x[0])
        return plans[min(skip, len(plans) - 1)][1]

    def jaw_yaw(self, a):
        f = self.fingers(self.solve(a[2], a[0], a[1]), -1.2)
        d = f[1].mean(0) - f[0].mean(0)
        return np.arctan2(d[1], d[0])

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
            self.turn, self.jitter, self.skip = None, np.zeros(3), 0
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
            if self.cfg.clear:
                err = clear.Clear(self, seed).work(e, row)
                p = self.points(self.target)
                there = np.linalg.norm(self.pos(self.target)[:2] - self.goal) < 0.02
                if err is not None and not (there and p[:, 2].min() < TABLE + 0.01):
                    raise err
            elif self.cfg.looks > 1:
                self.keep_trying(e, row)
            else:
                self.transfer(e)
            row["end"] = "placed"
        except Abort as err:
            row["end"] = str(err)
        row["iou"] = self.seen_iou
        row["near_seen"] = [int(sum(self.seen_near)), len(self.seen_near)]
        row["picks"], row["clicks"] = self.picks, self.clicks
        row["sim_s"] = round(self.d.time, 1)
        x = self.points(self.target)
        self.d.qvel[:] = 0
        row["place_mm"] = round(
            1000 * float(np.linalg.norm(self.pos(self.target)[:2] - self.goal)), 1
        )
        moved = [np.linalg.norm(self.pos(n)[:2] - p[:2]) for n, p in self.others0.items()]
        row["bumped"] = int(sum(x > 0.01 for x in moved))
        off = [self.pos(n)[2] < TABLE - 0.02 for n in self.others0]
        row["hardest_n"] = self.hardest
        row["off_table"] = int(sum(off)) if self.cfg.blocks != "none" else 0
        row["pen_mm"] = round(1000 * float(self.pen), 1)
        row["others_mm"] = round(1000 * float(max(moved, default=0)), 1)
        if row["end"] == "placed" and (row["place_mm"] > 20 or x[:, 2].min() > TABLE + 0.01):
            row["end"] = "misplaced"
        return row

    def keep_trying(self, e, row):
        """Up to ``looks`` transfers, using only what the robot can measure."""
        for k in range(self.cfg.looks):
            self.skip, row["used"] = k, k + 1
            try:
                self.transfer(e)
                err = None
            except Abort as x:
                err = x
                if str(x) == "unstable":
                    raise
            if k + 1 == self.cfg.looks or (err is None and self.cfg.again == "blind"):
                break
            self.joints(np.r_[self.cmd[:5], -1.2])  # let go, move out of the camera's view
            self.joints(np.r_[self.home[:5], -1.2])
            for _ in range(20):
                self.tick(self.cmd)
            if self.cfg.again == "photo":
                try:
                    e = self.perceive()
                except Abort:  # out of sight: stop and tell the person; where it lies decides
                    break
                if np.linalg.norm(e["xy"] - self.goal) < 0.02:
                    break
        p = self.points(self.target)
        there = np.linalg.norm(self.pos(self.target)[:2] - self.goal) < 0.02
        if err is not None and not (there and p[:, 2].min() < TABLE + 0.01):
            raise err

    def lifted(self, dz=0.03):
        if self.cfg.looks > 1 and self.cfg.again == "photo":
            return True  # the jaw reads the same empty or on a thin object: let the photo decide
        if self.cfg.looks > 1:  # no ground truth: jaws that closed on nothing read about -0.05
            return self.be.read()["q"][5] < -0.12
        return self.pos(self.target)[2] > self.z0 + dz

    def transfer(self, e):
        c = self.cfg
        wide = -1.78 if c.opening == "wide" else grip_opening(e["short"])[0]
        a = self.grasp(e)
        if len(a) > 7:
            wide = a[7]
        try:
            b = self.plan(self.goal, e["height"], a[5] if c.align else None, e["short"])
        except Abort:  # the object's final yaw is not part of the command: any reachable one
            b = self.plan(self.goal, e["height"], None, e["short"])
        if len(a) > 6:  # gripped off centre: bring the object's centre, not the grip, to the goal
            turn = self.jaw_yaw(b) - self.jaw_yaw(a)
            off = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
            goal = self.goal + off @ (a[6] - e["xy"])
            try:
                b = self.plan(goal, e["height"], a[5], e["short"])
            except Abort:
                b = self.plan(goal, e["height"], None, e["short"])
        b[2][2] += 0.003
        up, over = np.zeros(3), np.zeros(3)
        up[2], over[2] = TABLE + HOVER - a[2][2], TABLE + HOVER - b[2][2]
        self.grip(wide)
        self.go(a[2] + up, *a[4])
        self.line(a[2], a[0], a[1])
        shift = self.settle(a[2], a[0], a[1])
        self.close()
        self.line(a[2] + up + shift, *a[4])
        self.settle(a[2] + up, *a[4])
        self.jaw = [self.felt]  # after lifting, then before letting go
        self.held = [bool(self.pos(self.target)[2] > self.z0 + 0.03)]  # truth, only for the log
        if not self.lifted():
            raise Abort("not_grasped")
        self.go(b[2] + over, *b[4])
        if not self.lifted():
            raise Abort("dropped")
        self.line(b[2], b[0], b[1])
        self.settle(b[2], b[0], b[1])
        self.jaw.append(self.felt)
        self.held.append(bool(np.linalg.norm(self.pos(self.target)[:2] - self.goal) < 0.03))
        # open past the width we hold: a fixed opening kept wide objects in the jaws
        self.grip(max(-1.78, min(-1.2, self.be.read()["q"][5] - 0.5)))
        self.line(b[2] + over, *b[4])
        self.settle(b[2] + over, *b[4])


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
SMART = replace(EYES, objects="fresh2")
LEVEL = replace(SMART, level=True)
TWICE = {
    "script": SMART,
    "level": LEVEL,
    "level + flat grip": replace(LEVEL, pick="flat"),
    "level + second look": replace(LEVEL, looks=3),
    "level + blind retry": replace(LEVEL, looks=3, again="blind"),
    "level + flat + second look": replace(LEVEL, pick="flat", looks=3),
}
FULL = replace(LEVEL, objects="random:1", pick="flat", looks=3)
FOUR = replace(FULL, clutter=4)
CLUTTER = {
    "alone": replace(FOUR, blocks="none"),
    "4 near": FOUR,
    "4 near, true position": replace(FOUR, see="centre", noise=0.0),
    "plan around": replace(FOUR, room="plan"),
    "plan around, true position": replace(FOUR, room="plan", see="centre", noise=0.0),
}
AROUND = replace(CLUTTER["plan around"], park=1.7)
PIXELS = {
    "perfect outlines": AROUND,
    "empty-table difference": replace(AROUND, eyes="diff"),
    "SAM": replace(AROUND, eyes="sam"),
}
# squeezed clusters need stiffer objects and half the step: with the usual physics 5 of 24 runs
# blew up and in 6 of 24 one object sank > 5 mm into another; with this, none of 24 did either
FIRM = dict(timestep=0.0005, solref=0.004, obj_solref=0.004)
TOUCH = replace(AROUND, objects="simple:1", packed=True, clear="none", limit=15.0, **FIRM)
TOUCHING = {
    "neighbours removed": replace(TOUCH, blocks="none"),
    "grip only": TOUCH,
    "random push": replace(TOUCH, clear="random"),
    "scripted push": replace(TOUCH, clear="push"),
    "set aside": replace(TOUCH, clear="aside"),
    "grip only, 5 N": replace(TOUCH, limit=5.0),
    "set aside, 5 N": replace(TOUCH, clear="aside", limit=5.0),
}
BOTH = {
    "neighbours removed": TOUCHING["neighbours removed"],
    "set aside": TOUCHING["set aside"],
    "set aside, clear again": replace(TOUCH, clear="aside", persist=True),
    "coin flip, clear again": replace(TOUCH, clear="coin", persist=True),
    "switch, clear again": replace(TOUCH, clear="switch", persist=True),
}
ASK_RATE = 0.13  # of later photos, as "asks when unsure" did on practice scenes
FAR = replace(TOUCH, budget=12)
LIFT, SWITCH = replace(FAR, clear="aside"), replace(FAR, clear="switch", persist=True)
CAMERA = {
    "neighbours removed": replace(FAR, blocks="none"),
    "set aside, perfect outlines": LIFT,
    "switch, perfect outlines": SWITCH,
    "switch, camera, lumps": replace(SWITCH, eyes="sam, sane", split="lump"),
    "switch, camera, one by one": replace(SWITCH, eyes="sam, sane", split="sam"),
}
ALONE = CAMERA["switch, camera, one by one"]
ASK = {
    "perfect outlines": SWITCH,
    "never asks": ALONE,
    "asks at random": replace(ALONE, ask="random"),
    "asks when unsure": replace(ALONE, ask="unsure"),
    "asks every time": replace(ALONE, ask="always"),
}
# how large must the camera error get before location is the weak stage? (exploratory)
BLUR = {f"{1000 * e:g} mm per axis": replace(EYES, noise=e) for e in (0.008, 0.012, 0.016)}


def chunk(job):
    cfg, seeds = job
    if cfg.clutter:
        rows = []
        for s in seeds:
            b = Bench(cfg, s)
            try:
                rows.append(b.run(s))
            except RuntimeError as e:
                if "no layout" not in str(e):
                    raise
                rows.append(None)  # the scene cannot be laid out, whatever the arm: see study
            for r in (b.renderer, b.eyes):
                if r:
                    r.close()
            b.eyes = r = None  # bench and eyes hold each other: 400 MB per scene until collected
            del b
            gc.collect()
        return rows
    b = Bench(cfg)
    return [b.run(s) for s in seeds]


def study(arms, n, seed, workers, out):
    step = 10
    jobs = [
        (c, range(seed + i, seed + min(i + step, n)))
        for c in arms.values()
        for i in range(0, n, step)
    ]
    parts, failed = [None] * len(jobs), []
    if out and Path(f"{out}.partial").exists():  # go on after a crash
        for line in Path(f"{out}.partial").read_text().splitlines():
            i, job, part = json.loads(line)
            if job == str(jobs[i]):
                parts[i] = part
    with ProcessPoolExecutor(workers) as ex:
        todo = {ex.submit(chunk, j): i for i, j in enumerate(jobs) if parts[i] is None}
        for done in as_completed(todo):  # saved as they finish: a crash loses nothing else
            i = todo[done]
            if done.exception():  # keep saving the others, complain at the end
                failed.append(f"{jobs[i][1]}: {done.exception()!r}")
                continue
            parts[i] = done.result()
            if out:
                with open(f"{out}.partial", "a") as f:
                    f.write(json.dumps([i, str(jobs[i]), parts[i]]) + "\n")
    if failed:
        raise RuntimeError(f"{len(failed)} chunks crashed, the rest is saved: {failed}")
    k = len(parts) // len(arms)
    res = {a: sum(parts[i * k : (i + 1) * k], []) for i, a in enumerate(arms)}
    keep = [i for i in range(n) if all(v[i] for v in res.values())]
    if len(keep) < n:
        print("no layout, left out of every arm:", [seed + i for i in range(n) if i not in keep])
        res, n = {a: [v[i] for i in keep] for a, v in res.items()}, len(keep)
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
        bump = sum(r["bumped"] > 0 for r in rows)
        clean = sum(r["end"] == "placed" and not r["bumped"] for r in rows)
        print(f"{'':28s} placed and no neighbour moved: {clean}/{n}; moved one > 10 mm: {bump}/{n}")
        t = np.median([r["sim_s"] for r in rows if r["end"] == "placed"] or [0])
        print(f"{'':28s} median {t:.0f} s per success")
        if len({r["target"] for r in rows}) > 1:
            t = Counter(r["target"] for r in rows)
            w = Counter(r["target"] for r in rows if r["end"] == "placed")
            print(f"{'':28s} {dict((x, f'{w[x]}/{t[x]}') for x in sorted(t))}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "what",
        choices=(
            "why",
            "check",
            "contact",
            "step",
            "ladder",
            "blur",
            "twice",
            "clutter",
            "pixels",
            "touching",
            "both",
            "camera",
            "ask",
        ),
    )
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--objects", help="override the object set, e.g. seen for a dry run")
    a = ap.parse_args()
    arms = dict(
        why=WHY,
        check=CHECK,
        contact=CONTACT,
        step=STEP,
        ladder=LADDER,
        blur=BLUR,
        twice=TWICE,
        clutter=CLUTTER,
        pixels=PIXELS,
        touching=TOUCHING,
        both=BOTH,
        camera=CAMERA,
        ask=ASK,
    )[a.what]
    if a.objects:
        arms = {k: replace(c, objects=a.objects) for k, c in arms.items()}
    study(arms, a.n, a.seed, a.workers, a.out)
