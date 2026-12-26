"""Random things to pick up: an endless supply of small objects in named families.

`TRAIN` families are for collecting data, `HELD_OUT` families only for testing, so "works on new
objects" can mean a new kind of thing and not only a new size. Every object can stand on the table,
has somewhere a grip narrower than 44 mm and is made of plain MuJoCo geoms (or one convex mesh).

`WIDER` families go up to what the gripper can do at all (54 mm wide, 13 cm tall, 5 mm flat). One of
them, "scan", is real household things: Google Scanned Objects (CC-BY 4.0, Downs et al. 2022).

    cd third_party && git clone --depth 1 https://github.com/kevinzakka/mujoco_scanned_objects

`config/scans.txt` names those that fit, one of each kind (many are the same box in other colours).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from robot_manipulator.profile import REPO

G = mujoco.mjtGeom
TRAIN = ("block", "can", "pebble", "stick", "pile")
HELD_OUT = ("gem", "hammer", "mug", "bottle", "letter")
WIDER = ("tall", "flat", "ring", "scan")
WIDEST = 0.044  # m, narrowest side at most this
SCANS, SCAN_LIST = REPO / "third_party" / "mujoco_scanned_objects", REPO / "config" / "scans.txt"


@dataclass(frozen=True)
class Thing:
    name: str
    parts: tuple  # (geom type, size, position, quaternion) in the object frame
    mass: float
    rgba: tuple
    verts: tuple = ()  # corners of a convex mesh, instead of parts
    scan: str = ""  # name of a scanned thing, instead of parts
    rest: float = 0.0  # height of its origin when it stands on the table (m)

    def add_to(self, spec, body, **contact):
        """Put its geoms on ``body``. The first one is called "cube", as in the cube twin."""
        if self.scan:
            pieces = scan(self.scan)
            share = np.array([v for _, v in pieces]) / sum(v for _, v in pieces)
            for i, ((p, _), w) in enumerate(zip(pieces, share)):
                spec.add_mesh(name=f"thing{i}", uservert=p.ravel())
                body.add_geom(name=f"cube{i}" if i else "cube", type=G.mjGEOM_MESH, rgba=self.rgba,
                              meshname=f"thing{i}", mass=self.mass * w, **contact)  # fmt: skip
            return
        if self.verts:
            spec.add_mesh(name="thing", uservert=np.ravel(self.verts))
            body.add_geom(name="cube", type=G.mjGEOM_MESH, meshname="thing", mass=self.mass,
                          rgba=self.rgba, **contact)  # fmt: skip
            return
        share = np.array([_volume(k, s) for k, s, _, _ in self.parts])
        for i, (kind, size, at, quat) in enumerate(self.parts):
            body.add_geom(
                name=f"cube{i}" if i else "cube", type=kind, pos=at, quat=quat, rgba=self.rgba,
                size=[*size, 0, 0][:3], mass=self.mass * share[i] / share.sum(), **contact,
            )  # fmt: skip


@lru_cache(maxsize=16)
def scan(name: str) -> list[tuple]:
    """Convex pieces of a scanned thing, middle at the origin: (corners in m, volume)."""
    files = sorted((SCANS / "models" / name).glob("model_collision_*.obj"))
    if not files:
        raise FileNotFoundError(f"No scan {name} in {SCANS}: see the top of {__name__}.")
    raw = [
        np.array([w.split()[1:4] for w in f.read_text().splitlines() if w[:2] == "v "], float)
        for f in files
    ]
    every = np.vstack(raw)
    middle, out = (every.min(0) + every.max(0)) / 2, []
    for p in raw:
        try:
            hull = ConvexHull(p)
        except QhullError:  # a sliver without volume
            continue
        if hull.volume > 1e-9:
            out.append((p[hull.vertices] - middle, hull.volume))
    return out


def _volume(kind, s):
    if kind == G.mjGEOM_BOX:
        return 8 * s[0] * s[1] * s[2]
    if kind == G.mjGEOM_ELLIPSOID:
        return 4.19 * s[0] * s[1] * s[2]
    return 2 * np.pi * s[0] ** 2 * s[1] + (4.19 * s[0] ** 3 if kind == G.mjGEOM_CAPSULE else 0)


def _part(kind, *size, at=(0, 0, 0), quat=(1, 0, 0, 0)):
    return (kind, tuple(map(float, size)), tuple(map(float, at)), tuple(map(float, quat)))


def _turned(a):
    return (np.cos(a / 2), 0, 0, np.sin(a / 2))


def _draw(family: str, r):
    """Parts, or the corners of a mesh, in metres."""
    u = r.uniform
    box, can, egg = G.mjGEOM_BOX, G.mjGEOM_CYLINDER, G.mjGEOM_ELLIPSOID
    if family == "block":
        half = u(0.006, 0.021)
        return [_part(box, u(half, 0.036), half, u(0.006, 0.026))]
    if family == "can":
        return [_part(can, u(0.008, 0.021), u(0.006, 0.028))]
    if family == "pebble":
        return [_part(egg, u(0.014, 0.034), u(0.010, 0.021), u(0.008, 0.018))]
    if family == "stick":  # eight-sided, like a pencil: a round one rolls away
        s, long = u(0.007, 0.012), u(0.02, 0.043)
        half = s * np.tan(np.pi / 8)
        tilt = (np.cos(np.pi / 8), np.sin(np.pi / 8), 0, 0)  # 45 deg about its length
        flat = [(s, half, (1, 0, 0, 0)), (half, s, (1, 0, 0, 0)), (s, half, None), (half, s, None)]
        return [_part(box, long, a, b, quat=q or tilt) for a, b, q in flat]
    if family == "pile":  # two or three parts grown together
        h, out = u(0.006, 0.02), []
        for k in range(r.integers(2, 4)):
            at = (*u(-0.018, 0.018, 2), 0) if k else (0, 0, 0)
            if r.random() < 0.6:
                size = (u(0.01, 0.03), u(0.006, 0.018), h)
                out.append(_part(box, *size, at=at, quat=_turned(u(0, np.pi))))
            else:
                out.append(_part(can, u(0.007, 0.018), h, at=at))
        return out
    if family == "gem":  # a random stone with flat faces
        n, scale = r.integers(8, 15), np.array([u(0.014, 0.032), u(0.011, 0.021), u(0.008, 0.02)])
        v = r.normal(size=(n, 3))
        v = v / np.linalg.norm(v, axis=1)[:, None] * scale
        v[:, 2] = np.maximum(v[:, 2], np.sort(v[:, 2])[3])  # cut flat, so that it stands
        v[:, 2] -= (v[:, 2].min() + v[:, 2].max()) / 2
        return v
    if family == "hammer":
        s, long, head = u(0.006, 0.009), u(0.025, 0.04), u(0.012, 0.022)
        k = u(0.008, 0.013)
        return [_part(box, long, s, s), _part(box, k, head, s, at=(long + k, 0, 0))]
    if family == "mug":
        s, h, w = u(0.014, 0.02), u(0.014, 0.026), u(0.008, 0.014)
        at = (s + w / 2, 0, 0)
        return [_part(can, s, h), _part(box, w / 2 + 0.002, 0.003, 0.7 * h, at=at)]
    if family == "bottle":
        s, h, neck = u(0.012, 0.02), u(0.014, 0.022), u(0.006, 0.01)
        return [_part(can, s, h), _part(can, neck, 0.008, at=(0, 0, h + 0.007))]
    if family == "letter":  # L, T, U or plus
        a, s, h = u(0.018, 0.028), u(0.005, 0.008), u(0.007, 0.014)
        bar = _part(box, a, s, h)
        up = [
            [(-a + s, a)], [(0, a)], [(-a + s, a / 1.5), (a - s, a / 1.5)], [(0, 0)],
        ][r.integers(4)]  # fmt: skip
        return [
            bar,
            *(_part(box, s, a if y == 0 else y / 1.5, h, at=(x, y / 1.5, 0)) for x, y in up),
        ]
    if family == "tall":  # bottles, boxes and tins that reach up to the palm
        h = u(0.03, 0.055)
        if r.random() < 0.5:
            s, neck = u(0.012, 0.026), u(0.006, 0.012)
            top = _part(can, neck, 0.01, at=(0, 0, h + 0.009))
            return [_part(can, s, h), *([top] if r.random() < 0.5 else [])]
        half = u(0.009, 0.026)
        return [_part(box, u(half, 0.05), half, h)]
    if family == "flat":  # cards, erasers, coins
        h = u(0.0025, 0.0055)
        if r.random() < 0.3:
            return [_part(can, u(0.011, 0.025), h)]
        half = u(0.007, 0.026)
        return [_part(box, u(half, 0.045), half, h)]
    if family == "ring":  # a roll of tape: twelve blocks around a hole
        s, thick, h = u(0.016, 0.026), u(0.003, 0.007), u(0.006, 0.015)
        mid, out = s - thick / 2, []
        for a in np.arange(12) * np.pi / 6:
            at = (mid * np.cos(a), mid * np.sin(a), 0)
            out.append(_part(box, thick / 2, mid * 0.268 + 0.001, h, at=at, quat=_turned(a)))
        return out
    raise ValueError(f"Unknown family {family}.")


def corners(m, d, body) -> np.ndarray:
    """Points on the surface of everything on ``body``, base frame."""
    out, a = [], np.linspace(0, 2 * np.pi, 48, endpoint=False)
    b = np.linspace(-np.pi / 2, np.pi / 2, 9)
    ring = np.c_[np.cos(a), np.sin(a)]
    ball = np.vstack([np.c_[np.cos(v) * ring, np.full(48, np.sin(v))] for v in b])
    for g in np.flatnonzero(m.geom_bodyid == body):
        s, t = m.geom_size[g], m.geom_type[g]
        if t == G.mjGEOM_BOX:  # close together: `assistant.grips` looks at 4 mm strips
            k = np.linspace(-1, 1, 25)
            edge = [(x, y) for x in k for y in k if max(abs(x), abs(y)) == 1]
            p = np.array([(x, y, z) for x, y in edge for z in (-1, 0, 1)]) * s
        elif t == G.mjGEOM_CYLINDER:
            k = np.linspace(-1, 1, 7)
            p = np.vstack([np.c_[ring * s[0], np.full(48, z * s[1])] for z in k])
        elif t == G.mjGEOM_CAPSULE:
            k = np.linspace(-1, 1, 7)
            p = np.vstack([ball * s[0] + [0, 0, z * s[1]] for z in k])
        elif t == G.mjGEOM_ELLIPSOID:
            p = ball * s
        else:  # mesh: corners and points between them
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i] : m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            f = m.mesh_face[m.mesh_faceadr[i] : m.mesh_faceadr[i] + m.mesh_facenum[i]]
            k = np.linspace(0, 1, 16)[:, None]
            p = np.vstack(
                [v[e[i]] * (1 - k) + v[e[j]] * k for e in f for i, j in ((0, 1), (1, 2), (2, 0))]
            )
        out.append(d.geom_xpos[g] + p @ d.geom_xmat[g].reshape(3, 3).T)
    return np.vstack(out)


def _stands(thing: Thing, wider=False):
    """Height of its origin when it stands, or None: it tips over when nudged by 3 degrees, or is
    too large or too small for this gripper."""
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=G.mjGEOM_PLANE, size=[1, 1, 0.1])
    b = spec.worldbody.add_body(name="x", pos=[0, 0, 0.1])
    b.add_freejoint()
    thing.add_to(spec, b, friction=[0.6, 0.005, 0.002], condim=6)
    m = spec.compile()
    m.opt.timestep = 0.002
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    p = corners(m, d, 1) - d.qpos[:3]
    t = np.radians(np.arange(0, 180, 5))
    wide = np.ptp(p[:, :2] @ np.array([np.cos(t), np.sin(t)]), axis=0)
    high = np.ptp(p[:, 2])
    if wider:
        fits = wide.min() < 0.054 and 0.02 < wide.max() < 0.16 and 0.005 <= high < 0.13
    else:
        fits = wide.min() < WIDEST and 0.02 < wide.max() < 0.09 and 0.011 < high < 0.06
    if not fits:
        return None
    rest = -p[:, 2].min()
    for a in np.radians([37, 127, 217, 307]):
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = 0, 0, rest + 0.003
        d.qpos[3:] = np.cos(0.026), np.sin(0.026) * np.cos(a), np.sin(0.026) * np.sin(a), 0
        mujoco.mj_step(m, d, 2000)
        up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
        if np.linalg.norm(d.qpos[:2]) > 0.006 or up < np.cos(np.radians(2)):
            return None
    return float(d.qpos[2])


@lru_cache(maxsize=64)
def thing(family: str, seed: int) -> Thing:
    """Object number ``seed`` of a family, always the same one."""
    r = np.random.default_rng([seed, (TRAIN + HELD_OUT + WIDER).index(family)])
    if family == "scan":
        names = SCAN_LIST.read_text().split()
        name = names[seed % len(names)]
        look = dict(mass=r.uniform(0.02, 0.12), rgba=(*r.uniform(0.03, 0.95, 3), 1.0))
        made = Thing(name=f"scan-{name}", parts=(), scan=name, **look)
        rest = _stands(made, wider=True)
        if rest is None:
            raise RuntimeError(f"{name} does not stand or fit: not for {SCAN_LIST.name}.")
        return replace(made, rest=rest)
    for _ in range(400):
        shape = _draw(family, r)
        mesh = isinstance(shape, np.ndarray)
        rgba = (*r.uniform(0.03, 0.95, 3), 1.0)
        made = dict(name=f"{family}-{seed}", mass=r.uniform(0.01, 0.06), rgba=rgba)
        parts, verts = ((), tuple(map(tuple, shape))) if mesh else (tuple(shape), ())
        rest = _stands(Thing(parts=parts, verts=verts, **made), wider=family in WIDER)
        if rest is not None:
            return Thing(parts=parts, verts=verts, rest=rest, **made)
    raise RuntimeError(f"No {family} stands and fits the gripper, seed {seed}.")
