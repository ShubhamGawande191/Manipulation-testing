"""Pick by feel when the camera is a little wrong: every try that fails says where the thing is not.

`Where` holds many guesses of how far the thing really is from where the camera put it. After a try
it asks of each guess: had the thing been there, would the hand have felt this? A finger that landed
on something, a free way down and jaws that closed on nothing rule out different guesses. The next
grip is the one that fits most of the guesses left. The error is mostly the camera's, so what was
learned while picking also holds for the place to put it down (`Where.middle`).

Needs no force sensor. "Landed" is the fingertip falling behind its command (`Session.move`), and
the joints say which finger it was (`Touch`): a push far out loads the shoulder more against the
wrist than a push close in, as on any lever.
"""

import numpy as np
from scipy.spatial import ConvexHull, Delaunay

from robot_manipulator.assistant.grips import different, grips, upright
from robot_manipulator.sim.envs.cube_place import TABLE_Z

SPREAD = 0.008  # m, 1 sigma of the camera error before anything was felt
NUDGE = 0.002  # m, 1 sigma a touched thing may have moved
PAD = 0.009  # m, half the width of a finger's gripping face
THICK = 0.014  # m, a finger along the closing direction
ROOM = 0.002  # m wanted beside each finger
SIDE = np.arange(-0.016, 0.017, 0.004)  # m, shifts tried in both directions


def filled(pts, gap=0.003):
    """The outline as a grid of points, inside included."""
    hull = pts[ConvexHull(pts).vertices]
    x, y = (np.arange(a, b + gap, gap) for a, b in zip(hull.min(0), hull.max(0)))
    grid = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    return np.vstack([hull, grid[Delaunay(hull).find_simplex(grid) >= 0]])


class Touch:
    """Which finger was pushed up, from how far each joint stands from its command."""

    def __init__(self, arm):
        self.fk, m = arm.fk, arm.fk.m
        self.ends = []
        for side in ("left", "right"):
            body = m.body(f"pinc_{side}_finger").id
            g = next(g for g in np.flatnonzero(m.geom_bodyid == body) if m.geom_contype[g])
            k = m.geom_dataid[g]
            self.ends.append((g, m.mesh_vert[m.mesh_vertadr[k] :][: m.mesh_vertnum[k]]))

    def _end(self, i, q):
        """The lowest part of finger ``i``."""
        self.fk.tip(q)  # puts the model in this pose
        g, v = self.ends[i]
        p = self.fk.d.geom_xpos[g] + v @ self.fk.d.geom_xmat[g].reshape(3, 3).T
        return p[p[:, 2] < p[:, 2].min() + 0.004].mean(0)

    def __call__(self, q, strain, turn):
        """+1 or -1: the finger on that side of the hand along ``turn``; 0: cannot tell."""
        at, off = [], []
        for i in range(2):
            p = self._end(i, q)
            lift = [(self._end(i, q + 1e-4 * np.eye(6)[k])[2] - p[2]) / 1e-4 for k in range(1, 4)]
            # joints like springs of one stiffness: a push F bends them by F x lift
            push = max(0.0, strain[1:4] @ lift / (np.dot(lift, lift) + 1e-12))
            off.append(np.linalg.norm(strain[1:4] - push * np.array(lift)))
            at.append(p[:2])
        if abs(np.linalg.norm(at[0]) - np.linalg.norm(at[1])) < 0.015:
            return 0  # both equally far from the arm: the same lever
        apart = (at[0] - at[1]) @ [np.cos(turn), np.sin(turn)]
        return int(np.sign(apart) * (1 if off[0] < off[1] else -1))


class Where:
    def __init__(self, pts, n=400, seed=0):
        self.body, self.rng = filled(np.asarray(pts, float)), np.random.default_rng(seed)
        self.off = self.rng.normal(0, SPREAD, (n, 2))
        self.weight = np.full(n, 1 / n)

    @property
    def middle(self):
        """Best guess of (real position - what the camera said), m."""
        return self.weight @ self.off

    def _seen(self, at, turn, gap, room=0.0):
        """For every guess: does the finger on the + side come down on the thing, does the one on
        the - side, and is the thing between the pads?"""
        c, s = np.cos(turn), np.sin(turn)
        p = self.body[None] + self.off[:, None] - at
        signed, across = p @ [c, s], p @ [-s, c]
        along = np.abs(signed)
        reach = np.abs(across) < PAD + room
        foot = (along > gap / 2 - room) & (along < gap / 2 + THICK + room)
        inside = np.where(reach & (along < gap / 2), across, np.nan)
        with np.errstate(all="ignore"):
            held = np.fmax.reduce(inside, 1) - np.fmin.reduce(inside, 1)
        foot &= reach
        plus, minus = (foot & (signed > 0)).any(1), (foot & (signed < 0)).any(1)
        return plus, minus, np.nan_to_num(held) > PAD

    def felt(self, at, turn, gap, what, side=0):
        """``what``: landed | empty (the way down was free, the jaws closed on nothing) | slipped
        (they closed on it and lost it, so it was there). ``side``:
        which finger landed (`Touch`), right in 32 of 37 cases in the twin."""
        plus, minus, between = self._seen(at, turn, gap)
        lands = plus | minus
        if what == "landed":
            this, other = (plus, minus) if side >= 0 else (minus, plus)
            fits = np.where(this & other, 0.5, np.where(this, 0.85, np.where(other, 0.15, 0.05)))
            if side == 0:
                fits = np.where(lands, 0.5, 0.05)
        else:
            there, gone = (0.9, 0.15) if what == "slipped" else (0.15, 0.9)
            fits = np.where(lands, 0.1, np.where(between, there, gone))
        w = self.weight * fits
        w /= w.sum()
        i = self.rng.choice(len(w), len(w), p=w)
        self.off = self.off[i] + self.rng.normal(0, NUDGE, self.off.shape)
        self.weight = np.full(len(w), 1 / len(w))

    def chance(self, at, turn, gap):
        plus, minus, between = self._seen(at, turn, gap, ROOM)
        return float(self.weight @ (~plus & ~minus & between))


def low(height):
    return float(np.clip(420 * height, 5, 14))


def rise(s, mm):
    """Up by ``mm``; how far it came. Slow motors trail a free lift by as much as a small push
    does, so one that was stopped goes on from there, twice at most and never pushing harder."""
    begin = s.arm.tip()[2]
    for _ in range(3):
        left = mm - 1e3 * (s.arm.tip()[2] - begin)
        if left < 5 or s.command({"do": "move", "by": [0, 0, left]})["result"] == "arrived":
            break
    return 1e3 * (s.arm.tip()[2] - begin)


def pick(s, pts, height, tries=4, how="belief"):
    """Pick with up to ``tries`` attempts. Returns (what happened, grip point, `Where`).

    ``how``, the other ways are there to compare: belief | blind (belief without knowing which
    finger landed) | same (same spot again) | wide (same spot, jaws as wide as they go) | sides
    (12 mm to one side of the jaws, then to the other, then across)."""
    middle = (pts.min(0) + pts.max(0)) / 2
    high, where = max(60.0, 1e3 * height + 25), Where(pts)
    found, bad, log = different(grips(pts, middle)), {}, []
    first, touch = None, Touch(s.arm)
    think = how in ("belief", "blind")
    for n in range(tries):
        options = []
        for k, (cost, turn, at, width) in enumerate(found):
            gap = 1e-3 * float(np.clip(1e3 * width + 26, 40, 70))
            if n and (think or how == "wide"):
                gap = 0.07
            axes = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
            if n == 0 or how in ("same", "wide"):
                shifts = [np.zeros(2)]
            elif how == "sides":
                shifts = [np.array([(0.012, 0), (-0.012, 0), (0, 0.012)][n - 1]) @ axes]
            else:
                shifts = [where.middle + np.array([a, b]) @ axes for a in SIDE for b in SIDE]
            for d in shifts:
                score = -k if n == 0 or not think else (
                    where.chance(at + d, turn, gap) * 0.7 ** bad.get(k, 0) - 0.01 * cost
                    - 3 * np.linalg.norm(d - where.middle))  # fmt: skip
                options.append((score, k, at + d, turn, gap))
        if n and not think:  # stay with the grip that was tried
            options = [o for o in options if o[1] == first]
        options.sort(key=lambda o: -o[0])
        for _, k, at, turn, gap in options[:40]:
            pitch = upright(s.arm, at, turn, high, low(height))
            if pitch is None:
                continue
            s.command({"do": "grip", "width": 1e3 * gap})
            above = {"do": "move", "x": 1e3 * at[0], "y": 1e3 * at[1], "pitch": pitch,
                     "turn": float(np.degrees(turn))}  # fmt: skip
            if s.command({**above, "z": high})["result"] == "arrived":
                break
        else:
            return ("no grip in reach" if not log else log[-1]), None, where
        first = k if first is None else first
        down = {"do": "move", "x": above["x"], "y": above["y"], "z": low(height), "speed": 40}
        r = s.command(down)["result"]
        if r == "arrived":
            shut = s.command({"do": "grip", "close": True})["jaw_gap_mm"]
            up = rise(s, 60)
            if s.state()["jaw_gap_mm"] > 3:
                return ("picked" if up > 40 else "held, but it does not come up"), at, where
            where.felt(at, turn, gap, "slipped" if shut > 3 else "empty")
            bad[k] = bad.get(k, 0) + 1
            log.append("slipped" if shut > 3 else "closed on nothing")
        else:
            log.append(f"down: {r}")
            if r != "resistance":
                bad[k] = bad.get(k, 0) + 3
            else:
                side = touch(*s.strain, turn) if how == "belief" else 0
                where.felt(at, turn, gap, "landed", side)
            rise(s, high - 1e3 * (s.arm.tip()[2] - TABLE_Z))
    return log[-1], at, where
