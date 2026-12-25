"""Touching neighbours: make room before gripping. Rules only, no learning.

`pack` lays neighbours flush against the target. `work` is the loop: photo, grip if the fingers
have free table beside the target, otherwise clear one neighbour: push it (scripted or at random)
or set it aside. The scripted choices use one crude model: the neighbour moves with the push and
nothing else does.
"""

import cv2
import numpy as np

FREE = 25.0  # flat_grips cost (mm) above which a finger would come down on something
# closed gripper: half size along and across the push. Only its flat face pushes: the narrow sides
# flare outward with height, press the object into the table and lock like a doorstop.
ALONG, ACROSS = 0.014, 0.026
CELL = 0.002


def apart(a, b):
    """Gap between two convex outlines along the best separating edge (negative: overlap)."""
    best = -1.0
    for p, q in ((a, b), (b, a)):
        e = np.roll(p, -1, 0) - p
        n = np.c_[e[:, 1], -e[:, 0]] / (np.linalg.norm(e, axis=1)[:, None] + 1e-12)
        n = np.where(((p - p.mean(0)) * n).sum(1, keepdims=True) < 0, -n, n)
        best = max(best, ((q @ n.T).min(0) - (p * n).sum(1)).max())
    return best


def hull(p):
    return cv2.convexHull((1000 * p).astype(np.float32))[:, 0].astype(float) / 1000


def turn(p, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return p @ np.array([[c, s], [-s, c]])


def pack(shapes, rng, reach):
    """[(xy, yaw)] for convex outlines (own frame): the first anywhere in reach, the others each
    against one of its four sides, about 1 mm away, turned like it give or take 5 degrees."""
    at, yaw = rng.uniform(*reach), rng.uniform(-np.pi, np.pi)
    out, placed = [(at, yaw)], [turn(shapes[0], yaw) + at]
    for k, s in zip(rng.permutation(4), shapes[1:]):
        for _ in range(30):
            y = yaw + rng.integers(4) * np.pi / 2 + rng.normal(0, np.radians(5))
            a = yaw + k * np.pi / 2 + rng.normal(0, np.radians(8))
            u, p, want = np.array([np.cos(a), np.sin(a)]), turn(s, y), rng.uniform(5e-4, 2e-3)
            lo, hi = 0.0, 0.12
            for _ in range(14):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if apart(placed[0], p + at + mid * u) > want else (mid, hi)
            q = p + at + hi * u
            on_table = q[:, 0].min() > 0.10 and q[:, 0].max() < 0.37 and abs(q[:, 1]).max() < 0.21
            if on_table and all(apart(o, q) > 5e-4 for o in placed[1:]):
                out.append((at + hi * u, y))
                placed.append(q)
                break
        else:
            return None
    return out


def cells(p, lo, shape=(160, 230)):
    g = np.zeros(shape, bool)
    i = np.floor((p - lo) / CELL).astype(int)
    i = i[((i >= 0) & (i < shape)).all(1)]
    g[i[:, 0], i[:, 1]] = True
    return cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0


class Clear:
    def __init__(self, bench, seed):
        self.b, self.rng = bench, np.random.default_rng([seed, 6])
        self.last, self.useless = None, set()  # what was just tried, what changed nothing
        self.stopped = None  # the kind of action that was just stopped: push | lift

    def grips(self, e):
        """Flat grips of the target as if alone: (cost, angle, offset, middle, width)."""
        out = []
        for cost, t, at, w, _ in self.b.flat_grips(dict(e, others=np.zeros((0, 2))))[:40]:
            d = at - e["xy"]
            out.append((cost, t, d @ [-np.sin(t), np.cos(t)], d @ [np.cos(t), np.sin(t)], w))
        return out

    def room(self, e, grips, others):
        """Lowest cost over the grips with these neighbours around; above FREE: none fits."""
        if not grips:  # the outline is too wide for the gripper even alone
            return 99.0
        near = np.vstack(others) - e["xy"] if others else np.zeros((0, 2))
        if not len(near):
            return grips[0][0]
        return min(c + self.b.fit_between(near, t, off, mid, w)[0] for c, t, off, mid, w in grips)

    def pushes(self, e):
        """Every push of one neighbour that starts on free table and stays clear of the target
        (it may run into other neighbours):
        (neighbour, direction, start, end, the outline where it should end up)."""
        each, out = e["each"], []
        lo = np.array([0.06, -0.23])
        solid = [cells(p, lo) for p in [e["pts"], *each]]
        all_pts = lo + (np.argwhere(np.any(solid, axis=0)) + 0.5) * CELL
        aim_pts = lo + (np.argwhere(solid[0]) + 0.5) * CELL
        for i, p in enumerate(each):
            c = (p.max(0) + p.min(0)) / 2
            for a in np.arange(16) * np.pi / 8:
                u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
                back, side = -((p - c) @ u).min(), abs((p - c) @ v).max()
                for d in (0.03, 0.05):
                    if ((cells(p + u * d / 2, lo) | cells(p + u * d, lo)) & solid[0]).sum() > 6:
                        continue
                    if np.linalg.norm(p + u * d - self.b.goal, axis=1).min() < 0.045:
                        continue
                    for off in (0.0, 0.01, -0.01, 0.02, -0.02, 0.03, -0.03):
                        if abs(off) > side + ACROSS - 0.01:  # at least 1 cm of contact
                            continue
                        start = c + v * off - u * (back + ALONG + 0.006)
                        end = start + u * (d + 0.006)
                        if not (0.10 < end[0] < 0.36 and abs(end[1]) < 0.2):
                            continue
                        x, y = (all_pts - start) @ u, (all_pts - start) @ v
                        if ((abs(x) < ALONG + 0.003) & (abs(y) < ACROSS + 0.005)).any():
                            continue  # wider higher up, so the way down needs more room
                        x, y = (aim_pts - start) @ u, (aim_pts - start) @ v
                        if ((x > 0) & (x < d + ALONG + 0.006) & (abs(y) < ACROSS + 0.001)).any():
                            continue
                        out.append((i, a, start, end, p + u * d))
        return out

    def push(self, a, start, end):
        b = self.b
        pl = b.plan(start, 0.024, a + np.pi / 2, 0.022)
        move = np.r_[end - start, 0]
        b.solve(pl[2] + move, pl[0], pl[1])  # reachable all the way, before anything moves
        up = np.r_[0, 0, 0.045 + 0.4 * 0.09]
        b.grip(-0.05)
        b.go(pl[2] + up, *pl[4])
        b.line(pl[2], pl[0], pl[1])
        b.line(pl[2] + move, pl[0], pl[1])
        b.line(pl[2] + move + up, *pl[4])

    def push_options(self, e):
        """[(predicted cost of the best grip afterwards, key, what to push)], best first."""
        grips, best = self.grips(e), []
        for i, a, start, end, moved in self.pushes(e):
            others = [moved if j == i else p for j, p in enumerate(e["each"])]
            if (i, a) not in self.useless:
                best.append((self.room(e, grips, others), (i, a), (a, start, end)))
        return sorted(best, key=lambda x: x[0])[:12]

    def scripted_push(self, e, now):
        """The push after which the target should be easiest to grip."""
        for _, key, what in self.push_options(e):
            self.last = key
            try:
                return self.push(*what) or "push"
            except self.b.Abort as err:
                if str(err) != "no_ik":
                    raise
        return None

    def random_push(self, e, now):
        all_ = self.pushes(e)
        for k in self.rng.permutation(len(all_))[:12]:
            try:
                return self.push(*all_[k][1:4]) or "push"
            except self.b.Abort as err:
                if str(err) != "no_ik":
                    raise
        return None

    def lift_options(self, e, now):
        """[(predicted cost of the best grip afterwards, neighbour, its outline facts)]."""
        each, grips, best = e["each"], self.grips(e), []
        for i, p in enumerate(each):
            rest = [q for j, q in enumerate(each) if j != i]
            n = dict(self.b.estimate(p), others=np.vstack([e["pts"], *rest]))
            own = self.b.flat_grips(n)
            if own and own[0][0] < FREE and i not in self.useless:
                best.append((self.room(e, grips, rest), i, n))
        return [x for x in sorted(best, key=lambda x: x[0]) if x[0] <= now - 0.5]

    def set_aside(self, e, now):
        """Pick up the neighbour whose absence helps most and put it on free table."""
        b, each = self.b, e["each"]
        for _, i, n in self.lift_options(e, now):
            taken = np.vstack([e["pts"], *[q for j, q in enumerate(each) if j != i]])
            r = np.linalg.norm(each[i] - n["xy"], axis=1).max()
            spot = self.free_spot(taken, n["xy"], r)
            if spot is None:
                continue
            goal, b.goal, b.skip = b.goal, spot, 0
            self.last = i
            try:
                return b.transfer(n) or "aside"
            except b.Abort as err:
                if str(err) != "no_ik":
                    raise
            finally:
                b.goal = goal
        return None

    def in_turn(self, first, second, e, now):
        return first(e, now) or second(e, now)

    def switch(self, e, now):
        """Lift if one lift should free the target or helps at least as much as the best push,
        else push. After an action that was stopped, the other kind goes first."""
        lift, push = self.lift_options(e, now), self.push_options(e)
        lift_first = bool(lift) and (lift[0][0] < FREE or not push or lift[0][0] <= push[0][0])
        if self.stopped:
            lift_first = self.stopped == "push"
        order = (self.set_aside, self.scripted_push)
        return self.in_turn(*(order if lift_first else order[::-1]), e, now)

    def coin(self, e, now):
        """The same two actions, picked by a coin flip."""
        order = (self.set_aside, self.scripted_push)
        return self.in_turn(*(order if self.rng.random() < 0.5 else order[::-1]), e, now)

    def free_spot(self, taken, near, r):
        x, y = np.meshgrid(np.arange(0.15, 0.31, 0.01), np.arange(-0.15, 0.151, 0.01))
        at = np.c_[x.ravel(), y.ravel()]
        gap = np.linalg.norm(at[:, None] - taken[None, ::5], axis=2).min(1) - r
        ok = (gap > 0.035) & (np.linalg.norm(at - self.b.goal, axis=1) > r + 0.05)
        return at[ok][np.linalg.norm(at[ok] - near, axis=1).argmin()] if ok.any() else None

    def close_by(self, e):
        """Is any neighbour still within a finger's width (3 cm) of the target?"""
        return any(np.linalg.norm(e["pts"][:, None, :] - q[None, ::3], axis=2).min() < 0.03
                   for q in (p[:, :2] for p in e["each"]))  # fmt: skip

    def work(self, e, row):
        """Up to `budget` actions, a new photo after each."""
        b, err, grips_tried = self.b, None, 0
        how = dict(
            push=self.scripted_push,
            random=self.random_push,
            aside=self.set_aside,
            coin=self.coin,
            switch=self.switch,
        )
        row["did"] = []
        for step in range(b.cfg.budget):
            row["used"], done, err, self.last, before = step + 1, None, None, None, e
            b.jaw, b.held = [], []
            try:
                own = self.grips(e)
                now = self.room(e, own, e["each"]) if own else 99.0
                if step == 0:
                    row["blocked"] = bool(now > FREE)
                missed = b.cfg.persist and grips_tried > 0 and self.close_by(e)
                if (now > FREE or missed) and b.cfg.clear in how:
                    done = how[b.cfg.clear](e, 99.0 if missed else now)
                self.stopped = None
                if done:
                    grips_tried = 0
                else:
                    done, b.skip, grips_tried = "grip", grips_tried, grips_tried + 1
                    b.transfer(e)
            except b.Abort as x:
                err = x
                if str(x) == "unstable":
                    raise
                if str(x) == "pressed":
                    row["stops"] = row.get("stops", 0) + 1
                    b.back_off()
                if done is None:
                    self.stopped = "push" if isinstance(self.last, tuple) else "lift"
            row["did"].append(done or "failed")
            b.gripped = done == "grip"
            if step + 1 == b.cfg.budget:
                break
            b.guard = False  # already above everything
            b.joints(np.r_[b.cmd[:5], -1.2])
            b.joints(np.r_[b.home[:5], -1.2])
            b.guard = True
            for _ in range(20):
                b.tick(b.cmd)
            try:
                e = b.perceive()
            except b.Abort:
                break
            if np.linalg.norm(e["xy"] - b.goal) < 0.02:
                break
            pairs = zip([before["pts"], *before["each"]], [e["pts"], *e["each"]])
            if max(np.linalg.norm(p.mean(0) - q.mean(0)) for p, q in pairs) > 0.005:
                self.useless.clear()  # a new situation
            elif self.last is not None:
                self.useless.add(self.last)
        return err
