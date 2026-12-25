"""Model predictive control as the mover for "pick this, place it here".

Same commands as `Session`, another way of getting there. Every 80 ms it plans the next second of
joint motion, sends only the first 80 ms, then plans again from where things are now:

    minimise    fingertip error to a point that walks along the route + tool angle error + jerkiness
    subject to  joint limits, joint speed, joint acceleration          (hard)
                fingertip above the table, hand clear of known posts   (soft, very expensive)

The model is the arm's geometry, linearised around the last plan. Pitch (lift + elbow + wrist) and
roll are exactly linear in the joints, so only the fingertip position is approximated and each plan
is one small convex problem (OSQP). Not in the model: contact, the cube, motor lag. What the model
misses (sag, encoder play) comes back as a measured offset that is subtracted from the next goal.
A plan is local, so `route` first picks a side, or over the top, when a post stands in the way.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np
import osqp
import scipy.sparse as sp
from scipy.spatial import ConvexHull

from robot_manipulator.assistant.teleop import DELAY, GAP, HZ, LAG_STOP, SWING_Z, Session
from robot_manipulator.rig.arm import GRIP_CLOSED, GRIP_OPEN
from robot_manipulator.rig.scripted import PITCHES, roll_for
from robot_manipulator.sim.envs.cube_place import TABLE_Z
from robot_manipulator.sim.model import JOINTS

N, TICKS = 12, 4  # steps ahead, control ticks per step
DT = TICKS / HZ  # s
ACC = 6.0  # rad/s^2, every arm joint
HAND = 0.060  # m, half the width of the hand around the fingertip
OVER = 0.030  # m the fingertip goes over a post: the held cube hangs 12 mm lower
FAST = 200.0  # mm/s, empty hand, both ends high (the rule swings joints about as fast)
SHORT = 0.02  # m, below this a move that also turns is timed by the turn
FLOOR = 0.003  # m kept under the fingers: the arm may stand 3 mm lower than its encoders say
OFFSET_MAX = 0.008  # m of sag the feedback may take out: more means something is in the way
LOW = 0.03  # m above the table: below this the hand or what it holds may be touching it
W_POS, W_PITCH, W_PITCH_END, W_ROLL, W_JERK = 1.0, 0.02, 1.0, 0.3, 0.5  # per mm^2 or deg^2
RISE = 0.04  # m/s the hand may rise or sink while the jaws move
LEAD = 0.10  # s the motors trail the command: a moving target is aimed at this much ahead
DEG2 = np.degrees(1.0) ** 2
W_SLACK = 2000.0  # per mm of table or post


class Fingers:
    """How far the lowest point of the fingers hangs below the fingertip point (m). The jaws swing
    on an arc, so half open they reach lower than closed, and a tilted hand lowers one of them."""

    def __init__(self, fk):
        self.fk, self.ends = fk, []
        for side in ("left", "right"):
            body = fk.m.body(f"pinc_{side}_finger").id
            for g in np.flatnonzero((fk.m.geom_bodyid == body) & (fk.m.geom_contype > 0)):
                k = fk.m.geom_dataid[g]
                at = fk.m.mesh_vertadr[k]
                points = fk.m.mesh_vert[at : at + fk.m.mesh_vertnum[k]]
                self.ends.append((g, points[ConvexHull(points).vertices]))
        assert self.ends, "no finger shapes in the model"

    def drop(self, q):
        tip = self.fk.tip(q)[2]  # also puts the model in this pose
        d = self.fk.d
        low = min((d.geom_xpos[g][2] + v @ d.geom_xmat[g][6:9]).min() for g, v in self.ends)
        return max(0.0, tip - low)


class Planner:
    """One quadratic programme over the joint angles of the next N steps."""

    def __init__(self, fk, lo, hi, max_vel):
        self.fk, self.lo, self.hi, self.step = fk, lo[:5], hi[:5], max_vel * DT
        self.ms = []
        self.joints = [fk.m.joint(name).id for name in JOINTS[:4]]
        self.D = np.eye(5 * N) - np.eye(5 * N, k=-5)  # joint steps
        self.DD = self.D @ self.D  # change of joint steps
        self.w_roll, self.w_jerk = DEG2 * W_ROLL, DEG2 * W_JERK
        self.steady = self.w_jerk * self.DD.T @ self.DD  # what never changes in the cost
        self.steady[range(4, 5 * N, 5), range(4, 5 * N, 5)] += self.w_roll
        self.shapes = {}

    def _shape(self, m):
        """The two sparse matrices with ``m`` soft rows per step, and where their numbers go.
        Only the numbers change from plan to plan; building the matrices anew took most of the
        time."""
        if m not in self.shapes:
            n, ns, blocks = 5 * N, m * N, np.kron(np.eye(N), np.ones((5, 5)))
            some = np.triu((self.steady != 0) | (blocks != 0))
            P = sp.block_diag([sp.csc_matrix(some.astype(float)), 1e-3 * sp.eye(ns)], format="csc")
            soft = np.kron(np.ones((m, 1)), np.kron(np.eye(N), np.ones((1, 5))))
            fixed = np.vstack([np.eye(n), self.D, self.DD])
            left = np.vstack([fixed, 2.0 * soft, np.zeros((ns, n))])
            right = np.vstack([np.zeros((3 * n, ns)), np.eye(ns), np.eye(ns)])
            A = sp.csc_matrix(np.hstack([left, right]))
            col = np.repeat(np.arange(n + ns), np.diff(A.indptr))
            at = (A.indices >= 3 * n) & (A.indices < 3 * n + ns) & (col < n)
            row, col = A.indices[at] - 3 * n, col[at]
            j, i = np.nonzero(some.T)  # upper triangle, column by column, as in P
            self.shapes[m] = P, (i, j), A, at, (row // N, row % N, col % 5)
        return self.shapes[m]

    def points(self, qs):
        """Fingertip and its 3x5 slope at each joint vector: a turning joint moves the fingertip
        at right angles to its axis and to the lever between them."""
        p, jac = np.empty((N, 3)), np.zeros((N, 3, 5))  # roll turns about the fingertip
        for k, q in enumerate(qs):
            p[k] = self.fk.tip(np.r_[q, 0.0])  # also puts the model in this pose
            axis, anchor = self.fk.d.xaxis[self.joints], self.fk.d.xanchor[self.joints]
            jac[k, :, :4] = np.cross(axis, p[k] - anchor).T
        return p, jac

    def plan(self, q, last, guess, target, pitch, roll, w_pitch, floor, posts):
        """``q``: joints now, ``last``: previous joint step, ``guess``: previous plan. ``target``
        N x 3, ``pitch``, ``roll``, ``w_pitch`` N, ``floor``: one lowest height or N. ``posts``:
        (xy, distance to keep, top height)."""
        t0 = time.perf_counter()
        p, jac = self.points(guess)
        free = p - np.einsum("kij,kj->ki", jac, guess)  # fingertip = free + J q
        q0, step0 = np.r_[q[:5], np.zeros(5 * (N - 1))], np.r_[last, np.zeros(5 * (N - 1))]
        # DD q = joint step changes, with the known q and last step moved to the right side
        known = self.D @ q0 + step0
        lean = np.array([0.0, 1, 1, 1, 0])
        pull = 1e6 * W_POS * np.einsum("kji,kj->ki", jac, target - free)
        pull += DEG2 * (w_pitch * pitch)[:, None] * lean
        pull[:, 4] += self.w_roll * roll
        c = -(pull.ravel() + self.w_jerk * self.DD.T @ known)
        cost = self.steady.reshape(N, 5, N, 5).copy()
        k = np.arange(N)
        cost[k, :, k, :] += 1e6 * W_POS * np.einsum("kli,klj->kij", jac, jac)
        cost[k, :, k, :] += DEG2 * w_pitch[:, None, None] * np.outer(lean, lean)
        cost = cost.reshape(5 * N, 5 * N)
        # soft rows: normal . fingertip >= limit - slack
        normals, limits = [np.tile([0.0, 0.0, 1.0], (N, 1))], [np.broadcast_to(floor, N)]
        for xy, keep, top in posts:
            away = p[:, :2] - xy
            dist = np.linalg.norm(away, axis=1)
            away = away / np.maximum(dist, 1e-6)[:, None]
            normals.append(np.c_[away, np.zeros(N)])
            limits.append(np.where(p[:, 2] > top, -1.0, away @ xy + keep))
        m = len(normals)
        normals = np.array(normals)
        soft = np.einsum("mki,kij->mkj", normals, jac)
        limit = np.concatenate(limits) - np.einsum("mki,ki->mk", normals, free).ravel()
        ns = m * N
        step, acc = self.step * np.ones(5 * N), ACC * DT**2 * np.ones(5 * N)
        P, upper, A, at, where = self._shape(m)
        P.data[: len(upper[0])] = cost[upper]
        A.data[at] = 1e3 * soft[where]  # slack in mm
        low = np.r_[np.tile(self.lo, N), q0 - step, known - acc, 1e3 * limit, np.zeros(ns)]
        high = np.r_[np.tile(self.hi, N), q0 + step, known + acc, np.full(2 * ns, np.inf)]
        solver = osqp.OSQP()
        solver.setup(
            P,
            np.r_[c, np.full(ns, W_SLACK)],
            A,
            low,
            high,
            verbose=False,
            eps_abs=1e-5,
            eps_rel=1e-5,
            max_iter=4000,
        )
        solver.warm_start(x=np.r_[guess.ravel(), np.zeros(ns)])
        out = solver.solve()
        self.ms.append(1e3 * (time.perf_counter() - t0))
        if out.info.status not in ("solved", "solved inaccurate"):
            return None
        return out.x[: 5 * N].reshape(N, 5)


def polar(p):
    return np.array([np.hypot(p[0], p[1]), np.arctan2(p[1], p[0]), p[2]])


def bend(points, gap=0.002):
    """Dense route through ``points``: radius, direction and height change evenly between them, so
    the arm never has to pass over its own base."""
    out = [np.asarray(points[0], float)[None]]
    for a, b in zip(points, points[1:]):
        a, b = polar(a), polar(b)
        long = np.linalg.norm([b[0] - a[0], max(a[0], b[0]) * (b[1] - a[1]), b[2] - a[2]])
        s = np.linspace(0, 1, max(2, int(long / gap) + 1))[1:, None]
        r, t, z = (a + s * (b - a)).T
        out.append(np.c_[r * np.cos(t), r * np.sin(t), z])
    return np.vstack(out)


class MpcSession(Session):
    """A `Session` whose moves are planned by `Planner`. ``posts``: things to go around, dicts with
    xy (m, as the camera says), radius and height (m)."""

    def __init__(self, scene, on_frame=None, posts=()):
        self.offset = np.zeros(3)  # measured minus commanded fingertip when standing still
        self.posts = list(posts)
        super().__init__(scene, on_frame)
        a = self.arm
        self.planner = Planner(a.fk, a.lo, a.hi, a.step_max * HZ)
        self.fingers = Fingers(a.fk)
        self.want = None  # m, the height last asked for, before the fingers' drop was added

    def _here(self):
        return self.arm.tip(self.arm.cmd) + self.offset

    def _lowest(self, q) -> float:
        """Lowest height (m) the fingertip point may take in this pose."""
        return TABLE_Z + FLOOR + self.fingers.drop(q)

    def grip(self, width=None) -> str:
        """Jaws and height together: up as they open, down again as they close."""
        arm, here = self.arm, self._here()
        want = here[2] if self.want is None else self.want
        roll, last = float(arm.cmd[4]), arm.cmd.copy()
        jaw = GRIP_CLOSED if width is None else max(GRIP_OPEN, -width / GAP)
        jaw = float(np.clip(jaw, arm.lo[5], arm.hi[5]))
        sign, still = np.sign(jaw - arm.cmd[5]), 0
        for _ in range(int(abs(arm.cmd[5] - jaw) / arm.step_max) + 100):
            # the hand trails its command: it has to be up for where the jaws are a moment later
            soon = arm.cmd[5] + sign * min(abs(jaw - arm.cmd[5]), DELAY * HZ * arm.step_max)
            # jaws stopped by a thing hang lower than their command says
            low = max(self._lowest(np.r_[last[:5], g]) for g in (arm.q[5], arm.cmd[5], soon))
            here[2] += np.clip(max(want, low) - here[2], -RISE / HZ, RISE / HZ)
            q = arm.ik.solve(here - self.offset, self.pitch, roll, seed=last, margin=0.0)
            if q is not None and np.abs(q[:5] - last[:5]).max() < 0.05:
                last = q.copy()
            up = sign > 0 or here[2] >= low - 1e-4  # opening waits for the hand, closing does not
            self._tick(np.r_[last[:5], jaw if up else arm.cmd[5]])
            still += abs(arm.cmd[5] - jaw) < 1e-6
            if still >= 40:
                break
        return "closed" if width is None else "opened"

    # ------------------------------------------------------------ route
    def _clear(self, path, keeps) -> bool:
        for xy, keep, top in keeps:
            near = np.linalg.norm(path[:, :2] - xy, axis=1) < keep - 1e-4
            if (near & (path[:, 2] < top)).any():
                return False
        return True

    def _reach(self, path) -> bool:
        spots = path[np.linspace(0, len(path) - 1, 12).astype(int)[1:-1]]
        roll = float(self.arm.cmd[4])
        solve = self.arm.ik.solve
        return all(
            any(solve(p, ph, roll, margin=0.05) is not None for ph in PITCHES) for p in spots
        )

    def route(self, start, goal, keeps):
        """Direct if that is clear, else the shortest reachable way: inside, outside or over."""
        path = bend([start, goal])
        if self._clear(path, keeps):
            return path
        ways = []
        for xy, keep, top in keeps:
            c = np.array([*xy, 0.0])
            for side in (-1, 1):
                for extra in (0.004, 0.02, 0.04):
                    via = c * (1 + side * (keep + extra) / np.linalg.norm(c))
                    via[2] = max(start[2], goal[2])
                    ways.append(bend([start, via, goal]))
            z = top + 0.003
            ways.append(bend([start, [*start[:2], z], [*goal[:2], z], goal]))
        length = [np.linalg.norm(np.diff(w, axis=0), axis=1).sum() for w in ways]
        for i in np.argsort(length):
            if self._clear(ways[i], keeps) and self._reach(ways[i]):
                return ways[i]
        return None

    # ------------------------------------------------------------ moving
    def move(self, goal, pitch=None, turn=None, speed=60.0) -> str:
        arm, goal = self.arm, np.asarray(goal, float)
        for ph in [np.radians(pitch)] if pitch is not None else [self.pitch, *PITCHES]:
            roll = float(arm.cmd[4]) if turn is None else roll_for(arm, goal, ph, np.radians(turn))
            if roll is not None and arm.ik.solve(goal, ph, roll, margin=0.05) is not None:
                break
        else:
            hint = "" if pitch is None else " at this pitch, leave pitch out"
            return "unreachable: no arm pose puts the fingertip there" + hint
        pose = arm.ik.solve(goal, ph, roll, margin=0.05)
        self.want = goal[2]
        goal = np.r_[goal[:2], max(goal[2], self._lowest(np.r_[pose[:5], arm.q[5]]))]
        start = self._here()
        keeps = []
        for post in self.posts:
            # the cube or the start may be closer to it than a hand's width: keep what there is
            room = min(np.linalg.norm(p[:2] - post["xy"]) for p in (start, goal)) - 0.001
            keep = min(post["radius"] + HAND, room)
            keeps.append((np.asarray(post["xy"]), keep, TABLE_Z + post["height"] + OVER))
        path = self.route(start, goal, keeps)
        if path is None:
            return "unreachable: no way around what stands there"
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        empty = arm.cmd[5] - arm.q[5] < 0.1  # as `jaw_blocked`
        if empty and min(start[2], goal[2]) - TABLE_Z > SWING_Z:
            speed = max(speed, FAST)
        roll0, total = float(arm.cmd[4]), max(along[-1], 1e-6)
        turning = max(abs(roll - roll0), abs(ph - self.pitch)) / 0.7  # s it needs to turn
        speed = min(speed / 1e3, total / turning) if turning > 0 else speed / 1e3
        near, last, guess = 0, np.zeros(5), np.tile(arm.cmd[:5], (N, 1))
        told = deque([arm.tip(arm.cmd)], maxlen=int(HZ * DELAY))
        lag0, still, stuck, turned = self._behind(told), 0, 0, 0.0
        # Steps it may take in all: three times what the way needs and 10 s to settle
        for _ in range(int((3 * max(total / speed, turning) + 10) / DT)):
            # the point to chase starts beside the fingertip, so it waits for a slow arm
            here = self._here()
            window = slice(near, near + 40)
            near += int(np.linalg.norm(path[window] - here, axis=1).argmin())
            ahead = along[near] + speed * DT * np.arange(1, N + 1)
            if total < SHORT and turning > 0:
                # mostly turning: joint play hides so short a way, so go by the clock
                turned += DT
                share = np.clip((turned + DT * np.arange(N)) / max(turning, DT), 0, 1)
                ahead = total * share
            else:
                share = np.clip(ahead / total, 0, 1)
            target = np.stack([np.interp(ahead, along, path[:, i]) for i in range(3)], 1)
            end = np.clip((ahead - total + 0.03) / 0.03, 0, 1)  # the angle matters at the end
            plan = self.planner.plan(
                arm.cmd,
                last,
                guess,
                target - self.offset,
                np.full(N, ph),
                roll0 + share * (roll - roll0),
                W_PITCH + end * (W_PITCH_END - W_PITCH),
                np.array([self._lowest(np.r_[g, arm.q[5]]) for g in guess]) - self.offset[2],
                [(xy - self.offset[:2], k, top - self.offset[2]) for xy, k, top in keeps],
            )
            if plan is None:
                self._hold(arm.cmd)
                return "unreachable: no plan keeps the arm inside its limits"
            begin = arm.cmd.copy()
            for i in range(TICKS):
                self._tick(np.r_[begin[:5] + (i + 1) / TICKS * (plan[0] - begin[:5]), begin[5]])
                told.append(arm.tip(arm.cmd))
                if self._behind(told) - lag0 > LAG_STOP:
                    self.strain = arm.q.copy(), arm.q[:5] - arm.cmd[:5]
                    self._hold(np.r_[arm.q[:5], arm.cmd[5]])  # let go of the strain
                    self.pitch = float(arm.cmd[1:4].sum())
                    return "resistance"
            last = arm.cmd[:5] - begin[:5]
            guess = np.vstack([plan[1:], 2 * plan[-1] - plan[-2]])
            slow = np.abs(last).max() < 0.02 * DT
            miss = np.linalg.norm(self._here() - goal)
            if slow and miss < 0.002:
                still += 1
                error = arm.tip() - arm.tip(arm.cmd) - self.offset
                if still >= 4:  # the motors have caught up: what is left is sag
                    sag = self.offset[2]
                    self.offset += 0.4 * error
                    size = np.linalg.norm(self.offset)
                    self.offset *= min(1.0, OFFSET_MAX / max(size, 1e-9))
                    # sag pulls down. A fingertip held above its command is joint play in free air,
                    # but near the table it rests on something, which also hides the sag measured
                    # on the way: forget that, and the hand drops once the jaws open
                    if goal[2] - TABLE_Z < LOW:
                        self.offset[2] = min(self.offset[2], sag, 0.0)
                turned_ok = abs(arm.cmd[4] - roll) < 0.02 and abs(arm.cmd[1:4].sum() - ph) < 0.02
                if turned_ok and still >= 6 and (np.linalg.norm(error) < 0.001 or still > 18):
                    self.pitch = float(ph)
                    return "arrived"
                if still * DT > 4.0:  # the point is right, the angle cannot be had here
                    return "unreachable: stuck at the wrong angle"
            elif slow:
                stuck += 1
                if stuck * DT > 2.0:
                    return "unreachable: stuck on the way"
        return "unreachable: out of time on the way"

    def chase(self, aim, now, low, grip, high=0.06, speed=0.1, sink=0.03, plan=True):
        """Follow a moving target, come down on it when above it, set the gripper to ``grip`` (rad)
        without stopping, go up again. ``aim(t)``: where it will be (m, xy), ``now()``: seconds,
        ``low`` and ``high``: fingertip heights above the table, ``sink``: m/s down. ``plan=False``
        sends the next point straight through inverse kinematics instead: what is left when the
        planner is taken away."""
        arm, ph, roll = self.arm, self.pitch, float(self.arm.cmd[4])
        grip = float(np.clip(grip, arm.lo[5], arm.hi[5]))
        closing = grip > arm.cmd[5]
        last, guess = np.zeros(5), np.tile(arm.cmd[:5], (N, 1))
        told = deque([arm.tip(arm.cmd)], maxlen=int(HZ * DELAY))
        lag0, begun, down, shut, height = self._behind(told), now(), False, 0, high
        while True:
            if now() - begun > 30:
                return "unreachable: never got above it"
            here = self._here()
            miss = np.linalg.norm(arm.tip()[:2] - aim(now()))
            down = miss < (0.012 if down else 0.005)
            height = max(low, height - sink * DT) if down or shut else min(high, height + 0.03 * DT)
            target, p = np.empty((N, 3)), here.copy()
            for k in range(N):
                gap = aim(now() + LEAD + (k + 1) * DT) - p[:2]
                p[:2] += gap * min(1.0, speed * DT / max(np.linalg.norm(gap), 1e-9))
                drop = sink * DT * k if down or shut else -0.03 * DT * k
                p[2] = TABLE_Z + np.clip(height - drop, low, high)
                target[k] = p
            if plan:
                out = self.planner.plan(
                    arm.cmd,
                    last,
                    guess,
                    target - self.offset,
                    np.full(N, ph),
                    np.full(N, roll),
                    np.full(N, W_PITCH_END),
                    TABLE_Z + FLOOR - self.offset[2],
                    [],
                )
                step = None if out is None else out[0]
            else:
                for tilt in np.radians([0, -4, 4, -8, 8, -14, 14, -20, 20]):
                    step = arm.ik.solve(target[0] - self.offset, ph + tilt, roll, arm.cmd, 0.05)
                    if step is not None:  # slow all joints alike, so the direction stays right
                        far = np.abs(step[:5] - arm.cmd[:5]).max() / (arm.step_max * TICKS)
                        step = arm.cmd + (step - arm.cmd) / max(1.0, far)
                        break
            if step is None:
                return "unreachable: it left the area the arm can reach"
            level = arm.tip(arm.cmd)[2] + self.offset[2] - TABLE_Z
            if shut or (down and level < low + 0.002):
                shut += 1
            begin = arm.cmd.copy()
            for i in range(TICKS):
                q = np.r_[begin[:5] + (i + 1) / TICKS * (step[:5] - begin[:5]), begin[5]]
                self._tick(np.r_[q[:5], grip if shut else begin[5]])
                told.append(arm.tip(arm.cmd))
                if self._behind(told) - lag0 > LAG_STOP:
                    self._hold(np.r_[arm.q[:5], arm.cmd[5]])
                    return "resistance"
            # Letting go: follow until the fingers are open. Closing: stop after 0.24 s, because
            # then the target moves with the hand, and following it would never end.
            if shut >= 3 and (closing or abs(arm.cmd[5] - grip) < 0.02):
                wait = int(abs(arm.cmd[5] - grip) / (4 * arm.step_max)) + 25
                for _ in range(wait):
                    self._tick(np.r_[arm.cmd[:5], grip])
                return "arrived"
            last = arm.cmd[:5] - begin[:5]
            if plan:
                guess = np.vstack([out[1:], 2 * out[-1] - out[-2]])

    def _hold(self, q):
        for _ in range(15):
            self._tick(q)
