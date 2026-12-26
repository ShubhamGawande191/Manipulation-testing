"""Pick this, place it here, while somebody may move things: small skills, chained by what is true.

    not in the jaws, not at the goal   -> look, get above it, come down, close, lift
    in the jaws                        -> carry it above the goal, lower, open, go up
    at the goal                        -> done

Nothing remembers "step 3 of 5". After every skill, finished or broken off, the chain looks again
and picks the skill that fits, so a thing that was moved, dropped or taken needs no special case.
A `guard` watches while a skill runs and breaks it off once its reason has gone. The skills are
ordinary `Session` moves here; a learned policy can take the place of any of them.

``eyes`` gives sightings: ``eyes.thing`` = (outline n x 2 in m, height in m) or None while hidden,
``eyes.goal`` = where to put it (m), ``eyes.age`` = s since the thing was last seen.
"""

import numpy as np

from robot_manipulator.assistant.grips import different, grips, upright
from robot_manipulator.assistant.teleop import GAP, HZ, X, Y
from robot_manipulator.rig.arm import GRIP_OPEN
from robot_manipulator.sim.envs.cube_place import PAN_X

MOVED = 0.008  # m: more than the camera's own jitter, less than the room beside the fingers
NEAR = 0.015  # m from the goal counts as there
WIDE = -GAP * GRIP_OPEN  # mm
PAD = 18.0  # mm, length of the finger pads that should lie against the thing
LOW = 28.0  # mm high: a hand that stops short still meets the lower half of taller things
PALM = 30.0  # mm of a tall thing that fit between fingertip and palm


class Changed(Exception):
    """What the running skill relied on is no longer true."""


def middle(outline):
    return (outline.min(0) + outline.max(0)) / 2


def grip_height(height):
    """Fingertip height above the table (mm): under the middle of low things, and as deep as the
    palm allows on tall ones."""
    return float(max(np.clip(420 * height, 3, 14), 1e3 * height - PALM))


class Chain:
    """``watch``: break a skill off when things change. ``again``: look and choose again after every
    skill; without it this is an ordinary script that looks once. ``low``: things under
    `LOW` are closed on just above the table (`Session.close_low`), twin only."""

    def __init__(self, s, eyes, watch=True, again=True, limit=60.0, low=False):
        self.s, self.eyes, self.watch, self.again, self.limit = s, eyes, watch, again, limit
        self.guard, self.log, tick = None, [], s._tick
        self.low = low
        self.failed = 0  # grips that did not work since the last one that did
        self.short = np.zeros(2)  # m, by how much the last placing missed: added to the next aim
        self.tall = None  # height when it was first seen

        def ticked(q):
            tick(q)
            eyes.update()
            if self.watch and self.guard:
                why = self.guard()
                if why:
                    self.guard = None
                    raise Changed(why)

        s._tick = ticked

    # ------------------------------------------------------------ what is true now
    def holding(self) -> bool:
        """The jaws were told to close and something keeps them apart."""
        now = self.s.state()  # the driver limits the squeeze, so the command is never "closed"
        return now["jaw_blocked"] and now["jaw_gap_mm"] > 3

    def seen(self, still=0.3, wait=2.5):
        """The thing, once it has stood still for a moment. Moves the arm aside if that hides it."""
        for go_aside in (False, True):
            if go_aside:
                self.up(80)
                self.s.command({"do": "aside"})
            first, since = None, 0
            for _ in range(int(wait * HZ)):
                self.wait(1)
                if self.eyes.thing is None:
                    first = None
                    continue
                at = middle(self.eyes.thing[0])
                if first is None or np.linalg.norm(at - first) > 0.003:
                    first, since = at, 0
                since += 1
                if since > still * HZ:
                    return self.eyes.thing
        return None

    # ------------------------------------------------------------ skills
    def wait(self, ticks):
        for _ in range(ticks):
            self.s._tick(self.s.arm.cmd)

    def go(self, xy, z, **more):
        xy = np.clip(xy, [X[0], Y[0]], [X[1], Y[1]])
        c = {"do": "move", "x": 1e3 * xy[0], "y": 1e3 * xy[1], "z": z, **more}
        return self.s.command(c)["result"]

    def up(self, z):
        """Straight up to ``z`` mm, if it is lower."""
        tip = self.s.state()["tip_mm"]
        if tip[2] < z - 2:
            by = [0, 0, float(min(z, 195) - tip[2])]
            if self.s.command({"do": "move", "by": by})["result"].startswith("unreach"):
                self.s.command({"do": "move", "by": by, "pitch": 60})

    def ways(self, outline, at0, high, low):
        """Grips the arm can reach, best first. High up the hand has to lean. Jaws that close along
        the lean then meet an upright side at an angle and hold it by an edge; across it they lie
        flat. That gap (mm) is added to the cost of the grip."""
        out = []
        for cost, t, at, width in different(grips(outline, at0), 6):
            pitch = upright(self.s.arm, at, t, high, low, self.eyes.goal)
            if pitch is not None:
                away = np.arctan2(at[1], at[0] - PAN_X)
                gap = PAD * np.tan(np.radians(90 - pitch)) * abs(np.cos(t - away))
                out.append((cost + gap, t, at, width, pitch))
        return sorted(out, key=lambda g: g[0])[:4]

    def pick(self, outline, height) -> str:
        at0, tall = middle(outline), 1e3 * height
        low, high = grip_height(height), min(max(60, tall + 25), 170)

        def moved():
            now = self.eyes.thing
            if now is not None and np.linalg.norm(middle(now[0]) - at0) > MOVED:
                return "it was moved"
            if self.eyes.gone:
                return "it was taken away"

        self.guard = moved
        self.up(high)
        ways = self.ways(outline, at0, high, low)
        k = self.failed % max(1, len(ways))  # never the same try twice in a row
        for _, t, at, width, pitch in ways[k:] + ways[:k]:
            self.s.command({"do": "grip", "width": float(np.clip(1e3 * width + 26, 40, WIDE))})
            r = self.go(at, high, turn=float(np.degrees(t)), pitch=pitch)
            if r == "arrived":
                break
        else:
            return "no grip in reach"
        r = self.go(at, low, speed=40)
        self.guard = None
        if r != "arrived":
            self.failed += 1
            return f"down: {r}"
        near = self.low and tall < LOW
        self.s.command({"do": "grip", "close": True, **({"low": True} if near else {})})
        if near:
            low = self.s.state()["tip_mm"][2]
        self.held = (at - at0, np.arctan2(at[1], at[0] - PAN_X), low)
        self.s.command({"do": "move", "by": [0, 0, 60 if low < 100 else 40]})
        if self.holding():
            self.failed = 0
            return "picked"
        self.failed += 1
        return "closed on nothing"

    def place(self) -> str:
        goal, (off, pan, low) = self.eyes.goal.copy(), self.held
        aim = goal + self.short
        tip = aim.copy()
        for _ in range(8):  # the thing turns with the base while it is carried
            a = np.arctan2(tip[1], tip[0] - PAN_X) - pan
            c, k = np.cos(a), np.sin(a)
            tip = aim + np.array([[c, -k], [k, c]]) @ off

        def wrong():
            if np.linalg.norm(self.eyes.goal - goal) > MOVED:
                return "the goal was moved"
            if not self.holding():
                return "it is no longer in the jaws"

        self.guard = wrong
        for pitch in (float(np.degrees(self.s.pitch)), None):
            how = {} if pitch is None else {"pitch": pitch}
            r = self.go(tip, min(low + 50, 180), **how)
            r = self.go(tip, low + 1, speed=40, **how) if r == "arrived" else r
            if not r.startswith("unreach"):
                break
        self.guard = None
        if r not in ("arrived", "resistance"):
            return f"place: {r}"
        self.s.command({"do": "grip", "width": WIDE if low > 40 else min(WIDE, 60)})
        self.up(min(low + 60, 180))
        return "placed"

    # ------------------------------------------------------------ choosing
    def step(self) -> str:
        if self.holding():
            return self.place()
        thing = self.seen()
        if thing is None:
            return "not seen"
        self.tall = self.tall or thing[1]
        if np.linalg.norm(middle(thing[0]) - self.eyes.goal) < NEAR:
            return "done" if thing[1] > 0.8 * self.tall else "there, but it fell over"
        miss = self.eyes.goal - middle(thing[0])
        if self.log and self.log[-1][1] == "placed" and np.linalg.norm(miss) < 0.03:
            self.short += miss
        return self.pick(*thing)

    def run(self) -> str:
        while self.s.ticks < self.limit * HZ:
            try:
                said = self.step()
            except Changed as why:
                said = str(why)
                self.s.pitch = float(self.s.arm.ik.task(self.s.arm.cmd)[3])
                self.wait(5)
            finally:
                self.guard = None
            self.log.append((round(self.s.ticks / HZ, 1), said))
            if said in ("done", "there, but it fell over") or (not self.again and said != "picked"):
                return said
            if said == "no grip in reach" and [w for _, w in self.log[-3:]] == [said] * 3:
                return said  # better to say so than to stand there
        return "out of time"
