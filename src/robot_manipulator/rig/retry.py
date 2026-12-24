"""What to do after a failed try: where to aim next, from what the last tries showed.

One try = (aim, outcome, where the camera saw the cube afterwards). The camera may be off by a
constant offset, shared by the cube and the destination, that nobody knows. Two facts follow from
the shape of the gripper:

- Across the fingers (their closing direction) the jaws open 7 cm and centre the cube, so an offset
  there does not lose the cube; it puts it down that much off, which the next photo measures.
- Along the fingers they are narrow: an offset there closes on nothing and does not say which side
  the cube was on.
- An offset across them larger than the opening puts a finger on top of the cube: the tip stops
  above its command and the jaws never close (`BLOCKED`). Again the side is unknown.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EMPTY, DROPPED, PLACED, BLOCKED = "empty", "dropped", "placed", "blocked"
STEP = 0.014  # m, how far to search: the fingers catch a cube up to about 10 mm off along them
SEEN = 0.002  # m, a smaller move of the cube between two photos means nothing
MAX_SHIFT = 0.030  # m, no correction beyond this: look for another cause instead


@dataclass
class Aim:
    """Added to what the camera says, in the base frame (m)."""

    cube: np.ndarray = field(default_factory=lambda: np.zeros(2))
    place: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def clipped(self) -> Aim:
        c, p = (np.clip(x, -MAX_SHIFT, MAX_SHIFT) for x in (self.cube, self.place))
        return Aim(c, p)


@dataclass
class Try:
    aim: Aim
    outcome: str
    cube: np.ndarray  # seen before the try
    place: np.ndarray  # destination in the camera's frame
    after: np.ndarray | None  # seen after the try
    jaw: float = 0.0  # closing direction at the grasp (rad)
    lag: np.ndarray = field(default_factory=lambda: np.zeros(3))  # tip minus command at the end

    @property
    def miss(self) -> np.ndarray | None:
        """Cube minus destination in the photo: a shared camera offset cancels."""
        return None if self.after is None else self.after - self.place


def once(tries: list[Try]) -> Aim | None:
    return None if tries else Aim()


def blind(tries: list[Try]) -> Aim | None:
    """Try again exactly the same way, from a new photo."""
    return Aim()


def searching(tries: list[Try]) -> Aim | None:
    """Subtract a measured misplacement; after a miss search one side of the jaws, then the other.

    Along the fingers after an empty close, across them after a blocked descent."""
    if not tries:
        return Aim()
    t = tries[-1]
    if t.outcome == PLACED and t.miss is not None:
        return Aim(t.aim.cube - t.miss, t.aim.place - t.miss).clipped()
    if t.outcome in (EMPTY, BLOCKED):
        same = [x for x in tries if x.outcome == t.outcome]
        first, side = same[0], 1.0 if len(same) % 2 else -1.0
        a = first.jaw + (np.pi / 2 if t.outcome == EMPTY else 0.0)
        shift = side * STEP * np.array([np.cos(a), np.sin(a)])
        return Aim(first.aim.cube + shift, first.aim.place + shift).clipped()
    return Aim(t.aim.cube, t.aim.place)


def pushed(tries: list[Try]) -> Aim | None:
    """Like `searching`, but closing on nothing pushes the cube away: search first where it went.

    Learned policies found this. In 1005 empty closes on the twin that moved the cube more than
    3 mm along the fingers, it lay on that side 96 % of the time."""
    if not tries or tries[-1].outcome not in (EMPTY, DROPPED) or tries[-1].after is None:
        return searching(tries)
    t = tries[-1]
    along = np.array([-np.sin(t.jaw), np.cos(t.jaw)])
    moved = float((t.after - t.cube) @ along)
    if abs(moved) < SEEN:  # camera noise
        return searching(tries)
    shift = np.sign(moved) * STEP * along
    return Aim(t.aim.cube + shift, t.aim.place + shift).clipped()


RULES = {"once": once, "blind": blind, "searching": searching, "pushed": pushed}
