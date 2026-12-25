"""Pick when the camera is a little wrong: when a finger lands on the thing or the jaws come up
empty, open them as wide as they go and try the same spot again. A wide thing leaves no room even
then: if a finger lands with the jaws fully open, try beside it, to one side and then the other.

Needs no force sensor: "landed" is the fingertip falling behind its command (`Session.move`). Two
cleverer ways were built and dropped (issue 012): reading from the joints which finger landed, and
keeping guesses of where the thing really is. Neither held more things than this.
"""

import numpy as np

from robot_manipulator.assistant.grips import different, grips, upright
from robot_manipulator.assistant.teleop import X, Y
from robot_manipulator.sim.envs.cube_place import TABLE_Z

SHIFT = 0.012  # m along the closing direction: about what the camera is wrong by
OPENED = 70.0  # mm, the jaws as wide as they go: room for being wrong


def low(height):
    return float(np.clip(420 * height, 5, 14))


def rise(s, mm):
    """Up by ``mm``. Slow motors trail a free lift by as much as a small push does, so one that was
    stopped goes on from there, twice at most and never pushing harder."""
    goal, r = 1e3 * s.arm.tip()[2] + mm, "arrived"
    for _ in range(3):
        left = goal - 1e3 * s.arm.tip()[2]
        if left < 5:
            return "arrived"
        r = s.command({"do": "move", "by": [0, 0, float(left)]})["result"]
        if r != "resistance":
            break
    return r


def pick(s, pts, height, tries=4, wide=False, shift=True):
    """Pick with up to ``tries`` attempts from one look. ``wide``: jaws fully open from the first
    try on, for a thing with nothing beside it. ``shift``: go beside
    a spot where the fully open jaws landed. Returns (what happened, where it was gripped)."""
    high, said, at = max(60.0, 1e3 * height + 25), "no grip in reach", None
    beside = [SHIFT, -SHIFT] if shift else []
    off = 0.0
    ways = different(grips(pts, (pts.min(0) + pts.max(0)) / 2))
    for n in range(tries):
        for way in ways:
            _, turn, xy, width = way
            xy = xy + off * np.array([np.cos(turn), np.sin(turn)])
            xy = np.clip(xy, [X[0], Y[0]], [X[1], Y[1]])
            pitch = upright(s.arm, xy, turn, high, low(height))
            if pitch is None:
                continue
            gap = OPENED if n or wide else float(np.clip(1e3 * width + 26, 40, OPENED))
            s.command({"do": "grip", "width": gap})
            to = {"do": "move", "x": 1e3 * xy[0], "y": 1e3 * xy[1]}
            how = {"pitch": pitch, "turn": float(np.degrees(turn))}
            if s.command({**to, "z": high, **how})["result"] == "arrived":
                break
        else:
            return said, at
        ways, at = [way], xy  # stay with the grip that can be reached
        r = s.command({**to, "z": low(height), "speed": 40})["result"]
        if r == "arrived":
            shut, z = s.command({"do": "grip", "close": True})["jaw_gap_mm"], s.arm.tip()[2]
            rise(s, 60)
            if s.state()["jaw_gap_mm"] > 3:
                up = s.arm.tip()[2] - z > 0.04
                return ("picked" if up else "held, but it does not come up"), at
            said = "slipped" if shut > 3 else "closed on nothing"
        else:
            said = f"down: {r}"
            if gap == OPENED and beside:
                off = beside.pop(0)
            rise(s, high - 1e3 * (s.arm.tip()[2] - TABLE_Z))
    return said, at
