"""Where to grip a thing nobody has seen before, from its outline on the table alone.

The rule is that of `tracks/command-pick-place/bench.py` (on the pick-and-place branch): slide a
pair of pads over the outline and prefer flat edges, near the middle, not too wide.
"""

import numpy as np

from robot_manipulator.rig.scripted import PITCHES, roll_for
from robot_manipulator.sim.envs.cube_place import TABLE_Z

PAD = 0.024  # m, fingertip width and a little margin
OPEN = 0.056  # m, widest thing worth trying


def grips(pts: np.ndarray, middle: np.ndarray) -> list[tuple]:
    """``pts``: outline points (n x 2, m), ``middle``: about where its weight is. Returns
    (cost in mm, closing direction in rad, point to grip, width), best first."""
    rel, out = pts - middle, []
    for t in np.radians(np.arange(0, 180, 10)):
        a, b = rel @ [np.cos(t), np.sin(t)], rel @ [-np.sin(t), np.cos(t)]
        for off in np.arange(-0.025, 0.026, 0.005):
            cell = np.floor((b - off + PAD / 2) / 0.004).astype(int)
            edge = [(a[cell == i].max(), a[cell == i].min()) for i in range(6) if i in cell]
            if len(edge) < 3:
                continue
            hi, lo = np.array(edge).T
            width = hi.max() - lo.min()
            if width > OPEN:
                continue
            gap = (hi.max() - hi).mean() + (lo - lo.min()).mean() + 0.002 * (6 - len(edge))
            cost = 1e3 * (gap + 0.15 * abs(off) + 0.1 * max(0, width - 0.04))
            mid = (hi.max() + lo.min()) / 2
            at = middle + mid * np.array([np.cos(t), np.sin(t)])
            out.append((cost, t, at + off * np.array([-np.sin(t), np.cos(t)]), width))
    return sorted(out, key=lambda g: g[0])


def different(found: list[tuple], n: int = 4) -> list[tuple]:
    """The best few that are not almost the same grip."""
    kept = []
    for g in found:
        if all(
            abs((g[1] - k[1] + np.pi / 2) % np.pi - np.pi / 2) > np.radians(25)
            or np.linalg.norm(g[2] - k[2]) > 0.012
            for k in kept
        ):
            kept.append(g)
        if len(kept) == n:
            break
    return kept


def upright(arm, xy, turn, high, low, goal=None):
    """Steepest pitch (deg) that reaches both heights (mm) with the jaws closing along ``turn``.
    A leaning hand touches the table with one finger before the other. ``goal`` (xy): prefer one
    that also reaches there, because a thing put down at another pitch lands on its edge."""

    def reach(xy, ph, roll):
        ends = [np.r_[xy, TABLE_Z + z / 1e3] for z in (high, low)]
        return all(arm.ik.solve(p, ph, roll, margin=0.05) is not None for p in ends)

    found = []
    for ph in PITCHES:
        roll = roll_for(arm, np.r_[xy, TABLE_Z + low / 1e3], ph, turn)
        if roll is not None and reach(xy, ph, roll):
            if goal is None or reach(goal, ph, roll):
                return float(np.degrees(ph))
            found.append(float(np.degrees(ph)))
    return found[0] if found else None
