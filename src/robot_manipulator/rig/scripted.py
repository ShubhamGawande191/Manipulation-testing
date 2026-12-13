"""Scripted grasp-and-drop for the auto-reset rig, shared by the real arm (`rig pick`) and the
MuJoCo twin (`sim/rig.py`), so both run the same motion code.

This is the reset / demo generator and the baseline, not the task controller (planned motion is not
dynamic); the learned policy replaces `grasp_drop`'s grasp part.
"""

from __future__ import annotations

import numpy as np

from robot_manipulator.rig.arm import GRIP_CLOSED, GRIP_OPEN
from robot_manipulator.sim.model import JOINTS

PITCHES = np.radians([90, 80, 70, 60, 45, 30])
LIFT_DZ = 0.03  # m, slow straight lift with the drag check before the joint-space transit


def best_pitch(arm, p, roll=-np.pi / 2, also=(), max_pitch: float | None = None):
    """Steepest tool pitch (closest to straight down) with an in-limits IK solution at p and at
    every point in ``also`` (a straight-line move keeps the pitch: straight down is feasible
    near the table only). ``max_pitch`` (rad) caps it, for a tilted approach."""
    for ph in PITCHES:
        if max_pitch is not None and ph > max_pitch + 1e-9:
            continue
        if all(
            arm.ik.solve(np.asarray(x, float), ph, roll, margin=0.05) is not None
            for x in (p, *also)
        ):
            return float(ph)
    return None


def joint_goal(arm, p, roll=-np.pi / 2, grip=None):
    ph = best_pitch(arm, p, roll)
    if ph is None:
        raise ValueError(f"no IK solution at {p}")
    return arm.solve(p, ph, roll, grip), ph


def jaw_angle(arm, q) -> float:
    """Direction (rad, base frame, mod pi) in which the PincOpen jaws close, at joint vector q."""
    import mujoco

    m = arm.fk.m
    if not hasattr(arm, "_jaw_data"):
        arm._jaw_data = mujoco.MjData(m)
        arm._jaw_adr = [
            m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINTS
        ]
        arm._jaw_ids = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in ("pinc_left_finger", "pinc_right_finger")
        ]
    d = arm._jaw_data
    d.qpos[:] = 0
    d.qpos[arm._jaw_adr] = q
    mujoco.mj_kinematics(m, d)
    v = d.xpos[arm._jaw_ids[1]] - d.xpos[arm._jaw_ids[0]]
    return float(np.arctan2(v[1], v[0]) % np.pi)


def roll_for(arm, p, pitch: float, theta: float, also=()) -> float | None:
    """wrist_roll that makes the jaws close along ``theta`` (rad, base frame); of the two
    solutions (theta, theta + pi) the one nearest -pi/2, the roll used everywhere else. The roll
    must also be feasible at every point in ``also`` (checked best-first, so few extra solves)."""
    p = np.asarray(p, float)

    def costs(rolls, polish=True):
        out = []
        for roll in rolls:
            q = arm.ik.solve(p, pitch, roll, margin=0.05, polish=polish)
            if q is None:
                continue
            err = abs((jaw_angle(arm, q) - theta + np.pi / 2) % np.pi - np.pi / 2)
            out.append((err + 0.05 * abs(roll + np.pi / 2), float(roll)))
        return out

    # unpolished coarse grid, then a polished fine grid around the best few (same 1.3 deg
    # resolution as a 241-point polished sweep, ~10x cheaper; plan() runs on every env reset)
    coarse = np.linspace(arm.lo[4], arm.hi[4], 49)
    step = coarse[1] - coarse[0]
    cands = []
    for _, r0 in sorted(costs(coarse, polish=False))[:4]:
        fine = np.clip(r0 + np.linspace(-step, step, 11)[1:-1], arm.lo[4], arm.hi[4])
        cands += costs(fine)
    for _, roll in sorted(cands):
        if all(
            arm.ik.solve(np.asarray(x, float), pitch, roll, margin=0.05) is not None for x in also
        ):
            return roll
    return None


# PincOpen opening from the MJCF (finger meshes, couplings applied; not yet checked on the real
# gripper): gripper rad -> fingertip-pad span, outer extent of the finger arms (m)
GRIP_TABLE = np.array(
    [[-1.833, 0.089, 0.128], [-1.2, 0.065, 0.104], [-0.8, 0.049, 0.088], [-0.4, 0.033, 0.072]]
)
GRASP_CLEARANCE = 0.022  # m, pad span beyond the object's short side (detection error ~1 cm)
WALL_MARGIN = 0.005  # m, open finger arms to the tray's inner floor edge
FINGER_HALF_WIDTH = 0.02  # m, finger width / tilt allowance across the jaw axis


def grip_opening(width: float) -> tuple[float, float]:
    """(gripper rad, outer half-extent m) opening the pads to ``width + GRASP_CLEARANCE``."""
    g, span, outer = GRIP_TABLE[::-1].T  # increasing span for np.interp
    want = np.clip(width + GRASP_CLEARANCE, span[0], span[-1])
    return float(np.interp(want, span, g)), float(np.interp(want, span, outer)) / 2


def jaw_plan(o: dict, rig: dict) -> tuple[float, float] | None:
    """(closing direction rad, gripper opening rad) whose open fingers stay over the tray floor,
    or None.

    The first live pick (2026-11-01 12:49) closed toward a side wall 1.5 cm from the object,
    caught the wall and dragged the tray off the table edge. Across the long axis is preferred;
    along it only for squarish blobs (the jaws must still fit across)."""
    (x0, x1), (y0, y1) = rig["tray"]["x"], rig["tray"]["y"]
    long_, short = o["size_m"]
    across = np.radians(o["angle_deg"] + 90.0)
    options = [(across, short)] + ([(across + np.pi / 2, long_)] if long_ < 1.3 * short else [])
    for th, width in options:
        grip, half = grip_opening(width)
        along, perp = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
        pm = np.array([-1.0, 1.0])[:, None]
        ends = np.vstack([o["xy"] + pm * along * half, o["xy"] + pm * perp * FINGER_HALF_WIDTH])
        m = WALL_MARGIN
        if np.all(
            (ends[:, 0] > x0 + m)
            & (ends[:, 0] < x1 - m)
            & (ends[:, 1] > y0 + m)
            & (ends[:, 1] < y1 - m)
        ):
            return float(th), grip
    return None


def plan(
    arm,
    o: dict,
    rig: dict,
    grasp_dz: float = 0.012,
    hover_dz: float = 0.07,
    max_pitch: float | None = None,
) -> dict | str:
    """Grasp plan for tray object ``o`` (detector dict), or the reason there is none."""
    jp = jaw_plan(o, rig)
    if jp is None:
        return "near_wall"
    theta, g_open = jp
    x, y = o["xy"]
    floor = rig["tray"]["floor_z"]
    p = [x, y, floor + grasp_dz]
    path = ([x, y, floor + hover_dz], [x, y, floor + grasp_dz + LIFT_DZ])
    pitch = best_pitch(arm, p, also=path, max_pitch=max_pitch)
    if pitch is None:
        return "unreachable"
    roll = roll_for(arm, p, pitch, theta, also=path)
    if roll is None:
        return "no_roll"
    return {
        "x": x,
        "y": y,
        "theta": theta,
        "grip_open": g_open,
        "pitch": pitch,
        "roll": roll,
        "grasp_dz": grasp_dz,
        "size_m": list(o["size_m"]),
    }


def grasp_drop(
    arm,
    pl: dict,
    rig: dict,
    q_empty: float,
    hover_dz: float = 0.07,
    drop_z: float = 0.16,
    grasp=None,
) -> dict:
    """Hover -> descend -> close -> slow lift with drag check -> transit -> drop over the cylinder.
    Starts and ends wherever the arm is (callers handle the observation pose). Returns a log row;
    ``row["lift"] == "drag"`` means something anchored was grasped (released, backed off).

    ``grasp``: replaces descend/close/lift from the hover (e.g. `rig.grasp_policy.LearnedGrasp`):
    ``grasp(arm, pl, rig, q_empty) -> dict`` with at least ``lift`` ("arrived" when it ended
    lifted) and ``q_closed``."""
    floor, safe = rig["tray"]["floor_z"], rig["safe_transit_z"]
    x, y, pitch, roll, g_open = pl["x"], pl["y"], pl["pitch"], pl["roll"], pl["grip_open"]
    z_grasp = floor + pl["grasp_dz"]
    row: dict = {
        "pitch_deg": round(float(np.degrees(pitch)), 1),
        "roll": round(roll, 3),
        "grip_open": round(g_open, 3),
    }
    arm.grip(g_open)
    q_hover = arm.solve([x, y, floor + hover_dz], pitch, roll, g_open)
    if q_hover is None:  # plan() checked this point; only a different IK seed can get here
        row["lift"] = "ik"
        return row
    arm.move_joints(q_hover, timeout=20)
    if grasp is not None:
        row.update(grasp(arm, pl, rig, q_empty))
    else:
        r = arm.move_tip([x, y, z_grasp], pitch, roll, speed=0.03)
        row["grasp_tip"] = r.tip.round(4).tolist()
        row["q_closed"] = arm.grip(GRIP_CLOSED, wait_s=1.0)
        # first 3 cm slowly with the drag check: an anchored load (the tray) makes the tip lag
        lift = arm.move_tip(
            [x, y, z_grasp + LIFT_DZ], pitch, roll, speed=0.02, max_lag_growth=0.006
        )
        row["lift"] = lift.reason
    g = row["q_closed"]
    if row["lift"] == "drag":
        arm.grip(GRIP_OPEN, wait_s=0.8)
        arm.move_tip([x, y, floor + hover_dz], pitch, roll, speed=0.02)
        return row
    # up to transit height in joint space at the steepest pitch feasible there (a straight line at
    # the grasp pitch is often infeasible: straight down only works near the table)
    p_safe = [x, y, safe]
    ph = best_pitch(arm, p_safe, roll)
    q_safe = None if ph is None else arm.solve(p_safe, ph, roll)
    if q_safe is None:
        arm.grip(GRIP_OPEN, wait_s=0.8)
        row["lift"] = "ik_safe"
        return row
    arm.move_joints(q_safe, timeout=20)
    row["q_lifted"] = g2 = float(arm.q[5])
    row["holding"] = holding = bool(g2 < q_empty - 0.12 and g < q_empty - 0.12)
    if holding:
        cyl = np.r_[rig["cylinder"]["rim_center_xy"], drop_z]
        ph = best_pitch(arm, cyl)
        q_drop = None if ph is None else arm.solve(cyl, ph, -np.pi / 2)
        if q_drop is None:
            arm.grip(GRIP_OPEN, wait_s=0.8)  # let it fall back into the tray below
            row["lift"] = "ik_drop"
            return row
        arm.move_joints(q_drop, timeout=20)
        arm.grip(GRIP_OPEN, wait_s=0.8)
    else:
        arm.grip(GRIP_OPEN, wait_s=0.5)
    return row
