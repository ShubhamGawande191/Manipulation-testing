"""One supervised 24 mm cube transfer. No dynamics rollout or browser-supplied joints."""

import time

import numpy as np
import yaml

from robot_manipulator.harness.backend import clip_to_travel, travel_limits_deg
from robot_manipulator.profile import REPO
from robot_manipulator.rig.arm import HZ
from robot_manipulator.rig.scripted import grip_opening
from robot_manipulator.vision.workspace import WorkspaceCamera

from .cube import locate

SIDE = 0.024
OPEN = grip_opening(SIDE)[0]
CLOSE = -0.06
HIGH = 0.11


def targets(markers):
    px = np.asarray(markers)
    if (
        px.shape != (2, 2)
        or px.dtype.kind not in "iuf"
        or not np.all((px >= 0) & (px < [640, 480]))
    ):
        raise ValueError("Select two workspace pixels.")
    cam = WorkspaceCamera.from_config()
    floor = yaml.safe_load((REPO / "config/scene_bench.yaml").read_text())["table"]["top_z"]
    xy = np.array(
        [cam.pixel_to_plane([p], z)[0, :2] for p, z in zip(px, (floor + SIDE, floor), strict=True)]
    )
    if not np.all((xy >= [0.16, -0.14]) & (xy <= [0.29, 0.14])):
        raise ValueError("Select points in the central tabletop reach area.")
    if np.linalg.norm(xy[0] - xy[1]) < 0.06:
        raise ValueError("Separate the markers by at least 60 mm.")
    return xy, floor


def check_cube(snapshot, source):
    frame = snapshot()
    if not frame:
        raise ValueError("Workspace camera unavailable.")
    if np.linalg.norm(np.asarray(locate(frame)) - source) > 6:
        raise ValueError("Cube moved or marker 1 misses its top center. Select again.")


def plan(arm, xy, floor):
    """Solve both vertical paths before driving. Tilt only above the grasp region."""
    paths = []
    for i, point in enumerate(xy):
        path = []
        low = floor + SIDE / 2 + i * 0.004
        for z in np.linspace(low, HIGH, 101):
            pitch = np.interp(z, [floor + 0.042, HIGH], [np.pi / 2, 1.05])
            q = arm.solve(np.r_[point, z], pitch, grip=OPEN)
            if q is None or (path and np.max(abs(q - path[-1])) > 0.08):
                raise ValueError(f"Marker {i + 1} has no continuous approach. Move closer.")
            path.append(q)
        paths.append(np.array(path))
    pick, place = paths
    carry = np.linspace(pick[-1], place[-1], 101)
    moves = []
    for name, path, grip in (
        ("Approach", pick[-1:], OPEN),
        ("Lower", pick[::-1], OPEN),
        ("Close", pick[:1], CLOSE),
        ("Lift", pick, CLOSE),
        ("Carry", carry, CLOSE),
        ("Place", place[::-1], CLOSE),
        ("Release", place[:1], OPEN),
        ("Withdraw", place, OPEN),
    ):
        poses = path.copy()
        poses[:, 5] = grip
        moves.append((name, poses))
    return moves


def validate(arm, moves):
    jm = arm.be.joint_map
    travel = travel_limits_deg(arm.be._robot)
    prev = arm.cmd
    for name, poses in moves:
        for q in poses:
            if not np.all((q >= arm.lo) & (q <= arm.hi)):
                raise ValueError(f"{name} exceeds joint limits.")
            mapped = jm.lerobot_to_sim(clip_to_travel(jm.sim_to_lerobot(q), travel))
            if not np.allclose(mapped, q, atol=1e-6):
                raise ValueError(f"{name} exceeds calibrated travel.")
            if name in ("Approach", "Carry"):
                for sample in np.linspace(prev, q, 101 if name == "Approach" else 2):
                    if arm.tip(sample)[2] < 0.10:
                        raise ValueError(f"{name} leaves raised transit region.")
            prev = q


def execute(arm, moves, stopped):
    """Follow synchronized joint segments with per-tick cancellation and feedback."""
    arm._guards()
    arm._next = time.monotonic()
    for name, poses in moves:
        start_tip = arm.tip(arm.cmd)
        lag = np.linalg.norm(arm.tip() - start_tip)
        for goal in poses:
            start = arm.cmd.copy()
            ticks = max(1, int(np.ceil(np.max(abs(goal - start)) / arm.step_max)))
            if name in ("Lower", "Place", "Lift", "Withdraw"):
                ticks = max(
                    ticks, int(np.ceil(HZ * np.linalg.norm(arm.tip(goal) - arm.tip(start)) / 0.015))
                )
            for q in np.linspace(start, goal, ticks + 1)[1:]:
                if stopped():
                    raise RuntimeError(f"Stopped during {name}. Torque remains on.")
                actual = arm.step(q)
                if not np.isfinite(actual).all() or np.max(abs(actual[:5] - q[:5])) > 0.04:
                    raise RuntimeError(f"{name} tracking error.")
                if (
                    name in ("Lower", "Place", "Lift", "Withdraw")
                    and np.linalg.norm(arm.tip(actual) - arm.tip(q)) - lag > 0.006
                ):
                    raise RuntimeError(f"Possible contact or drag during {name}.")
                if name in ("Lift", "Carry", "Place") and actual[5] > CLOSE - 0.12:
                    raise RuntimeError("Grasp lost.")
        for _ in range(int(0.4 * HZ)):
            if stopped():
                raise RuntimeError("Transfer stopped. Torque remains on.")
            actual = arm.step(poses[-1])
            if not np.isfinite(actual).all() or np.max(abs(actual[:5] - poses[-1, :5])) > 0.04:
                raise RuntimeError(f"{name} tracking error.")
        if name in ("Close", "Lift", "Carry", "Place"):
            if not OPEN + 0.1 < actual[5] < CLOSE - 0.12:
                raise RuntimeError("Cube grip unconfirmed.")
        elif abs(actual[5] - OPEN) > 0.06:
            raise RuntimeError("Gripper opening unconfirmed.")
