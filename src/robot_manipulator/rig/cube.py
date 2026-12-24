"""One "pick the cube, place it there" attempt on a `RigArm`: the real follower or the twin.

Swing clear, photo, find the cube, ready pose, policy, swing clear, photo, judge. Observation and
action step are the training env's own functions, so the policy sees the same numbers in both
worlds. Everything measured comes from the encoders and the camera.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from robot_manipulator.rig.arm import GRIP_CLOSED, GRIP_OPEN, HZ, RigAbort
from robot_manipulator.sim.envs import cube_place as cp
from robot_manipulator.vision.cube import find_cubes
from robot_manipulator.vision.workspace import WorkspaceCamera

TRACK_ERR = 0.25  # rad, an arm joint this far behind its command ...
TRACK_S = 0.6  # ... for this long means it is pushing on something
EDGE = 0.01  # m, the camera may put a cube at the edge of the trained area slightly outside


@dataclass
class Attempt:
    result: str = ""
    cube: list = field(default_factory=list)  # x, y, yaw, outline match
    place: list = field(default_factory=list)
    after: list = field(default_factory=list)  # where the camera saw the cube afterwards
    err_mm: float | None = None
    policy_s: float = 0.0
    trace: dict = field(default_factory=lambda: {k: [] for k in ("obs", "action", "cmd", "q")})


def refuse(cube: np.ndarray, place: np.ndarray) -> str | None:
    """Why this command is outside what the policy was trained on, or None."""
    for name, p in (("cube", cube), ("destination", place)):
        lo = np.array([cp.AREA_X[0], cp.AREA_Y[0]]) - EDGE
        hi = np.array([cp.AREA_X[1], cp.AREA_Y[1]]) + EDGE
        if not (np.all(p >= lo) and np.all(p <= hi)):
            return f"{name}_outside_area"
    return "too_close" if np.linalg.norm(cube - place) < cp.MIN_MOVE - EDGE else None


def locate(photo: Callable[[], np.ndarray], cam: WorkspaceCamera):
    """The one cube in the photo; None if there is none or more than one."""
    found = find_cubes(photo(), cam, cp.SIDE, cp.TABLE_Z)
    return found[0] if len(found) == 1 else None


def attempt(
    arm,
    policy: Callable[[np.ndarray], np.ndarray],
    photo: Callable[[], np.ndarray],
    place,
    cam: WorkspaceCamera | None = None,
    speed: float = 1.0,
) -> Attempt:
    """``photo``: BGR workspace frame. ``speed`` < 1 stretches every policy step in time and lowers
    the joint cap with it, for first runs; the path stays the same."""
    if not 0.1 <= speed <= 1.0:
        raise ValueError("speed must be in [0.1, 1]")
    cam, place, a = cam or WorkspaceCamera.from_config(), np.asarray(place, float), Attempt()
    a.place = place.round(4).tolist()
    arm.step_max = cp.MAX_VEL * speed / HZ
    slow = 1 / speed
    arm.home()
    arm.grip(GRIP_CLOSED, wait_s=slow)
    arm.observe()
    fix = locate(photo, cam)
    if fix is None:
        a.result = "no_single_cube"
        return a
    a.cube = [*fix.xy.round(4).tolist(), round(fix.yaw, 3), round(fix.iou, 3)]
    a.result = refuse(fix.xy, place) or ""
    if a.result:
        return a
    arm.leave_observe()
    ready = cp.joint_target(arm.ik, cp.READY, 0.0, GRIP_OPEN, arm.cmd)
    arm.move_joints(ready, settle_tol=0.06, timeout=15 * slow)

    z = cp.TABLE_Z + cp.GRASP_H
    cube3, place3 = np.r_[fix.xy, z], np.r_[place, z]
    tip_cmd, d_roll, grip, last = cp.READY.copy(), 0.0, GRIP_OPEN, np.zeros(5)
    behind, done, sense = 0, 0, cp.GripSense(arm.q[5])
    a.result = "timeout"
    for k in range(cp.EP_STEPS):
        obs = cp.build_obs(
            arm.tip(),
            tip_cmd,
            cube3,
            place3,
            fix.yaw,
            arm.cmd[0],
            d_roll,
            sense.update(arm.q[5], grip),
            grip,
            last,
        )
        act = np.clip(policy(obs), -1, 1)
        tip_cmd, d_roll, grip, q_t = cp.advance(arm.ik, tip_cmd, d_roll, grip, act, arm.cmd)
        last = act
        for key, v in (("obs", obs), ("action", act), ("cmd", q_t), ("q", arm.q)):
            a.trace[key].append(np.asarray(v, np.float32))
        for _ in range(round(cp.TICKS * slow)):
            arm.step(q_t)
            late = np.max(np.abs(arm.q[:5] - arm.cmd[:5])) > TRACK_ERR
            behind = behind + 1 if late else 0
            if behind > TRACK_S * HZ:
                raise RigAbort("arm far behind its command: pushing on something")
        a.policy_s = (k + 1) / cp.POLICY_HZ * slow
        at_place = np.linalg.norm(arm.tip()[:2] - place) < 0.05
        clear = arm.q[5] < -0.9 and arm.tip()[2] - cp.TABLE_Z > 0.05
        done = done + 1 if sense.held and at_place and clear else 0
        if done >= 2:
            a.result = "released"
            break
    arm.grip(GRIP_OPEN, wait_s=0.8 * slow)
    up = arm.tip(arm.cmd)
    q_up = cp.joint_target(arm.ik, np.r_[up[:2], cp.READY[2]], d_roll, GRIP_OPEN, arm.cmd)
    if q_up is not None:
        arm.move_joints(q_up, settle_tol=0.06, timeout=15 * slow)
    arm.home()
    arm.observe()
    seen = locate(photo, cam)
    if seen is not None:
        a.after = seen.xy.round(4).tolist()
        a.err_mm = round(1000 * float(np.linalg.norm(seen.xy - place)), 1)
        moved = np.linalg.norm(seen.xy - fix.xy) > 0.02
        near = a.err_mm < 1000 * cp.PLACE_OK
        a.result = "success" if near else "misplaced" if moved else "not_moved"
    else:
        a.result += "_cube_not_seen"
    return a


def twin_attempt(policy, seed: int = 0, twin: str = "train", speed: float = 1.0, film=None):
    """The same attempt, photo included, on the simulated arm. Returns (Attempt, true error mm)."""
    from robot_manipulator.rig.arm import RigArm
    from robot_manipulator.sim.train_cube import make_env

    env, cam = make_env(twin, seed), WorkspaceCamera.from_config()
    env.reset(seed=seed)
    shift = env.dr.bias_xy or (0, 0)

    class Biased(WorkspaceCamera):  # the twin's camera-to-arm error, applied to the camera pose
        pass

    if env.dr.enabled:
        cam = Biased(cam.K, cam.dist, cam.size, cam.pos + np.r_[shift, 0], cam.R)
    true_cam = WorkspaceCamera.from_config()
    if film is not None:
        film(env)
    arm = RigArm(live=False, backend=env.be)
    # the destination is a point in the image, so it carries the same camera error as the cube
    place = cam.pixel_to_plane(true_cam.project([[*env.place, cp.TABLE_Z]]), cp.TABLE_Z)[0, :2]
    a = attempt(arm, policy, lambda: env.photo(true_cam)[:, :, ::-1].copy(), place, cam, speed)
    return a, 1000 * float(np.linalg.norm(env.cube()[:2] - env.place))
