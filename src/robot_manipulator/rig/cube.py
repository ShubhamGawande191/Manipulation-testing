"""One "pick the cube, place it there" command on a `RigArm`: the real follower or the twin.

Swing clear, photo, find the cube, ready pose, policy, swing clear, photo, judge. If the last photo
says it failed and tries are left, aim again by a rule from `rig/retry.py`. An abort (`RigAbort`)
ends the command: a person looks first. Observation and
action step are the training env's own functions, so the policy sees the same numbers in both
worlds. Everything measured comes from the encoders and the camera.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from robot_manipulator.rig import retry as rt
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
    outcome: str = ""  # what stopped the policy, see `rig/retry.py`
    aim_mm: list = field(default_factory=list)  # correction added to what the camera saw
    trace: dict = field(default_factory=lambda: {k: [] for k in ("obs", "action", "cmd", "q")})


def refuse(cube: np.ndarray, place: np.ndarray, again: bool = False) -> str | None:
    """Why this command is outside what the policy was trained on, or None. ``again``: a retry may
    start close to the destination."""
    for name, p in (("cube", cube), ("destination", place)):
        lo = np.array([cp.AREA_X[0], cp.AREA_Y[0]]) - EDGE
        hi = np.array([cp.AREA_X[1], cp.AREA_Y[1]]) + EDGE
        if not (np.all(p >= lo) and np.all(p <= hi)):
            return f"{name}_outside_area"
    if again:
        return None
    return "too_close" if np.linalg.norm(cube - place) < cp.MIN_MOVE - EDGE else None


def locate(photo: Callable[[], np.ndarray], cam: WorkspaceCamera):
    """The one cube in the photo; None if there is none or more than one."""
    found = find_cubes(photo(), cam, cp.SIDE, cp.TABLE_Z)
    return found[0] if len(found) == 1 else None


def attempt(arm, policy, photo, place, cam=None, speed: float = 1.0) -> Attempt:
    """One try, see `attempts`."""
    return attempts(arm, policy, photo, place, cam, speed)[0]


def attempts(
    arm,
    policy: Callable[[np.ndarray], np.ndarray],
    photo: Callable[[], np.ndarray],
    place,
    cam: WorkspaceCamera | None = None,
    speed: float = 1.0,
    tries: int = 1,
    rule: Callable[[list[rt.Try]], rt.Aim | None] = rt.searching,
    report: Callable[[Attempt], None] = lambda a: None,
) -> list[Attempt]:
    """Try until the photo shows the cube at ``place``, ``tries`` are used up or something is odd.

    ``photo``: BGR workspace frame. ``speed`` < 1 stretches every policy step in time and lowers
    the joint cap with it, for first runs; the path stays the same. ``report`` gets every finished
    try, so that a later abort loses nothing."""
    if not 0.1 <= speed <= 1.0:
        raise ValueError("speed must be in [0.1, 1]")
    cam, place = cam or WorkspaceCamera.from_config(), np.asarray(place, float)
    arm.step_max = cp.MAX_VEL * speed / HZ
    arm.home()
    arm.grip(GRIP_CLOSED, wait_s=1 / speed)
    arm.observe()
    fix, done, history = locate(photo, cam), [], []
    if fix is None:
        return [Attempt("no_single_cube", place=place.round(4).tolist())]
    for _ in range(tries):
        a = Attempt(place=place.round(4).tolist())
        a.cube = [*fix.xy.round(4).tolist(), round(fix.yaw, 3), round(fix.iou, 3)]
        aim = rule(history)
        a.aim_mm = (1000 * aim.cube).round(1).tolist()
        a.result = refuse(fix.xy + aim.cube, place + aim.place, bool(history)) or ""
        done.append(a)
        if a.result:
            break
        arm.leave_observe()
        jaw, lag = _reach(arm, policy, fix, place, aim, speed, a)
        arm.home()
        arm.observe()
        seen = locate(photo, cam)
        if seen is None:
            a.result += "_cube_not_seen"
            report(a)
            break
        a.after = seen.xy.round(4).tolist()
        a.err_mm = round(1000 * float(np.linalg.norm(seen.xy - place)), 1)
        moved = np.linalg.norm(seen.xy - fix.xy) > 0.02
        near = a.err_mm < 1000 * cp.PLACE_OK
        a.result = "success" if near else "misplaced" if moved else "not_moved"
        report(a)
        history.append(rt.Try(aim, a.outcome, fix.xy, place, seen.xy, jaw, lag))
        if near:
            break
        fix = seen
    return done


def _reach(arm, policy, fix, place, aim: rt.Aim, speed: float, a: Attempt):
    """Ready pose, policy, open and up. Fills ``a``; returns the closing direction of the jaws and
    how far the tip was from its command at the end."""
    slow = 1 / speed
    roll0 = cp.ROLL0 + (np.pi / 2 if aim.turn else 0.0)
    ready = cp.joint_target(arm.ik, cp.READY, 0.0, GRIP_OPEN, arm.cmd, roll0)
    arm.move_joints(ready, settle_tol=0.06, timeout=15 * slow)

    z = cp.TABLE_Z + cp.GRASP_H
    cube3, place3 = np.r_[fix.xy + aim.cube, z], np.r_[place + aim.place, z]
    tip_cmd, d_roll, grip, last = cp.READY.copy(), 0.0, GRIP_OPEN, np.zeros(5)
    behind, up, sense, jaw = 0, 0, cp.GripSense(arm.q[5]), None
    a.result, a.outcome = "timeout", rt.BLOCKED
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
        if jaw is None and (sense.holding or sense.shut):
            jaw = roll0 + d_roll - arm.cmd[0] + cp.JAW0
        if sense.shut:  # closed on nothing: go and look instead of carrying air
            a.outcome = rt.DROPPED if sense.held else rt.EMPTY
            a.result = a.outcome
            break
        act = np.clip(policy(obs), -1, 1)
        tip_cmd, d_roll, grip, q_t = cp.advance(arm.ik, tip_cmd, d_roll, grip, act, arm.cmd, roll0)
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
        clear = arm.q[5] < -0.9 and arm.tip()[2] - cp.TABLE_Z > 0.05
        up = up + 1 if sense.held and clear else 0
        if up >= 2:
            a.result = "released"
            break
    if sense.held and a.outcome == rt.BLOCKED:
        a.outcome = rt.PLACED
    if jaw is None:
        jaw = roll0 + d_roll - arm.cmd[0] + cp.JAW0
    lag = arm.tip() - tip_cmd
    arm.grip(GRIP_OPEN, wait_s=0.8 * slow)
    tip = arm.tip(arm.cmd)
    q_up = cp.joint_target(arm.ik, np.r_[tip[:2], cp.READY[2]], d_roll, GRIP_OPEN, arm.cmd, roll0)
    if q_up is not None:
        arm.move_joints(q_up, settle_tol=0.06, timeout=15 * slow)
    return float(jaw), lag


def twin_attempt(policy, seed: int = 0, twin: str = "train", speed: float = 1.0, film=None):
    """One try on the simulated arm, photo included. Returns (Attempt, true error mm)."""
    done, err = twin_attempts(policy, seed, twin, speed, film)
    return done[0], err


def twin_attempts(
    policy, seed=0, twin="train", speed=1.0, film=None, tries=1, rule=rt.searching, bias=None
):
    """The same command, photos included, on the simulated arm. ``bias``: camera offset in m.
    Returns (tries, true error mm)."""
    from robot_manipulator.rig.arm import RigArm
    from robot_manipulator.sim.train_cube import make_env

    env, cam = make_env(twin, seed), WorkspaceCamera.from_config()
    if bias is not None:
        env.dr = replace(env.dr, bias_xy=tuple(bias))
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
    done = attempts(
        arm,
        policy,
        lambda: env.photo(true_cam)[:, :, ::-1].copy(),
        place,
        cam,
        speed,
        tries,
        rule,
    )
    return done, 1000 * float(np.linalg.norm(env.cube()[:2] - env.place))
