"""Robot backends behind one protocol: fake (tests), MuJoCo sim, and LeRobot (real arm).

Every backend speaks radians in CMD order (`CMD_JOINTS`). `read()` returns
`{"t", "q"[6], "dq"[6]}`, and `command(q_target)` takes the same layout. Only
`LeRobotBackend` converts units, through `JointMap` in `harness/units.py`.

MuJoCo and LeRobot are imported lazily, so the fake backend and the unit tests
run without either. `LeRobotBackend` never talks to hardware when a `robot` object
is injected, which is how the tests exercise it.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from robot_manipulator.core.policy_iface import Obs
from robot_manipulator.exec.scheduler import WallClock
from robot_manipulator.harness.clock import Clock
from robot_manipulator.harness.units import CMD_JOINTS, JointMap
from robot_manipulator.profile import ACTIVE

if TYPE_CHECKING:
    from pathlib import Path

    from robot_manipulator.sim.randomize import DRConfig

log = logging.getLogger(__name__)
N = len(CMD_JOINTS)


@runtime_checkable
class RobotBackend(Protocol):
    joint_names: tuple[str, ...]

    def read(self) -> Obs: ...

    def command(self, q_target: np.ndarray) -> None: ...

    def close(self) -> None: ...


def _check_q(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    if q.shape != (N,):
        raise ValueError(f"expected {N} joint targets, got shape {q.shape}")
    if not np.all(np.isfinite(q)):  # e.g. a failed IK (None) turned into NaN upstream
        raise ValueError(f"non-finite joint target {q}")
    return q


class FakeBackend:
    """First-order lag toward each command: q += alpha * (target - q).

    Time comes from the injected clock, so tests can drive it with a SimClock.
    `dq` is a finite difference between consecutive reads.
    """

    joint_names = CMD_JOINTS

    def __init__(
        self,
        q0: np.ndarray | None = None,
        alpha: float = 0.3,
        clock: Clock | None = None,
    ) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.clock = clock or WallClock()
        self.q = np.zeros(N) if q0 is None else _check_q(q0).copy()
        self._last_t = self.clock.now()
        self._last_q = self.q.copy()

    def read(self) -> Obs:
        t = self.clock.now()
        dt = t - self._last_t
        dq = (self.q - self._last_q) / dt if dt > 0 else np.zeros(N)
        self._last_t, self._last_q = t, self.q.copy()
        return {"t": t, "q": self.q.copy(), "dq": dq}

    def command(self, q_target: np.ndarray) -> None:
        target = _check_q(q_target)
        self.q = self.q + self.alpha * (target - self.q)

    def close(self) -> None:
        pass


class SimBackend:
    """MuJoCo SO101 with position servos. `command` steps physics to the next control tick.

    `hz` is the control rate. Each `command` runs `round(1 / (hz * timestep))` physics
    substeps. `t` is simulated time.
    """

    joint_names = CMD_JOINTS

    def __init__(
        self,
        model: Any = None,
        hz: float = 50.0,
        viewer: bool = False,
        randomizer: Callable[[Any], None] | None = None,
        dr: DRConfig | None = None,
        seed: int = 0,
        actuator_fit: str | Path | None = None,
        play_deg: float | Sequence[float] = 0.0,
        quant_deg: float = 0.0,
    ) -> None:
        """``actuator_fit``: a `sim.gap.fit` yaml applied to the model (DR then centres on it).
        Its per-joint command delays add to the DR action delay.

        ``play_deg``: half-width of a play operator per arm joint (CMD order, or one value for all):
        the servo output follows the command only once it is more than b away, then trails it by b
        - the STS3215's approach-dependent stop (I = 0 + friction), ~1 deg on lift/elbow here.
        ``quant_deg``: measured joints rounded to this step (STS3215 encoder: 0.088 deg)."""
        import mujoco

        from robot_manipulator.sim import model as sim_model
        from robot_manipulator.sim.randomize import DRConfig, NominalParams

        self._mj = mujoco
        self._sm = sim_model
        self.model = model if model is not None else sim_model.load_model()
        self._joint_delay = np.zeros(N, dtype=int)
        if actuator_fit is not None:
            delays = sim_model.apply_actuator_fit(self.model, actuator_fit)
            for j, name in enumerate(sim_model.JOINTS):
                self._joint_delay[j] = int(delays.get(name, 0))
        self.data = mujoco.MjData(self.model)
        self.hz = hz
        self.n_substeps = max(1, round(1.0 / (hz * self.model.opt.timestep)))
        self.randomizer = randomizer
        self.dr = dr if dr is not None else DRConfig(enabled=False)
        self.rng = np.random.default_rng(seed)
        self._nominal = NominalParams.snapshot(self.model)
        self._gripper_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self._qpos = sim_model.joint_qpos_adr(self.model)
        self._dof = sim_model.joint_dof_adr(self.model)
        self._act = sim_model.actuator_ids(self.model)
        self._site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, sim_model.EE_SITE)
        self._delay = 0
        self._bias = np.zeros(N - 1)
        self._pending: deque[np.ndarray] = deque()
        self._play = np.zeros(N)
        self._play[: N - 1] = np.radians(np.broadcast_to(np.asarray(play_deg, float), (N - 1,)))
        self._quant = np.radians(quant_deg)
        self._engaged = np.zeros(N)
        # called with (model, data) after every physics substep (e.g. the sim MIDI emitter)
        self.substep_hook: Callable[[Any, Any], None] | None = None
        self._viewer = None
        if viewer:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.reset()

    def reset(self, q0: np.ndarray | None = None) -> None:
        """Reset to q0 (default zeros) and hold it there. Re-draw DR when it is enabled.

        The DR draws, action delay, and sensor bias match the training env (`sim/envs/reach.py`).
        """
        from robot_manipulator.sim.randomize import apply_dr

        if self.randomizer is not None:
            self.randomizer(self.model)
        apply_dr(self.model, self._nominal, self.dr, self.rng, self._gripper_body)
        if self.dr.enabled:
            self._delay = int(self.rng.choice(self.dr.action_delay_steps))
            self._bias = self.rng.uniform(-self.dr.joint_bias, self.dr.joint_bias, N - 1)
        else:
            self._delay = 0
            self._bias = np.zeros(N - 1)
        self._mj.mj_setConst(self.model, self.data)
        self._mj.mj_resetData(self.model, self.data)
        q = np.zeros(N) if q0 is None else _check_q(q0)
        self.data.qpos[self._qpos] = q
        self.data.ctrl[self._act] = q
        self._mj.mj_forward(self.model, self.data)
        # the command pipeline starts holding q, like a policy that has not moved yet
        self._delays = self._delay + self._joint_delay
        self._pending = deque(q.copy() for _ in range(self._delays.max() + 1))
        self._engaged = q.copy()

    def read(self) -> Obs:
        """Measured state: with DR on, q has a per-episode bias and noise, and dq has noise.

        `q_true`/`dq_true` are the simulator's state. `ee_true` is the end-effector position used
        to score success, matching the training env's `info["success"]`.
        """
        q_true = self.data.qpos[self._qpos].copy()
        dq_true = self.data.qvel[self._dof].copy()
        q, dq = q_true.copy(), dq_true.copy()
        if self._quant > 0:
            q = np.round(q / self._quant) * self._quant
        if self.dr.enabled:
            q[: N - 1] += self._bias + self.rng.normal(0.0, self.dr.obs_noise_q, N - 1)
            dq[: N - 1] += self.rng.normal(0.0, self.dr.obs_noise_dq, N - 1)
        return {
            "t": float(self.data.time),
            "q": q,
            "dq": dq,
            "q_true": q_true,
            "dq_true": dq_true,
            "ee_true": self.ee_pos(),
        }

    def command(self, q_target: np.ndarray) -> None:
        """Send the joint command. With an action delay of d, the command reaches the servos d ticks
        later. Delaying the commanded position matches delaying the policy action, since the
        policy integrates its own command."""
        q = _check_q(q_target)
        if self._delays.any():
            self._pending.append(q)
            self._pending.popleft()
            # joint j gets the command sent d_j ticks ago
            q = np.array([self._pending[-1 - d][j] for j, d in enumerate(self._delays)])
        if self._play.any():  # play operator: output trails the command by up to b per joint
            self._engaged = np.clip(self._engaged, q - self._play, q + self._play)
            q = self._engaged.copy()
        self.data.ctrl[self._act] = q
        for _ in range(self.n_substeps):
            self._mj.mj_step(self.model, self.data)
            if self.substep_hook is not None:
                self.substep_hook(self.model, self.data)
        if self._viewer is not None:
            self._viewer.sync()

    def ee_pos(self) -> np.ndarray:
        # site_xpos lags qpos by one substep after mj_step, so recompute it from the current state
        self._mj.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self._site].copy()

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None


def _connect(
    port: str,
    robot_id: str,
    live: bool,
    pid: dict[str, tuple[int, int, int]] | None = None,
    accel: int | None = None,
):
    """Open the follower. Dry run: bus only, read-only (no register writes, torque untouched).
    Live: staged torque enable with Goal = Present and per-joint P gains (hw.follower)."""
    from lerobot.robots.so_follower import SOFollower

    from robot_manipulator.arm import build_follower_config

    if live:
        from robot_manipulator.hw.follower import connect_follower

        robot, _ = connect_follower(port, robot_id, pid=pid or {}, accel=accel)
        return robot
    robot = SOFollower(build_follower_config(port=port, robot_id=robot_id, cameras=False))
    robot.bus.connect()
    if not robot.bus.is_calibrated:
        robot.bus.disconnect(disable_torque=False)
        raise RuntimeError(f"follower calibration mismatch for id {robot_id!r}")
    return robot


TRAVEL_MARGIN_DEG = 1.0


def travel_limits_deg(robot: Any) -> dict[str, float]:
    """Half of each body joint's calibrated travel in LeRobot degrees (degree zero is the middle
    of the calibrated range, so the travel is +-half). Empty if the robot has no calibration
    (test doubles)."""
    cal = getattr(robot, "calibration", None) or {}
    out = {}
    for name, c in cal.items():
        lo, hi = getattr(c, "range_min", None), getattr(c, "range_max", None)
        if name != "gripper" and lo is not None and hi is not None:
            out[name] = (hi - lo) / 2 * 360 / 4095
    return out


def clip_to_travel(vals: dict[str, float], travel: dict[str, float]) -> dict[str, float]:
    """Last-line guard: never command a body joint past its calibrated travel (minus a margin),
    whatever the joint map offsets or the sim limits say. The sim command box is the MJCF range;
    with encoder offsets in config/sim2real.yaml it can map up to a few degrees past a stop."""
    out = dict(vals)
    for name, half in travel.items():
        key = f"{name}.pos"
        if key in out:
            lim = half - TRAVEL_MARGIN_DEG
            clipped = float(np.clip(out[key], -lim, lim))
            if clipped != out[key]:
                log.debug(
                    "clipped %s %.1f -> %.1f deg (calibrated travel)", name, out[key], clipped
                )
            out[key] = clipped
    return out


class LeRobotBackend:
    """Real SO101 follower through LeRobot. Refuses live commands until the joint map is calibrated.

    With `dry_run=True` (the default), `command` only records what it would send, in
    `self.last_command` and the debug log. `read` still queries the arm. Pass `robot=` to
    inject an object with `get_observation`, `send_action` and `disconnect`. Tests use this,
    so they never open a serial port.
    """

    joint_names = CMD_JOINTS

    def __init__(
        self,
        port: str,
        joint_map: JointMap,
        robot_id: str | None = None,
        dry_run: bool = True,
        robot: Any = None,
        pid: dict[str, tuple[int, int, int]] | None = None,
        accel: int | None = None,
    ) -> None:
        """``pid`` / ``accel``: servo registers written on a live connect (gain sweep); a dry run
        never writes registers."""
        if not dry_run and not joint_map.calibrated:
            raise RuntimeError(
                "refusing live LeRobot backend: config/sim2real.yaml has calibrated: false "
                "(complete hardware ticket H2 first, or run with dry_run=True)"
            )
        self.joint_map = joint_map
        self.dry_run = dry_run
        self.last_command: dict[str, float] | None = None
        self._owns_hw = robot is None  # real hardware opened here (vs an injected test double)
        robot_id = robot_id or ACTIVE.robot_id
        self._robot = (
            robot
            if robot is not None
            else _connect(port, robot_id, live=not dry_run, pid=pid, accel=accel)
        )
        self._last_t: float | None = None
        self._last_q: np.ndarray | None = None
        self._travel_deg = travel_limits_deg(self._robot)
        self.telemetry = None
        if self._owns_hw:
            from robot_manipulator.hw.telemetry import TelemetryLogger

            self.telemetry = TelemetryLogger(
                "harness_live" if not dry_run else "harness_dry",
                robot_id,
                joint_map=joint_map,
                calibration_path=getattr(self._robot, "calibration_fpath", None),
            )

    def read(self) -> Obs:
        import time

        obs = self._robot.get_observation()
        q = self.joint_map.lerobot_to_sim(obs)
        if self.telemetry is not None:
            self.telemetry.record(obs, self.last_command, bus=self._robot.bus)
        t = time.monotonic()
        dq = np.zeros(N)
        if self._last_t is not None and t > self._last_t:
            dq = (q - self._last_q) / (t - self._last_t)
        self._last_t, self._last_q = t, q
        return {"t": t, "q": q, "dq": dq}

    def command(self, q_target: np.ndarray) -> None:
        vals = clip_to_travel(self.joint_map.sim_to_lerobot(_check_q(q_target)), self._travel_deg)
        self.last_command = vals
        if self.dry_run:
            log.debug("dry-run: would send %s", vals)
            return
        self._robot.send_action(vals)

    def close(self) -> None:
        """Real hardware: live runs park at REST_ARM (gripper left as is) and release torque joint
        by joint; dry runs just close the port. Never a bare disconnect, which drops the arm."""
        if not self._owns_hw:
            disconnect = getattr(self._robot, "disconnect", None)
            if disconnect is not None:
                disconnect()
            return
        try:
            if not self.dry_run:
                from robot_manipulator.hw.follower import (
                    REST_ARM,
                    bus_pos,
                    home_lerobot,
                    park_and_release,
                )

                here = bus_pos(self._robot)

                def log_tick(cmd: np.ndarray) -> None:
                    if self.telemetry is not None:
                        self.telemetry.record(
                            bus_pos(self._robot), cmd, bus=self._robot.bus, event="park"
                        )

                park_and_release(
                    self._robot,
                    np.r_[REST_ARM, here[-1]],
                    speed=30.0,
                    hz=50.0,
                    via=home_lerobot(self.joint_map),
                    on_tick=log_tick,
                )
        finally:
            self._robot.bus.disconnect(disable_torque=False)
            if self.telemetry is not None:
                path = self.telemetry.save()
                if path is not None:
                    log.info("telemetry -> %s", path)
