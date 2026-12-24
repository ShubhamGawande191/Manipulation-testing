"""Real-arm motion for the auto-reset rig: capped joint / Cartesian moves, contact by encoder stall,
and guards that stop the run (servo temperature, voltage, sustained load) so it can run unattended.

Everything here is radians in CMD order (the harness convention); `LeRobotBackend` converts at the
boundary. Cartesian targets are the closed fingertip (``AnalyticIK``), pitch pi/2 = pointing down.

Contact without a force sensor: while descending, the commanded fingertip keeps going down and the
encoder fingertip (FK of the measured joints) stops. Same stall rule as the insertion study
(`sim/insertion.py`): the command fell >= STALL_CMD_M within STALL_WINDOW_S while the measured tip
moved < STALL_MEAS_M.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from robot_manipulator.core.safety import MotionBudget
from robot_manipulator.harness.units import JointMap
from robot_manipulator.profile import ACTIVE

HZ = 50.0
GRIP_OPEN = -1.833  # rad, PincOpen fully open (config/sim2real.yaml sim_open)
GRIP_CLOSED = 0.0
STALL_WINDOW_S = 0.4  # at 15 mm/s the command falls 6 mm per window
STALL_CMD_M = 0.004
STALL_MEAS_M = 0.001
TEMP_MAX_C = 55.0
VOLT_MIN_V = 10.8
LOAD_MAX = 900.0  # permille of max torque, sustained for LOAD_HOLD_S
LOAD_HOLD_S = 1.5
GUARD_EVERY = 10  # ticks between register reads (each costs a few ms of bus time)
GUARD_PERSIST = 3  # consecutive out-of-range reads before a temperature/voltage abort
# Observation pose: the arm swung to the right of the cylinder, out of the overhead camera's view of
# the tray and the cylinder (at HOME / rest the gripper sits over the tray). The swing is done with
# the wrist raised (WRIST_UP) so nothing passes lower than ~0.25 m over the cylinder rim.
OBS_PAN = 1.5
WRIST_UP = -0.8
REST_TIP_Z = 0.0  # m; closed-fingertip FK at rest is ~-0.027 (table level), HOME is ~+0.16


def rate_limit(cmd, target, lo, hi, step_max: float) -> np.ndarray:
    """One control tick from ``cmd`` toward ``target``: inside the joint limits, arm joints move
    at most ``step_max`` rad, the gripper 4x that. Shared by the real arm and the twin's envs."""
    target = np.clip(np.asarray(target, float), lo, hi)
    d = np.clip(target - cmd, -step_max, step_max)
    d[5] = np.clip(target[5] - cmd[5], -4 * step_max, 4 * step_max)
    return cmd + d


class RigAbort(RuntimeError):
    """A guard tripped: the caller must park the arm (close the RigArm)."""


@dataclass
class MoveResult:
    reason: str  # "arrived" | "contact" | "timeout" | "ik"
    tip: np.ndarray  # measured fingertip at the end (m)
    cmd_tip: np.ndarray  # commanded fingertip at the end (m)
    q: np.ndarray
    log: list = field(default_factory=list)


class RigArm:
    def __init__(self, live: bool = True, max_vel: float = 0.5, robot=None, backend=None) -> None:
        """``backend``: run on this backend instead of the real follower (e.g. a `SimBackend`
        on the rig twin): no wall-clock pacing, no servo-register guards."""
        from robot_manipulator.harness.backend import LeRobotBackend
        from robot_manipulator.ik.analytic import AnalyticIK
        from robot_manipulator.sim.model import JOINTS, joint_ranges

        self.jm = JointMap.from_yaml(ACTIVE.joint_map)
        if backend is None:
            backend = LeRobotBackend(ACTIVE.port, self.jm, dry_run=not live, robot=robot)
            self.realtime = True
        else:
            self.realtime = False
        self.be = backend
        self.live = live
        self.ik = AnalyticIK()
        self.fk = self.ik.fk
        lo, hi = joint_ranges(self.fk.m, JOINTS)
        self.lo, self.hi = lo + 0.05, hi - 0.05
        self.step_max = max_vel / HZ
        self.q = self.be.read()["q"]
        self.cmd = self.q.copy()
        self._tick = 0
        self._next = time.monotonic()
        self._budget = MotionBudget(1 / HZ)
        self._load_since: float | None = None
        self._bad = 0
        self.extras: dict | None = None

    # ---------------------------------------------------------------- low level
    def now(self) -> float:
        """Seconds: wall clock on the real arm, control ticks / HZ on a simulated backend."""
        return time.monotonic() if self.realtime else self._tick / HZ

    def tip(self, q: np.ndarray | None = None) -> np.ndarray:
        return self.fk.tip(self.q if q is None else q)

    def _guards(self) -> None:
        from robot_manipulator.hw.telemetry import read_extras

        bus = getattr(getattr(self.be, "_robot", None), "bus", None)
        if bus is None:
            return
        e = read_extras(bus)
        self.extras = e
        # a single corrupted register read (seen: wrist_flex 118 C between two 26 C reads) must not
        # stop a run: temperature / voltage have to stay out of range for GUARD_PERSIST reads
        bad = np.max(e["temp_c"]) > TEMP_MAX_C or np.min(e["voltage_v"]) < VOLT_MIN_V
        self._bad = self._bad + 1 if bad else 0
        if self._bad >= GUARD_PERSIST:
            t, v = e["temp_c"].tolist(), e["voltage_v"].tolist()
            raise RigAbort(f"servo temperature {t} C / supply {v} V")
        if np.max(np.abs(e["load"][:5])) > LOAD_MAX:
            now = time.monotonic()
            self._load_since = self._load_since or now
            if now - self._load_since > LOAD_HOLD_S:
                raise RigAbort(f"sustained load {e['load'].tolist()} permille")
        else:
            self._load_since = None

    def step(self, target: np.ndarray) -> np.ndarray:
        """One 50 Hz tick toward ``target`` (velocity-capped, inside the joint limits)."""
        # late ticks run back to back on the real arm: keep the speed cap per second
        ticks = self._budget.take() * HZ if self.realtime else 1.0
        self.cmd = rate_limit(self.cmd, target, self.lo, self.hi, self.step_max * ticks)
        self.be.command(self.cmd)
        if self.realtime:
            self._next = max(self._next + 1 / HZ, time.monotonic() - 0.1)
            time.sleep(max(0.0, self._next - time.monotonic()))
        self.q = self.be.read()["q"]
        self._tick += 1
        if self._tick % GUARD_EVERY == 0:
            self._guards()
        return self.q

    # ---------------------------------------------------------------- moves
    def move_joints(self, target, settle_tol: float = 0.02, timeout: float = 15.0) -> MoveResult:
        if target is None or not np.all(np.isfinite(target)):
            raise ValueError(f"move_joints: no valid target ({target}); IK failed upstream?")
        target = np.clip(np.asarray(target, float), self.lo, self.hi)
        t_end = self.now() + timeout
        while self.now() < t_end:
            self.step(target)
            near = np.max(np.abs(self.q[:5] - target[:5])) < settle_tol
            if np.allclose(self.cmd, target) and near:
                return MoveResult("arrived", self.tip(), self.tip(self.cmd), self.q.copy())
        reason = "arrived" if np.allclose(self.cmd, target) else "timeout"
        return MoveResult(reason, self.tip(), self.tip(self.cmd), self.q.copy())

    def solve(self, p, pitch: float = np.pi / 2, roll: float = -np.pi / 2, grip=None):
        q = self.ik.solve(np.asarray(p, float), pitch, roll, seed=self.cmd, margin=0.05)
        if q is not None:
            q[5] = self.cmd[5] if grip is None else grip
        return q

    def move_tip(
        self,
        p,
        pitch: float = np.pi / 2,
        roll: float = -np.pi / 2,
        speed: float = 0.05,
        grip=None,
        contact: bool = False,
        settle_s: float = 0.6,
        max_lag_growth: float | None = None,
    ) -> MoveResult:
        """Straight-line fingertip move (IK each tick) at ``speed`` m/s. With ``contact``, stop
        at the first encoder stall (returns reason "contact", command held where it was). With
        ``max_lag_growth`` (m), stop with reason "drag" when the measured tip falls that much
        further behind the command than at the start: the gripper is pulling on something
        anchored (free motion adds ~2 mm, contact 5-8 mm; rig probe 2026-11-01)."""
        start = self.tip(self.cmd)
        goal = np.asarray(p, float)
        n = max(1, int(np.ceil(np.linalg.norm(goal - start) / (speed / HZ))))
        hist: deque = deque(maxlen=int(STALL_WINDOW_S * HZ))
        log = []
        lag0 = float(np.linalg.norm(self.tip() - start))
        for k in range(1, n + 1):
            pk = start + (goal - start) * k / n
            q = self.solve(pk, pitch, roll, grip)
            if q is None:
                return MoveResult("ik", self.tip(), self.tip(self.cmd), self.q.copy(), log)
            for _ in range(50):  # the joint cap may need extra ticks for this waypoint
                self.step(q)
                if np.allclose(self.cmd, np.clip(q, self.lo, self.hi)):
                    break
            tip, ctip = self.tip(), self.tip(self.cmd)
            log.append((self.now(), *ctip, *tip))
            hist.append((ctip[2], tip[2]))
            if max_lag_growth is not None and np.linalg.norm(ctip - tip) - lag0 > max_lag_growth:
                return MoveResult("drag", tip, ctip, self.q.copy(), log)
            if contact and len(hist) == hist.maxlen:
                if hist[0][0] - ctip[2] >= STALL_CMD_M and hist[0][1] - tip[2] < STALL_MEAS_M:
                    return MoveResult("contact", tip, ctip, self.q.copy(), log)
        t_end = self.now() + settle_s
        while self.now() < t_end:
            self.step(self.cmd)
        return MoveResult("arrived", self.tip(), self.tip(self.cmd), self.q.copy(), log)

    def grip(self, value: float, wait_s: float = 0.8) -> float:
        """Drive the gripper to ``value`` (rad) and wait; returns the measured gripper angle."""
        target = self.cmd.copy()
        target[5] = value
        t_end = self.now() + wait_s
        while self.now() < t_end:
            self.step(target)
        return float(self.q[5])

    def home(self) -> MoveResult:
        """Glide to HOME. From rest the closed fingertip sits at table height; an *open* gripper
        then catches the table/tray lip as the wrist pitches up (2026-11-14: wrist_flex stalled 25
        deg short at 3.7 A, the bus sagged to 10.3 V), so close it first when the tip is that
        low."""
        from robot_manipulator.sim.envs.reach import HOME_ARM

        if self.tip()[2] < REST_TIP_Z and self.cmd[5] < GRIP_CLOSED - 0.2:
            self.grip(GRIP_CLOSED, wait_s=1.0)
        return self.move_joints(np.r_[HOME_ARM, self.cmd[5]], settle_tol=0.05)

    def observe(self) -> MoveResult:
        """HOME -> wrist up -> swing right -> wrist down (out of the camera's view)."""
        from robot_manipulator.sim.envs.reach import HOME_ARM

        self.home()
        q = np.r_[HOME_ARM, self.cmd[5]]
        q[3] = WRIST_UP
        self.move_joints(q, settle_tol=0.05)
        q[0] = OBS_PAN
        self.move_joints(q, settle_tol=0.05)
        q[3] = HOME_ARM[3]
        return self.move_joints(q, settle_tol=0.05)

    def leave_observe(self) -> MoveResult:
        """Reverse of `observe`, ending at HOME (only call it from the observation pose)."""
        q = self.cmd.copy()
        q[3] = WRIST_UP
        self.move_joints(q, settle_tol=0.05)
        q[0] = 0.0
        self.move_joints(q, settle_tol=0.05)
        return self.home()

    def at_observe(self) -> bool:
        return abs(self.cmd[0] - OBS_PAN) < 0.05

    def close(self) -> None:
        """Park (HOME, then rest, torque off joint by joint) and close the port."""
        if self.at_observe():
            self.leave_observe()  # a direct HOME swing from here passes ~1.5 cm over the rim
        self.be.close()
