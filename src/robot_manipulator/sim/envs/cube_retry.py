"""Several tries at one "pick the cube, place it there" command, with a new photo between them.

The low-level motion is fixed (the script or any `sim-cube` policy); what is decided between tries
is the `Aim` (`rig/retry.py`). Camera offset, friction, servo softness and so on are drawn once and
stay for all tries of a command, so a failed try carries information about the next one.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from robot_manipulator.rig import retry as rt
from robot_manipulator.rig.arm import GRIP_OPEN, HZ, rate_limit
from robot_manipulator.sim.envs import cube_place as cp

LOOK_S = 6.0  # arm out of the way, photo, back: about what `rig cube` needs
WIDE = replace(cp.CubeDR(), bias_std=0.010)  # camera offset 10 mm std per axis
RING = (
    0.008,
    0.028,
)  # training: offset of this size in any direction, so that most first tries fail
# held out: always 18 mm off, in any direction, on the slow, weak, slippery arm of `SHIFTED`
FAR_MM = 18.0


class CubeRetry:
    def __init__(self, twin: str = "wide", tries: int = 3, low=None) -> None:
        self.twin, self.tries, self.low = twin, tries, low or cp.Scripted
        self.env = cp.CubePlaceEnv(cp.SHIFTED if twin == "far" else WIDE)

    def reset(self, seed: int) -> list[rt.Try]:
        e = self.env
        if self.twin != "wide":
            r = np.random.default_rng([seed, 7])
            th = r.uniform(0, 2 * np.pi)
            size = FAR_MM / 1000 if self.twin == "far" else r.uniform(*RING)
            e.dr = replace(e.dr, bias_xy=(size * np.cos(th), size * np.sin(th)))
        e.reset(seed=seed)
        self.seen, self.place_seen = e.cube_est[:2].copy(), e.place_est[:2].copy()
        self.bias = np.array(e.shared, float)  # the camera offset, the same for every photo
        self.history: list[rt.Try] = []
        self.seconds, self.done, self.success, self.off = 0.0, False, False, False
        return self.history

    def step(self, aim: rt.Aim) -> tuple[list[rt.Try], bool]:
        e = self.env
        aim = aim.clipped()
        if self.history or aim.turn:
            self._to_ready(aim.turn)
        z = cp.TABLE_Z + cp.GRASP_H
        e.cube_est, e.place_est = (
            np.r_[self.seen + aim.cube, z],
            np.r_[self.place_seen + aim.place, z],
        )
        e.sense, e.last_a = cp.GripSense(e.data.qpos[e.be._qpos[5]]), np.zeros(5)
        obs, low, out, jaw, away = e._obs(), self.low(), rt.BLOCKED, 0.0, 0
        for k in range(cp.EP_STEPS):
            obs, _, _, _, info = e.step(low(obs))
            if e.sense.holding and jaw == 0.0:
                jaw = self._jaw()
            if e.sense.shut:
                out, jaw = (rt.DROPPED if e.sense.held else rt.EMPTY), jaw or self._jaw()
                break
            up = e.sense.held and e.sense.q < -0.9 and obs[14] + obs[8] > 0.05
            away = away + 1 if up else 0
            if away >= 2:
                out = rt.PLACED
                break
            if info["unstable"] or info["off"]:
                break
        self.seconds += (k + 1) / cp.POLICY_HZ
        if out == rt.BLOCKED and e.sense.held:
            out = rt.PLACED  # ran out of time with the cube in or just out of the jaws
        lag, jaw = np.array(obs[6:9], float), jaw or self._jaw()
        self._raise()
        c = e.cube()
        lift = c[2] - cp.TABLE_Z - e.side / 2
        self.err = float(np.linalg.norm(c[:2] - e.place))
        self.success = bool(e.lifted and self.err < cp.PLACE_OK and abs(lift) < 0.004)
        lo = np.array([cp.AREA_X[0], cp.AREA_Y[0]]) - 0.02
        hi = np.array([cp.AREA_X[1], cp.AREA_Y[1]]) + 0.02
        self.off = bool(np.any(c[:2] < lo) or np.any(c[:2] > hi) or abs(lift) > 0.004)
        after = None
        if not self.off:  # new photo: same offset, new detection error
            after = c[:2] + self.bias + e.rng.normal(0, e.dr.det_std, 2)
            quat = e.data.qpos[e._qa + 3 : e._qa + 7]
            yaw = 2 * np.arctan2(quat[3], quat[0])
            e.yaw_est = yaw + np.radians(e.rng.normal(0, e.dr.yaw_std_deg))
        self.history.append(
            rt.Try(aim, out, self.seen.copy(), self.place_seen.copy(), after, jaw, lag)
        )
        if after is not None:
            self.seen = after
        self.done = self.success or self.off or len(self.history) >= self.tries
        if not self.done:
            self.seconds += LOOK_S
        return self.history, self.done

    def verdict(self) -> bool:
        """What the photo says, for the real arm: within 15 mm of the destination."""
        m = self.history[-1].miss
        return m is not None and float(np.linalg.norm(m)) < cp.PLACE_OK

    # ------------------------------------------------------------ motion between tries
    def _jaw(self) -> float:
        e = self.env
        return float(e.roll0 + e.d_roll - e.cmd[0] + cp.JAW0)

    def _drive(self, q: np.ndarray, seconds: float) -> None:
        e = self.env
        for _ in range(int(seconds * HZ)):
            e.cmd = rate_limit(e.cmd, q, e.lo, e.hi, cp.MAX_VEL / HZ)
            e.be.command(e.cmd)

    def _raise(self) -> None:
        """Open, then straight up."""
        e = self.env
        q = e.cmd.copy()
        q[5] = GRIP_OPEN
        self._drive(q, 0.8)
        tip = e.ik.fk.tip(e.cmd)
        q = cp.joint_target(e.ik, np.r_[tip[:2], cp.READY[2]], e.d_roll, GRIP_OPEN, e.cmd, e.roll0)
        if q is not None:
            self._drive(q, 1.5)

    def _to_ready(self, turn: bool) -> None:
        e = self.env
        e.roll0 = cp.ROLL0 + (np.pi / 2 if turn else 0.0)
        q = cp.joint_target(e.ik, cp.READY, 0.0, GRIP_OPEN, e.q_ready, e.roll0)
        self._drive(q, 0.3 + np.max(np.abs(q - e.cmd)) / cp.MAX_VEL)
        e.tip_cmd, e.d_roll, e.grip_cmd, e.k = cp.READY.copy(), 0.0, GRIP_OPEN, 0
