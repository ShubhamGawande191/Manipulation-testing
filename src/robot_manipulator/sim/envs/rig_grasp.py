"""Learned grasp-and-lift on the rig twin (`sim/rig.py`): the dynamic part of pick-and-drop.

The scripted approach (`rig.scripted`) leaves the real arm hovering above the *detected* object
with the jaws turned to the planned direction and the gripper opened for its size. This env starts
there. The policy then moves the fingertip and the jaws and closes the gripper; it has to cope with
detection error (~5 mm), objects that roll or tip, and contacts it can only feel through the tip
lagging its command (no force sensor on the arm). Transit and drop stay scripted (reset/data work,
not the task).

Train/deploy parity: `build_obs` and `integrate` are the only definitions of the observation and the
command update; the real-arm runner imports them. Everything is in the base frame, metres/radians.

Observation (OBS_DIM = 19
HOVER_DZ = 0.07  # m above the tray floor: where `rig.scripted.grasp_drop` hands over):
  tip_cmd - target (3)    commanded fingertip relative to the detected target (grasp height)
  tip_meas - tip_cmd (3)  lag: the contact / load signal
  d_roll (1)              jaw roll offset from the planned direction (rad)
  size (2)                detected long / short extent (m)
  grip_q, grip_cmd (2)    gripper measured / commanded (rad)
  last action (5)
  progress (1)            step / EP_STEPS
  tip z above floor (1)
  grip_q - q_empty (1)    aperture relative to an empty close (holding signal)
Action (5, in [-1, 1]): d tip xyz (DXYZ m), d roll (DROLL rad), d gripper (DGRIP rad).
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

from robot_manipulator.rig.arm import GRIP_CLOSED, GRIP_OPEN, HZ, rate_limit
from robot_manipulator.sim.envs.reach import HOME_ARM

POLICY_HZ = 10.0
TICKS = int(HZ / POLICY_HZ)  # control ticks (50 Hz) per policy step
EP_STEPS = 60  # 6 s
DXYZ = 0.006  # m per policy step at |a| = 1 (6 cm/s)
DROLL = 0.08
DGRIP = 0.25
BOX_XY = 0.04  # commanded tip stays within this of the detected target (m)
Z_RANGE = (-0.005, 0.10)  # commanded tip height above the tray floor (m)
ROLL_RANGE = 0.6
MAX_VEL = 0.5  # rad/s joint cap, same as RigArm
LIFT_OK = 0.03  # object raised this much above its rest height = success (with holding)
OBS_DIM = 19
HOVER_DZ = 0.07  # m above the tray floor: where `rig.scripted.grasp_drop` hands over
ENV_ID = "SO101RigGrasp-v0"
UNSTABLE = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
)


def build_obs(
    tip_meas, tip_cmd, target, d_roll, size, grip_q, grip_cmd, last_a, progress, floor_z, q_empty
) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(tip_cmd) - target,
            np.asarray(tip_meas) - tip_cmd,
            [d_roll],
            size,
            [grip_q, grip_cmd],
            last_a,
            [progress, tip_cmd[2] - floor_z, grip_q - q_empty],
        ]
    ).astype(np.float32)


def integrate(tip_cmd, d_roll, grip_cmd, a, target, floor_z):
    """One policy action -> new (tip_cmd, d_roll, grip_cmd), clipped to the grasp box."""
    a = np.clip(np.asarray(a, float), -1.0, 1.0)
    p = np.asarray(tip_cmd) + DXYZ * a[:3]
    p[:2] = np.clip(p[:2], target[:2] - BOX_XY, target[:2] + BOX_XY)
    p[2] = np.clip(p[2], floor_z + Z_RANGE[0], floor_z + Z_RANGE[1])
    d_roll = float(np.clip(d_roll + DROLL * a[3], -ROLL_RANGE, ROLL_RANGE))
    grip_cmd = float(np.clip(grip_cmd + DGRIP * a[4], GRIP_OPEN, GRIP_CLOSED))
    return p, d_roll, grip_cmd


@dataclass
class GraspDR:
    enabled: bool = True
    friction: tuple[float, float] = (0.6, 1.4)  # x nominal object sliding friction
    obj_mass: tuple[float, float] = (0.8, 1.5)  # x0.5 (15 g) went unstable when squeezed
    det_noise: float = 0.005  # m, per detection
    det_bias: float = 0.004  # m, per episode (camera calibration error)
    yaw_noise_deg: float = 8.0
    play_deg: tuple[float, ...] = (0.3, 1.0, 1.0, 0.7, 0.0)  # measured play (runbook)
    play_scale: tuple[float, float] = (0.5, 1.5)  # x play_deg per episode
    bias_xy: tuple[float, float] | None = None  # fixed detection bias (m) instead of a random one
    quant_deg: float = 0.0  # encoder quantisation (STS3215: 0.088)
    # per-episode cap on the planned grasp pitch, drawn uniformly (deg), so tilted approaches are
    # in the training distribution; None = always the steepest feasible pitch
    pitch_cap_deg: tuple[float, float] | None = None


class RigGraspEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        dr: GraspDR | None = None,
        seed: int = 0,
        actuator_fit: str | None = None,
        objects: tuple[str, ...] | None = None,
        train_starts: bool = False,
        timestep: float | None = None,
    ) -> None:
        from robot_manipulator.harness.backend import SimBackend
        from robot_manipulator.ik.analytic import AnalyticIK
        from robot_manipulator.sim.model import JOINTS, joint_ranges
        from robot_manipulator.sim.rig import OBJECTS, RigSim

        self.dr = dr or GraspDR()
        self.train_starts = train_starts
        self.max_pitch: float | None = None  # rad cap on the planned grasp pitch (None: steepest)
        objs = OBJECTS if objects is None else tuple(o for o in OBJECTS if o.name in objects)
        ts = {} if timestep is None else {"timestep": timestep}  # None: the twin's default
        self.sim = RigSim(seed=seed, objects=objs, cylinder=False, **ts)
        from robot_manipulator.sim.randomize import DRConfig

        # actuator DR as in the reach recipe, but a smaller per-episode joint bias: 0.02 rad on
        # every joint is ~1 cm at the fingertip, more than the calibrated arm shows (~5 mm)
        act_dr = DRConfig(enabled=self.dr.enabled, joint_bias=0.01, link_mass=(1.0, 1.0))
        self.be = SimBackend(
            model=self.sim.model,
            actuator_fit=actuator_fit,
            seed=seed,
            dr=act_dr,
            quant_deg=self.dr.quant_deg,
        )
        self.sim.data = self.be.data
        self.ik = AnalyticIK()
        self.fk = self.ik.fk  # `rig.scripted.plan` treats the env like an arm (ik, fk, lo, hi)
        lo, hi = joint_ranges(self.ik.fk.m, JOINTS)
        self.lo, self.hi = lo + 0.05, hi - 0.05
        self.rng = np.random.default_rng(seed)
        self.det_correction = np.zeros(2)  # subtracted from every detection (online calibration)
        self.floor = self.sim.rig["tray"]["floor_z"]
        m = self.sim.model
        self._obj_geoms = {
            o.name: [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(o.name).id]
            for o in objs
        }
        self._fric0 = m.geom_friction.copy()
        self._mass0 = m.body_mass.copy()
        self._inertia0 = m.body_inertia.copy()
        self._play0 = np.radians(np.r_[self.dr.play_deg, 0.0])
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (5,), np.float32)
        self.q_empty = GRIP_CLOSED - 0.05  # empty close sits on the margin-clipped limit

    # ------------------------------------------------------------------ helpers
    def _tip(self, q):
        return self.ik.fk.tip(q)

    def _randomize(self) -> None:
        m = self.sim.model
        m.geom_friction[:] = self._fric0
        m.body_mass[:] = self._mass0
        m.body_inertia[:] = self._inertia0
        if not self.dr.enabled:
            self.be._play[:] = 0.0
            return
        for name, geoms in self._obj_geoms.items():
            m.geom_friction[geoms, 0] = self._fric0[geoms, 0] * self.rng.uniform(*self.dr.friction)
            b = m.body(name).id
            f = self.rng.uniform(*self.dr.obj_mass)
            m.body_mass[b] = self._mass0[b] * f
            m.body_inertia[b] = self._inertia0[b] * f
        self.be._play[:] = self._play0 * self.rng.uniform(*self.dr.play_scale)

    def _detect(self, name: str):
        from robot_manipulator.sim.rig import detect

        noise = self.dr.det_noise if self.dr.enabled else 0.0
        yaw = self.dr.yaw_noise_deg if self.dr.enabled else 0.0
        d = next((o for o in detect(self.sim, noise, yaw) if o["name"] == name), None)
        if d is not None:  # det_correction: an online camera-bias estimate (sim/post_train.py)
            d["xy"] = (np.asarray(d["xy"]) + self._bias - self.det_correction).tolist()
        return d

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        from robot_manipulator.rig.scripted import jaw_plan, plan
        from robot_manipulator.sim.model import apply_joint_couplings

        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.sim.rng = np.random.default_rng(seed + 1)
            self.be.rng = np.random.default_rng(
                seed + 2
            )  # actuator DR + sensor noise: paired evals
        self._bias = self.rng.normal(0, self.dr.det_bias, 2) if self.dr.enabled else np.zeros(2)
        if self.dr.enabled and self.dr.bias_xy is not None:
            self._bias = np.asarray(self.dr.bias_xy, float)
        # start height: the deploy hover (HOVER_DZ) for evaluation; in training a spread down to
        # just above the grasp height, so early episodes start where success is reachable (the
        # SGS idea of sampling starts by difficulty, without the adaptive part yet)
        if options and "start_dz" in options:
            start_dz = float(options["start_dz"])
        elif self.train_starts:
            start_dz = float(self.rng.uniform(0.02, HOVER_DZ))
        else:
            start_dz = HOVER_DZ
        cap = self.max_pitch
        if cap is None and self.dr.enabled and self.dr.pitch_cap_deg is not None:
            cap = float(np.radians(self.rng.uniform(*self.dr.pitch_cap_deg)))
        for _ in range(20):
            q_home = np.r_[HOME_ARM, GRIP_CLOSED]
            self.be.reset(q_home)  # restores nominal physics, then draws the actuator DR
            self._randomize()  # objects + play, after the reset so they stick
            self.sim.scatter()
            for _ in range(15):
                self.be.command(q_home)
            dets = [o for o in (self._detect(o.name) for o in self.sim.objects) if o is not None]
            cands = [(o, jaw_plan(o, self.sim.rig)) for o in dets]
            cands = [(o, jp) for o, jp in cands if jp is not None]
            self.rng.shuffle(cands)
            for o, _ in cands:
                pl = plan(self, o, self.sim.rig, max_pitch=cap)
                if isinstance(pl, str):
                    continue
                q = self.ik.solve(
                    np.array([pl["x"], pl["y"], self.floor + start_dz]),
                    pl["pitch"],
                    pl["roll"],
                    margin=0.05,
                )
                if q is None:
                    continue
                q[5] = pl["grip_open"]
                break
            else:
                continue
            break
        else:
            raise RuntimeError("no graspable object after 20 scatters")
        # teleport the arm to the hover (where the scripted approach leaves the real arm)
        d = self.be.data
        d.qpos[self.be._qpos] = q
        d.qvel[self.be._dof] = 0
        d.ctrl[self.be._act] = q
        apply_joint_couplings(self.sim.model, d)  # finger linkages follow the gripper, or they snap
        self.be._engaged = q.copy()
        self.be._pending = type(self.be._pending)(q.copy() for _ in self.be._pending)
        mujoco.mj_forward(self.sim.model, d)
        self.target_name, self.pl = o["name"], pl
        self.size = np.asarray(o["size_m"], float)
        self.target = np.array([pl["x"], pl["y"], self.floor + pl["grasp_dz"]])
        self.cmd = q.copy()
        self.tip_cmd = self._tip(q)
        self.d_roll, self.grip_cmd = 0.0, float(q[5])
        self.last_a = np.zeros(5)
        self.k = 0
        self.z_rest = self.sim.obj_pos(self.target_name)[2]
        self.others0 = {
            n.name: self.sim.obj_pos(n.name) for n in self.sim.objects if n.name != self.target_name
        }
        from robot_manipulator.sim.rig import tray_xy

        self.tray0 = tray_xy(self.sim)
        self._held = 0
        return self._obs(), {"target": self.target_name}

    def _obs(self) -> np.ndarray:
        q = self.be.read()["q"]
        return build_obs(
            self._tip(q),
            self.tip_cmd,
            self.target,
            self.d_roll,
            self.size,
            q[5],
            self.grip_cmd,
            self.last_a,
            self.k / EP_STEPS,
            self.floor,
            self.q_empty,
        )

    def step(self, action):
        from robot_manipulator.sim.rig import tray_xy

        a = np.clip(np.asarray(action, float), -1, 1)
        obj0 = self.sim.obj_pos(self.target_name)
        tip0 = self._tip(self.be.read()["q"])
        d_before = np.linalg.norm(tip0 - obj0)
        self.tip_cmd, self.d_roll, self.grip_cmd = integrate(
            self.tip_cmd, self.d_roll, self.grip_cmd, a, self.target, self.floor
        )
        q_t = self.ik.solve(
            self.tip_cmd,
            self.pl["pitch"],
            self.pl["roll"] + self.d_roll,
            seed=self.cmd,
            margin=0.05,
        )
        if q_t is None:  # keep the last reachable joint target
            q_t = self.cmd.copy()
            self.tip_cmd = self._tip(q_t)
        q_t[5] = self.grip_cmd
        for _ in range(TICKS):
            self.cmd = rate_limit(self.cmd, q_t, self.lo, self.hi, MAX_VEL / HZ)
            self.be.command(self.cmd)
        self.k += 1
        q = self.be.read()["q"]
        obj = self.sim.obj_pos(self.target_name)
        lift = obj[2] - self.z_rest
        holding = q[5] < self.q_empty - 0.1 or lift > LIFT_OK  # aperture, or visibly carried
        self._held = self._held + 1 if (lift > LIFT_OK and holding) else 0
        tray_moved = float(np.linalg.norm(tray_xy(self.sim) - self.tray0))
        others = sum(
            float(np.linalg.norm(self.sim.obj_pos(n)[:2] - p[:2])) for n, p in self.others0.items()
        )
        d_after = np.linalg.norm(self._tip(q) - obj)
        r = 2.0 * (d_before - d_after) / DXYZ * 0.05  # approach shaping (potential difference)
        r += 0.5 * np.clip(lift / LIFT_OK, 0, 1.5)
        r -= 0.01 * float(a @ a)
        success = self._held >= 3
        disturbed = tray_moved > 0.01
        if success:
            r += 10.0
        if disturbed:
            r -= 5.0
        r -= 2.0 * min(max(0.0, others - 0.02), 0.2)  # pushing the other objects around (capped)
        r = float(np.clip(r, -10.0, 20.0))
        self.last_a = a
        terminated = success or disturbed
        truncated = self.k >= EP_STEPS
        obs = self._obs()
        # MuJoCo flagged bad qpos/qvel/qacc (rare: light objects squeezed hard): end the episode
        # with no reward rather than train on garbage; evaluations count these separately
        # objects launched out of the scene can escape MuJoCo's own warnings: count them too
        far = any(
            np.linalg.norm(self.sim.obj_pos(o.name)[:2] - self.target[:2]) > 0.5
            for o in self.sim.objects
        )
        unstable = (
            far
            or any(self.be.data.warning[w].number for w in UNSTABLE)
            or not np.all(np.isfinite(obs))
        )
        if unstable:
            obs, r, terminated, truncated, success = np.nan_to_num(obs), 0.0, False, True, False
        info = {
            "success": success,
            "unstable": unstable,
            "lift": lift,
            "tray_moved": tray_moved,
            "others": others,
            "target": self.target_name,
            "tip": self._tip(q),  # encoder fingertip, for the camera-bias estimate
        }
        return obs, float(r), terminated, truncated, info

    def render(self):
        return self.sim.render()


gym.register(ENV_ID, entry_point="robot_manipulator.sim.envs.rig_grasp:RigGraspEnv")
