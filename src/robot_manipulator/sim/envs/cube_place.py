"""Pick up the 24 mm black cube on the open table and put it down at a commanded point.

The policy sees only what the real arm can measure: one camera estimate of the cube (position, yaw)
and of the destination, taken before moving, and its own encoders. `build_obs` and `advance`
are the only definitions of the observation and of the step from action to joint target; the
real-arm runner imports them. Base frame, metres and radians.

Observation (OBS_DIM = 24):
  cube_est - tip_cmd (3)     where the camera saw the cube (at grasp height)
  place_est - tip_cmd (3)    where to put it
  tip_meas - tip_cmd (3)     lag of the encoders behind the command: sag and contact
  yaw error (1)              cube yaw relative to the jaws, wrapped to +-45 deg
  roll offset (1)
  grip_q, grip_cmd (2)
  holding (1)                jaws told to close but stopped on something
  (last two) jaw speed, and whether the jaws have held something in this episode
  tip height (1), x and y (2)
  last action (5)
Action (5, in [-1, 1]): d tip xyz (DXYZ m), d roll (DROLL rad), d gripper (DGRIP rad).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import gymnasium as gym
import mujoco
import numpy as np
import yaml

from robot_manipulator.profile import REPO
from robot_manipulator.rig.arm import GRIP_CLOSED, GRIP_OPEN, HZ, rate_limit

TABLE_Z = -0.0275
SIDE = 0.024
GRASP_H = 0.011  # fingertip height above the table when closing
READY = np.array([0.20, 0.0, TABLE_Z + 0.11])  # where every episode starts (tip)
AREA_X, AREA_Y = (0.17, 0.28), (-0.12, 0.12)
MIN_MOVE = 0.06  # m between cube and destination
POLICY_HZ = 10.0
TICKS = int(HZ / POLICY_HZ)
EP_STEPS = 140  # 14 s
DXYZ = 0.012
DROLL = 0.12
DGRIP = 0.2  # what the gripper can do in one policy step
MAX_VEL = 0.5  # rad/s, same as RigArm
H_RANGE = (0.004, 0.125)  # commanded tip height above the table
X_LIM, Y_LIM = (0.15, 0.30), (-0.14, 0.14)
ROLL0, ROLL_LIM = -np.pi / 2, 1.0
PAN_X = 0.039  # m, the pan axis in the base frame
JAW0 = 3.078  # jaw direction = roll - pan + JAW0 with the tool pointing down
OBS_DIM = 24
TIMESTEP = 0.001
PLACE_OK = 0.015  # m, cube centre to the commanded point
LIFT_OK = 0.03
WIDE_FOVY = 70.0  # rendered wide, then warped to the calibrated lens
FIT = REPO / "config" / "actuator_fit_a075.yaml"


def pitch_at(h: float) -> float:
    """Tool pitch by tip height above the table: straight down near it, 60 deg when raised."""
    return float(np.interp(h, [0.03, 0.10], [np.pi / 2, np.pi / 3]))


def wrap45(a: float) -> float:
    return float((a + np.pi / 4) % (np.pi / 2) - np.pi / 4)


class GripSense:
    """What the jaw encoder says over time: closing speed, holding now, held at any time so far."""

    def __init__(self, grip_q: float) -> None:
        self.q, self.dq, self.holding, self.held = grip_q, 0.0, False, False
        self.shut = False

    def update(self, grip_q: float, grip_cmd: float) -> GripSense:
        self.dq, self.q = grip_q - self.q, grip_q
        stopped = abs(self.dq) < 0.04
        self.shut = grip_cmd > -0.15 and grip_q > GRIP_CLOSED - 0.17 and stopped  # on nothing
        self.holding = grip_cmd > -0.15 and grip_q < GRIP_CLOSED - 0.17 and stopped
        self.held |= self.holding
        return self


def build_obs(
    tip_meas, tip_cmd, cube, place, yaw, pan_cmd, d_roll, grip: GripSense, grip_cmd, last
):
    jaw = ROLL0 + d_roll - pan_cmd + JAW0
    return np.concatenate(
        [
            np.asarray(cube) - tip_cmd,
            np.asarray(place) - tip_cmd,
            np.asarray(tip_meas) - tip_cmd,
            [wrap45(yaw - jaw), d_roll, grip.q, grip_cmd, grip.holding],
            [tip_cmd[2] - TABLE_Z, tip_cmd[0], tip_cmd[1]],
            last,
            [grip.dq, grip.held],
        ]
    ).astype(np.float32)


def integrate(tip_cmd, d_roll, grip_cmd, a):
    a = np.clip(np.asarray(a, float), -1, 1)
    p = np.asarray(tip_cmd) + DXYZ * a[:3]
    p[0], p[1] = np.clip(p[0], *X_LIM), np.clip(p[1], *Y_LIM)
    p[2] = np.clip(p[2], TABLE_Z + H_RANGE[0], TABLE_Z + H_RANGE[1])
    return (
        p,
        float(np.clip(d_roll + DROLL * a[3], -ROLL_LIM, ROLL_LIM)),
        float(np.clip(grip_cmd + DGRIP * a[4], GRIP_OPEN, GRIP_CLOSED)),
    )


def joint_target(ik, tip_cmd, d_roll, grip_cmd, seed):
    q = ik.solve(tip_cmd, pitch_at(tip_cmd[2] - TABLE_Z), ROLL0 + d_roll, seed=seed, margin=0.05)
    if q is not None:
        q[5] = grip_cmd
    return q


def advance(ik, tip_cmd, d_roll, grip_cmd, a, cmd):
    """One policy action -> (tip_cmd, d_roll, grip_cmd, joint target). The step is shortened to what
    the joints can finish at MAX_VEL, so the command never runs ahead of the arm (which would look
    like sag to the policy). Out of reach: the arm holds, the gripper still moves."""
    new, roll, grip = integrate(tip_cmd, d_roll, grip_cmd, a)
    q = joint_target(ik, new, roll, grip, cmd)
    if q is not None:
        f = (MAX_VEL / POLICY_HZ) / max(np.max(np.abs(q[:5] - cmd[:5])), 1e-9)
        if f >= 1:
            return new, roll, grip, q
        new, roll = tip_cmd + f * (new - tip_cmd), d_roll + f * (roll - d_roll)
        q = joint_target(ik, new, roll, grip, cmd)
        if q is not None:
            return new, float(roll), grip, q
    return tip_cmd, d_roll, grip, np.r_[cmd[:5], grip]


@dataclass
class CubeDR:
    enabled: bool = True
    friction: tuple[float, float] = (0.4, 1.4)
    mass: tuple[float, float] = (0.008, 0.03)
    side: tuple[float, float] = (0.023, 0.025)
    # camera-to-arm error shared by cube and destination, then an error of each detection
    bias_std: float = 0.004
    bias_xy: tuple[float, float] | None = None
    det_std: float = 0.002
    yaw_std_deg: float = 6.0
    # actuators: 0 = nominal model, 1 = the soft twin that matched the real arm in closed loop
    softness: tuple[float, float] = (0.0, 1.0)
    act_spread: float = 0.2
    grip_force: tuple[float, float] = (0.3, 1.0)  # x the servo's stall torque
    play_scale: tuple[float, float] = (0.0, 1.5)
    delay_steps: tuple[int, ...] = (0, 1, 2)
    joint_bias: float = 0.008
    quant_deg: float = 0.088


# Never used for training: every shift at or beyond the edge of the training ranges.
SHIFTED = CubeDR(
    friction=(0.3, 0.4),
    grip_force=(0.2, 0.3),
    softness=(1.0, 1.0),
    play_scale=(2.0, 2.0),
    delay_steps=(3,),
    bias_xy=(0.007, -0.007),
)
EXACT = replace(CubeDR(), bias_std=0.0, det_std=0.0, yaw_std_deg=0.0)


class CubePlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self, dr: CubeDR | None = None, seed: int = 0, reward: str = "dense", thing=None
    ) -> None:
        """``thing``: a `sim.objects.Thing` to use instead of the cube."""
        from robot_manipulator.harness.backend import SimBackend
        from robot_manipulator.ik.analytic import AnalyticIK
        from robot_manipulator.sim.model import ASSET_DIR, JOINTS, joint_ranges

        self.dr, self.reward, self.thing = dr or CubeDR(), reward, thing
        spec = mujoco.MjSpec.from_file(str(ASSET_DIR / "scene_bench.xml"))
        for g in spec.geoms:
            if g.name in ("column", "camera_arm"):
                g.contype = g.conaffinity = 0
        b = spec.worldbody.add_body(name="cube", pos=[0.22, 0, 0.05])
        b.add_freejoint(name="cube_free")
        contact = dict(
            friction=[0.8, 0.005, 0.002],
            condim=6,
            priority=2,  # above the pads' 1, or MuJoCo ignores the cube's friction in the grip
            solref=[0.004, 1],
            solimp=[0.95, 0.99, 0.0005, 0.5, 2],
        )
        if thing is not None:
            thing.add_to(spec, b, **contact)
        else:
            b.add_geom(
                name="cube",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[SIDE / 2] * 3,
                rgba=[0.05, 0.05, 0.05, 1],
                mass=0.015,
                **contact,
            )
        # An obstacle for studies (`assistant.teleop.SimScene`), off and out of sight by default.
        # A mocap body: MuJoCo looks for contacts where a world geom was when the model was built.
        spec.worldbody.add_body(name="post", mocap=True, pos=[0, 0, -1]).add_geom(
            name="post",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.01, 0.05, 0],
            rgba=[0.85, 0.25, 0.2, 0],
            contype=0,
            conaffinity=0,
        )
        self.model = spec.compile()
        # With the bench defaults the pads sank 8 mm into the cube (jaw read closed) and it crept
        # out of the grip in 4 s. Now 0.4 mm and 0.3 mm in 5.5 s (test_sim_cube_place).
        self.model.opt.timestep = TIMESTEP
        self.model.eq_solref[:] = [2 * TIMESTEP, 1]
        self.be = SimBackend(model=self.model, seed=seed, quant_deg=self.dr.quant_deg)
        self.data = self.be.data
        self.ik = AnalyticIK()
        lo, hi = joint_ranges(self.ik.fk.m, JOINTS)
        self.lo, self.hi = lo + 0.05, hi - 0.05
        m = self.model
        self._geom, self._body = m.geom("cube").id, m.body("cube").id
        self._heavy = m.body_mass[self._body], m.body_inertia[self._body].copy()
        self._qa, self._da = m.joint("cube_free").qposadr[0], m.joint("cube_free").dofadr[0]
        fit = yaml.safe_load(FIT.read_text())["joints"]
        keys = ("kp_scale", "damping_scale", "frictionloss_scale", "armature_scale")
        self._fit = np.array([[fit[j][k] for k in keys] if j in fit else [1.0] * 4 for j in JOINTS])
        self._play = np.radians([0.3, 1.0, 1.0, 0.7, 0.0, 0.0])
        self.rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (5,), np.float32)
        self.q_ready = joint_target(self.ik, READY, 0.0, GRIP_OPEN, np.zeros(6))
        self._force0 = m.actuator_forcerange[self.be._act[5]].copy()
        self._renderer = self._photo = None

    # ------------------------------------------------------------ physics draw
    def _physics(self) -> None:
        m, n, r, dr = self.model, self.be._nominal, self.rng, self.dr
        n.restore(m)
        side, mass, fric = SIDE, 0.015, 0.8
        scale, play, delay, bias, force = np.ones((6, 4)), 0.0, 0, np.zeros(5), 1.0
        if dr.enabled:
            side, mass, fric = r.uniform(*dr.side), r.uniform(*dr.mass), r.uniform(*dr.friction)
            spread = r.uniform(1 - dr.act_spread, 1 + dr.act_spread, (6, 4))
            scale = self._fit ** r.uniform(*dr.softness) * spread
            play, delay = r.uniform(*dr.play_scale), int(r.choice(dr.delay_steps))
            force = r.uniform(*dr.grip_force)
            bias = r.uniform(-dr.joint_bias, dr.joint_bias, 5)
        act, dof = self.be._act, self.be._dof
        m.actuator_gainprm[act, 0] *= scale[:, 0]
        m.actuator_biasprm[act, 1] *= scale[:, 0]
        m.dof_damping[dof] *= scale[:, 1]
        m.dof_frictionloss[dof] *= scale[:, 2]
        m.dof_armature[dof] *= scale[:, 3]
        m.actuator_forcerange[act[5]] = self._force0 * force
        if self.thing is not None:
            self.side = 2 * self.thing.rest  # twice the height its origin has on the table
            k = mass / np.mean(dr.mass) if dr.enabled else 1.0
            m.geom_friction[m.geom_bodyid == self._body, 0] = fric
            m.body_mass[self._body] = k * self._heavy[0]
            m.body_inertia[self._body] = k * self._heavy[1]
        else:
            self.side = side
            m.geom_size[self._geom] = side / 2
            m.geom_rbound[self._geom] = side / 2 * np.sqrt(3)
            m.geom_friction[self._geom, 0] = fric
            m.body_mass[self._body] = mass
            m.body_inertia[self._body] = mass * side**2 / 6
        mujoco.mj_setConst(m, self.data)
        self.be._play[:] = self._play * play
        self.be._delays = np.full(6, delay)
        self._bias_q = np.r_[bias, 0.0]

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        r, o = self.rng, options or {}
        while True:
            cube = np.array([r.uniform(*AREA_X), r.uniform(*AREA_Y)])
            place = np.array([r.uniform(*AREA_X), r.uniform(*AREA_Y)])
            if np.linalg.norm(cube - place) > MIN_MOVE:
                break
        turn = np.pi / 4 if self.thing is None else np.pi
        yaw = r.uniform(-turn, turn)
        cube, place, yaw = o.get("cube", cube), o.get("place", place), o.get("yaw", yaw)
        self.be.reset(self.q_ready)
        self._physics()
        dr, d = self.dr, self.data
        err, self.shared = np.zeros((2, 2)), np.zeros(2)
        yaw_err = 0.0
        if dr.enabled:
            shared = r.normal(0, dr.bias_std, 2) if dr.bias_xy is None else np.array(dr.bias_xy)
            self.shared = shared
            err = shared + r.normal(0, dr.det_std, (2, 2))
            yaw_err = np.radians(r.normal(0, dr.yaw_std_deg))
        self.place = np.asarray(place, float)
        self.cube_est = np.r_[np.asarray(cube) + err[0], TABLE_Z + GRASP_H]
        self.place_est = np.r_[self.place + err[1], TABLE_Z + GRASP_H]
        self.yaw_est = yaw + yaw_err
        a = self._qa
        d.qpos[a : a + 3] = [*cube, TABLE_Z + self.side / 2]
        d.qpos[a + 3 : a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.first = d.qpos[a : a + 7].copy()  # tall things are knocked over from here by the arm
        from robot_manipulator.sim.model import apply_joint_couplings

        apply_joint_couplings(self.model, d)
        mujoco.mj_forward(self.model, d)
        self.cmd = self.q_ready.copy()
        self.be._engaged = self.cmd.copy()
        self.be._pending = type(self.be._pending)(self.cmd.copy() for _ in range(8))
        for _ in range(25):  # let the arm sag to where it really rests
            self.be.command(self.cmd)
        self.tip_cmd, self.d_roll, self.grip_cmd = READY.copy(), 0.0, GRIP_OPEN
        self.last_a = np.zeros(5)
        self.k, self.lifted, self.peak, self._still = 0, False, 0.0, 0
        self.sense = GripSense(self.data.qpos[self.be._qpos[5]])
        self._phi = None
        self._phi = self._potential()
        return self._obs(), {}

    def q_meas(self) -> np.ndarray:
        q = self.be.read()["q"] + self._bias_q
        if self.dr.enabled:
            q[:5] += self.rng.normal(0, 0.001, 5)
        return q

    def _obs(self) -> np.ndarray:
        q = self.q = self.q_meas()
        return build_obs(
            self.ik.fk.tip(q), self.tip_cmd, self.cube_est, self.place_est, self.yaw_est,
            self.cmd[0], self.d_roll, self.sense.update(q[5], self.grip_cmd), self.grip_cmd,
            self.last_a,
        )  # fmt: skip

    def cube(self) -> np.ndarray:
        return self.data.qpos[self._qa : self._qa + 3].copy()

    def _potential(self) -> float:
        """Progress 0..~4 from the true state (training only): reach, lift, carry, release."""
        c, tip = self.cube(), self.ik.fk.tip(self.be.read()["q_true"])
        lift = c[2] - TABLE_Z - self.side / 2
        far = np.linalg.norm(c[:2] - self.place)
        opened = np.clip((self.data.qpos[self.be._qpos[5]] + 0.6) / -0.8, 0, 1)
        if far < PLACE_OK and lift < 0.004:  # on the table at the destination
            clear = np.clip((tip[2] - TABLE_Z) / 0.06, 0, 1)
            return 3.0 + 0.5 * opened + 0.5 * opened * clear
        if self.lifted and lift > 0.004:
            down = np.clip(1 - lift / 0.08, 0, 1) if far < PLACE_OK else 0.0
            return 1.5 + 1.0 * (1 - np.tanh(6 * far)) + 0.4 * down
        near = 1 - np.tanh(8 * np.linalg.norm(tip - np.r_[c[:2], TABLE_Z + GRASP_H]))
        return 0.8 * near + 0.7 * np.clip(lift / LIFT_OK, 0, 1)

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        self.tip_cmd, self.d_roll, self.grip_cmd, q_t = advance(
            self.ik, self.tip_cmd, self.d_roll, self.grip_cmd, a, self.cmd
        )
        for _ in range(TICKS):
            self.cmd = rate_limit(self.cmd, q_t, self.lo, self.hi, MAX_VEL / HZ)
            self.be.command(self.cmd)
        self.k += 1
        self.last_a = a
        c = self.cube()
        lift = c[2] - TABLE_Z - self.side / 2
        self.peak = max(self.peak, lift)
        self.lifted |= lift > LIFT_OK
        speed = np.linalg.norm(self.data.qvel[self._da : self._da + 3])
        err = float(np.linalg.norm(c[:2] - self.place))
        tip = self.ik.fk.tip(self.be.read()["q_true"])
        clear = self.data.qpos[self.be._qpos[5]] < -0.9 and tip[2] - TABLE_Z > 0.05
        done_ok = self.lifted and err < PLACE_OK and abs(lift) < 0.004 and speed < 0.01 and clear
        self._still = self._still + 1 if done_ok else 0
        success = self._still >= 2
        off = bool(np.linalg.norm(c[:2] - [0.22, 0.0]) > 0.22 or lift < -0.01)
        phi = self._potential()
        r = 2.0 * (phi - self._phi) - 0.01 - 0.005 * float(a @ a)
        self._phi = phi
        if self.reward == "sparse":
            r = 0.0
        r += 10.0 * success - 2.0 * off
        obs = self._obs()
        bad = not np.all(np.isfinite(obs)) or any(w.number for w in self.data.warning[5:8])
        if bad:
            obs, r, success = np.nan_to_num(obs), 0.0, False
        info = dict(
            success=bool(success), unstable=bool(bad), lifted=bool(self.lifted), off=off, err=err,
            steps=self.k,
        )  # fmt: skip
        return obs, float(r), bool(success or off), bool(bad or self.k >= EP_STEPS), info

    def render(self, camera: str = "workspace_cam", size=(640, 480)) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, size[1], size[0])
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def photo(self, cam) -> np.ndarray:
        """RGB workspace view through the real camera's intrinsics and lens distortion."""
        import cv2

        w, h = cam.size
        if self._photo is None:
            self._photo = mujoco.Renderer(self.model, 960, 1280)
            uv = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 1, 2)
            n = cv2.undistortPoints(uv.astype(float), cam.K, cam.dist).reshape(h, w, 2)
            f = 480 / np.tan(np.radians(WIDE_FOVY) / 2)
            self._map = (
                (n[..., 0] * f + 639.5).astype(np.float32),
                (n[..., 1] * f + 479.5).astype(np.float32),
            )
        c = self.model.camera("workspace_cam").id
        fovy, self.model.cam_fovy[c] = self.model.cam_fovy[c].copy(), WIDE_FOVY
        self._photo.update_scene(self.data, camera="workspace_cam")
        im = cv2.remap(self._photo.render(), *self._map, cv2.INTER_AREA)
        self.model.cam_fovy[c] = fovy
        return im


class Scripted:
    """Deployable expert: a pure function of the observation, with no phase counter and no timers.

    That is what makes it teachable. The first version kept both in hidden state: hovering over the
    cube looked the same whether the next move was "wait" or "go down", and a policy imitating it
    averaged the two and hovered for ever (0/200, against 195/200 for its teacher).
    ``noise``: pushes added to the arm while it travels, for demos; `clean` keeps the label.
    """

    HOVER = 0.05 - GRASP_H  # over the grasp height
    # Along the fingers they catch the cube from -13 to +23 mm around the tip point (567 grasps with
    # a wrong camera, twin). Aim at the middle of that, not at the tip.
    CENTRE = 0.005

    def __init__(self, noise: float = 0.0, seed: int = 0) -> None:
        self.noise, self.rng, self.push = noise, np.random.default_rng(seed), np.zeros(5)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        self.clean, travelling = self.act(np.asarray(obs, float))
        if not self.noise:
            return self.clean
        # pushes at the grip only make failures, not recoveries
        self.push = 0.8 * self.push + self.noise * self.rng.normal(size=5)
        self.push *= [1, 1, 1, 1, 0] if travelling else [0, 0, 0, 0, 0]
        return np.clip(self.clean + self.push, -1, 1).astype(np.float32)

    def act(self, o: np.ndarray) -> tuple[np.ndarray, bool]:
        cube, place, lag, yaw, grip_q, grip_cmd = o[:3], o[3:6], o[6:9], o[9], o[11], o[12]
        h, moving, held = o[14] + lag[2], o[17:20], o[23] > 0.5
        a = np.zeros(5)
        goal = (place if held else cube) - lag  # from the measured tip, so sag is corrected too
        pan = -np.arctan2(o[16], o[15] - PAN_X)
        jaw = ROLL0 + o[10] - pan + JAW0
        goal[:2] += self.CENTRE * np.array([-np.sin(jaw), np.cos(jaw)])
        xy = np.linalg.norm(goal[:2])
        # a funnel: the closer to above the target, the lower the tip may go
        square = abs(yaw) < (0.35 if abs(o[10]) > ROLL_LIM - 0.02 else 0.12)  # wrist at its limit
        low = np.clip((0.012 - xy) / 0.006, 0, 1) * (held or square)
        if held and grip_cmd < -0.25:  # letting go: open fully, then straight up
            a[4] = -1.0
            a[2] = 1.0 if grip_q < -0.85 and h < 0.09 else 0.0
            return a, False
        if not held and grip_cmd > GRIP_OPEN + 0.1:  # closing: stay until the jaws have stopped
            a[4] = 1.0
            return a, False
        dz = goal[2] + self.HOVER * (1 - low)
        e = np.r_[goal[:2], dz]
        if held and h < 0.036 and xy > 0.02:  # clear the table before going sideways
            e[:2] = 0.0
        # proportional; the arm is still travelling its last steps, so do not ask for them again
        a[:3] = np.clip((self.GAIN * e - self.DAMP * DXYZ * moving) / DXYZ, -1, 1)
        if low > 0.5:
            a[2] = np.clip(a[2], -0.5, 0.5)
        a[4] = 1.0 if held else -1.0
        if not held:
            a[3] = np.clip(yaw / DROLL, -1, 1)
        still = np.max(np.abs(moving)) < 0.35
        if low > 0.9 and abs(goal[2]) < 0.004 and still:
            a[:4], a[4] = 0.0, -1.0 if held else 1.0
        return a, low < 0.5

    GAIN, DAMP = 0.4, 0.2
