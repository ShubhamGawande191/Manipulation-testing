"""Drive the arm the way a person at the page would: look, order one short move, read the result.

A browser user and an agent send the same commands (POST /teleop). The caller decides where to go
and how to grip; this module drives at 50 Hz and stops on resistance. `SimScene` is the twin.
`LiveScene` borrows the arm of `follower.supervised_session`, which only the operator can start in
the terminal and which keeps all its checks; nothing here opens a port or turns torque on.

    {"do": "reset", "seed": 1}                      twin: new scene, destination ring 2
    {"do": "reset", "place_px": [437, 277]}         real arm: the destination you point at
    {"do": "look"}                                  arm state; pictures: /teleop.jpg, -wrist.jpg
    {"do": "where", "px": [390, 311], "height": 0}  camera pixel -> table position in mm
    {"do": "aside"}                                 swing the arm out of the camera's view
    {"do": "move", "x": 220, "y": 30, "z": 60}      fingertip, mm, z above the table
         or "by": [dx, dy, dz]; optional "turn" (jaw closing direction, deg), "pitch" (deg,
         90 = down), "speed" (mm/s)
         Without "turn" the wrist joint keeps still, so the jaws swing round with the base.
    {"do": "grip", "width": 40}                     or "close": true; twin only: with "low": true
         the fingers first go down to just above the table, for small things
    {"do": "done"}                                  ends the episode; the twin has a judge, on the
         real arm the operator says {"do": "done", "ok": true or false}
    {"do": "stop"}                                  works during a move; holds torque where it is

Any command may carry "why", a note for the log. Commands and replies are appended to
runs/teleop/<time>-cube-<seed>.jsonl, failures included. Replies never contain the true pose of an
object: the caller has the pictures, as on the real arm.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import cv2
import mujoco
import numpy as np

from robot_manipulator.assistant.fingers import Fingers
from robot_manipulator.profile import REPO
from robot_manipulator.rig.arm import GRIP_CLOSED, GRIP_OPEN, HZ, OBS_PAN, WRIST_UP, RigArm
from robot_manipulator.rig.scripted import PITCHES, jaw_angle, roll_for
from robot_manipulator.sim.envs.cube_place import AREA_X, AREA_Y, TABLE_Z
from robot_manipulator.sim.envs.reach import HOME_ARM
from robot_manipulator.vision.workspace import WorkspaceCamera

LAG_STOP = 0.012  # m the fingertip may fall further behind the command before a move stops
HOVER = 0.002  # m between fingers and table while the jaws close on a small thing
SINK = 0.01  # m/s towards that height
SWING = 0.8  # rad of jaw closing looked ahead
DELAY = 0.2  # s a servo may trail its command in free motion
SPEED = (5.0, 150.0)  # mm/s
X, Y, Z = (0.12, 0.36), (-0.20, 0.20), (0.002, 0.20)  # m, allowed fingertip box, z above the table
GAP = 40.0  # mm of jaw gap per rad: slope of rig.scripted.GRIP_TABLE, 24 mm cube reads -0.59
SWING_Z = 0.055  # m above the table the fingertip must keep during a joint-space swing
FRAME_EVERY = 5  # control ticks per picture while moving

GOAL = "Pick up the black cube and put it down on the ring marked 2."


class OffsetServos:
    """A backend whose encoders are a little off, as after a hand calibration: the servo drives what
    it reads to the command, so the joint itself ends up ``bias`` away."""

    def __init__(self, backend, bias):
        self._backend, self._bias = backend, bias

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def read(self):
        state = self._backend.read()
        return {**state, "q": state["q"] + self._bias}

    def command(self, q):
        return self._backend.command(np.asarray(q) - self._bias)


class SimScene:
    """The cube twin (`sim.envs.cube_place`) with its motor, friction and camera errors."""

    def __init__(
        self, seed: int = 0, max_vel: float = 1.0, fault: dict | None = None, thing=None,
        twin: str = "train",
    ):  # fmt: skip
        from robot_manipulator.sim.train_cube import make_env

        self.env = make_env(twin, seed, thing=thing)
        # What a study makes wrong without telling the driver: friction and grip_force ranges as in
        # CubeDR, camera_mm = the workspace camera was nudged sideways, bump_mm = someone pushes the
        # cube once, the first time the fingertip comes down to it, wrist_mm = the wrist camera was
        # knocked sideways, in its picture's right and up directions. post_mm: a fixed post halfway
        # between cube and ring, which are then at least so far apart. slide: "place" or "cube" goes
        # round in a circle (`slide_mm` radius, `slide_speed` mm/s) until the cube is let go, or
        # until a finger touches it. elbow_deg: the elbow stands so far from where its encoder says
        # (deg, on top of the ordinary calibration error), which is mostly a height error.
        fault = dict(fault or {})
        apart = 1e-3 * fault.pop("post_mm", 0.0)
        self.slide, self.clock = fault.pop("slide", None), 0
        radius = 1e-3 * fault.pop("slide_mm", 40.0)
        self._turn = 1e-3 * fault.pop("slide_speed", 20.0) / radius / HZ  # rad per tick
        elbow = np.radians(fault.pop("elbow_deg", 0.0))
        shift = 1e-3 * np.array(fault.pop("camera_mm", (0.0, 0.0)))
        self.bump = 1e-3 * np.array(fault.pop("bump_mm", (0.0, 0.0)))
        knock = 1e-3 * np.array(fault.pop("wrist_mm", (0.0, 0.0)))
        self.env.dr = replace(self.env.dr, **fault)
        self.env.reset(seed=seed)
        self.touched, self.post = False, None
        if apart:
            self._stand_post(seed, apart)
        if self.slide:
            start = self.env.place if self.slide == "place" else self.env.cube()[:2]
            middle = np.array([np.mean(AREA_X), np.mean(AREA_Y)]) - start
            self._spoke = -radius * middle / np.linalg.norm(middle)
            self._hub = start - self._spoke
        shift = shift - self.env.shared  # plus this scene's ordinary calibration error
        self.env.model.cam_pos[self.env.model.camera("workspace_cam").id][:2] += shift
        wrist = self.env.model.camera("wrist_cam").id
        axes = np.zeros(9)
        mujoco.mju_quat2Mat(axes, self.env.model.cam_quat[wrist])
        self.env.model.cam_pos[wrist] += axes.reshape(3, 3)[:, :2] @ knock
        self.cam = WorkspaceCamera.from_config()
        self._shift = shift
        self.place_px = self.cam.project([[*(self.env.place - shift), TABLE_Z]])[0]
        self.env._bias_q[2] += elbow
        servos = OffsetServos(self.env.be, self.env._bias_q)
        self.arm = RigArm(live=False, backend=servos, max_vel=max_vel)
        self.top, self._wrist, self.press = self.env.cube()[2], None, 0.0

    def _stand_post(self, seed, apart, radius=0.01, height=0.07):
        rng, spots = np.random.default_rng([seed, 1]), np.zeros((2, 2))
        while np.linalg.norm(spots[0] - spots[1]) < apart:
            spots = np.c_[rng.uniform(*AREA_X, 2), rng.uniform(*AREA_Y, 2)]
        self.env.reset(seed=seed, options=dict(cube=spots[0], place=spots[1]))
        m = self.env.model
        i = self._post = m.geom("post").id
        self.env.data.mocap_pos[0] = [*spots.mean(0), TABLE_Z + height / 2]
        m.geom_size[i, :2] = radius, height / 2
        m.geom_rbound[i] = np.hypot(radius, height / 2)
        m.geom_contype[i] = m.geom_conaffinity[i] = 1
        b = m.geom_bodyid[i]  # MuJoCo checks the body's mask, set when built, before the geom's
        m.body_contype[b] = m.body_conaffinity[b] = 1
        m.geom_rgba[i, 3] = 1
        # where the camera would put it, with this scene's calibration error
        self.post = dict(xy=spots.mean(0) + self.env.shared, radius=radius, height=height)

    def pictures(self) -> dict:
        return {"workspace": self.env.photo(self.cam), "wrist": self.wrist()}

    def wrist(self) -> np.ndarray:
        m, d = self.env.model, self.env.data
        if self._wrist is None:
            self._wrist = mujoco.Renderer(m, 360, 480)
        mujoco.mj_forward(m, d)
        self._wrist.update_scene(d, camera="wrist_cam")
        return self._wrist.render()

    def tick(self):
        self.top = max(self.top, self.env.cube()[2])
        self.press = max(self.press, self._pressing())
        if self.slide:
            self._slide()
        if self.post and not self.touched:
            d = self.env.data
            self.touched = bool((d.contact.geom[: d.ncon] == self._post).any())
        if self.bump.any() and self.arm.tip()[2] - TABLE_Z < 0.045:
            a, away = self.env._qa, self.bump.copy()
            away *= np.where(self.env.cube()[:2] + away > (0.29, 0.13), -1, 1)  # stay on the table
            self.env.data.qpos[a : a + 2] += away
            self.bump[:] = 0

    def _pressing(self) -> float:
        """Force of the arm on the table (N)."""
        m, d, total, f = self.env.model, self.env.data, 0.0, np.zeros(6)
        for i in range(d.ncon):
            a, b = (m.geom_bodyid[g] for g in d.contact.geom[i])
            if 0 in (a, b) and max(a, b) != m.body("cube").id:
                mujoco.mj_contactForce(m, d, i, f)
                total += f[0]
        return total

    def _held(self) -> bool:
        m, d = self.env.model, self.env.data
        pairs = [{m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} for c in d.contact[: d.ncon]]
        fingers = {m.body(f"pinc_{s}_{p}").id for s in ("left", "right") for p in ("finger", "arm")}
        return any(m.body("cube").id in p and p & fingers for p in pairs)

    def _slide(self):
        lifted = self.top > TABLE_Z + self.env.side / 2 + 0.03
        if self._held() if self.slide == "cube" else lifted and not self._held():
            self.slide = None  # it stays where it is from now on
            return
        self.clock += 1
        a = self.clock * self._turn
        c, s = np.cos(a), np.sin(a)
        spoke = np.array([[c, -s], [s, c]]) @ self._spoke
        if self.slide == "place":
            self.env.place = self._hub + spoke
            self.place_px = self.cam.project([[*(self.env.place - self._shift), TABLE_Z]])[0]
        else:
            d, i, j = self.env.data, self.env._qa, self.env._da
            d.qpos[i : i + 2] = self._hub + spoke
            d.qvel[j : j + 2] = self._turn * HZ * np.array([-spoke[1], spoke[0]])

    def judge(self) -> dict:
        """The simulator's own check. The caller sees it only after saying it is done."""
        env = self.env
        cube, rest = env.cube(), TABLE_Z + env.side / 2
        err = 1e3 * float(np.linalg.norm(cube[:2] - env.place))
        held = self._held()
        return dict(
            success=bool(err < 20 and abs(cube[2] - rest) < 0.004 and not held),
            error_mm=round(err, 1),
            released=not held,
            lifted_mm=round(1e3 * (self.top - rest), 1),
            press_n=round(self.press, 1),
            **({"touched_post": self.touched} if self.post else {}),
        )


class LiveScene:
    """The real arm of a running supervised session, with the bench cameras."""

    def __init__(self, panel, feeds, place_px):
        self.panel, self.feeds, self.arm = panel, feeds, panel.arm
        self.cam = WorkspaceCamera.from_config()
        self.place_px = place_px
        if self.arm is None or panel.aborted:
            raise RuntimeError("No running supervised session. Operator inspection required.")

    def pictures(self) -> dict:
        out = {}
        for name in ("workspace", "wrist"):
            jpeg = self.feeds[f"/{name}.jpg"].snapshot()
            if jpeg:
                out[name] = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR_RGB)
        return out

    def tick(self):
        if self.panel.aborted:
            raise RuntimeError("Stopped. Torque remains on. Inspect the arm.")

    def judge(self) -> dict:
        return {}


class Session:
    """One episode on a scene: an arm, a calibrated workspace camera, pictures and a judge."""

    def __init__(self, scene, on_frame=None):
        self.scene, self.arm, self.cam, self.on_frame = scene, scene.arm, scene.cam, on_frame
        self.pitch = float(self.arm.ik.task(self.arm.cmd)[3])  # rad, pi/2 = straight down
        self.done, self.ticks, self.stopped = False, 0, False
        self.fingers = Fingers(self.arm.fk)
        # RigArm takes the measured pose as its first command, and the arm then sags a little under
        # its weight. Let that happen first, or the first move reads it as resistance.
        for _ in range(25):
            self._tick(self.arm.cmd)
        self.ticks = 0

    # ------------------------------------------------------------ what the caller sees
    def pictures(self) -> dict:
        views = {k: v[:, :, ::-1].copy() for k, v in self.scene.pictures().items()}
        spot = tuple(int(round(v)) for v in self.scene.place_px)
        cv2.circle(views["workspace"], spot, 9, (40, 170, 40), 2)
        cv2.putText(views["workspace"], "2", (spot[0] + 12, spot[1] + 5), 0, 0.5, (40, 170, 40), 2)
        return {
            k: cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
            for k, v in views.items()
        }

    def state(self, **extra) -> dict:
        tip, cmd = self.arm.tip(), self.arm.tip(self.arm.cmd)
        return dict(
            tip_mm=[round(1e3 * v, 1) for v in (tip[0], tip[1], tip[2] - TABLE_Z)],
            pitch_deg=round(np.degrees(self.pitch)),
            turn_deg=round(np.degrees(jaw_angle(self.arm, self.arm.cmd)) % 180),
            jaw_gap_mm=round(max(0.0, -self.arm.q[5]) * GAP, 1),
            jaw_blocked=bool(self.arm.cmd[5] - self.arm.q[5] > 0.1),
            strain_mm=round(1e3 * float(np.linalg.norm(tip - cmd)), 1),
            **extra,
        )

    # ------------------------------------------------------------ driving
    def _tick(self, q):
        if self.stopped:
            raise RuntimeError("Stopped. The arm holds its position. Reset to start again.")
        self.arm.step(q)
        self.scene.tick()
        self.ticks += 1
        if self.on_frame and self.ticks % FRAME_EVERY == 0:
            self.on_frame(self.pictures())

    def _follow(self, q):
        """Tick until the command has reached ``q``, however low the joint speed cap is."""
        q = np.clip(q, self.arm.lo, self.arm.hi)
        for _ in range(1500):
            self._tick(q)
            if np.allclose(self.arm.cmd, q):
                return
        raise RuntimeError("A waypoint was not reached in 30 s.")

    def _here(self) -> np.ndarray:
        """The fingertip position that relative moves start from."""
        return self.arm.tip(self.arm.cmd)

    def _behind(self, told) -> float:
        """How far the fingertip is from the nearest recent command (m)."""
        return float(np.linalg.norm(np.array(told) - self.arm.tip(), axis=1).min())

    def move(self, goal, pitch=None, turn=None, speed=60.0) -> str:
        """Straight fingertip line, or a swing when a line is impossible and both ends are high.
        Returns arrived | resistance | unreachable: <why>."""
        arm, start = self.arm, self.arm.tip(self.arm.cmd)
        swing, seen = None, False
        for ph in [np.radians(pitch)] if pitch is not None else [self.pitch, *PITCHES]:
            roll = float(arm.cmd[4]) if turn is None else roll_for(arm, goal, ph, np.radians(turn))
            last = None if roll is None else arm.ik.solve(goal, ph, roll, seed=arm.cmd, margin=0.05)
            if last is None:
                continue
            seen = True
            path = self._line(start, goal, ph, roll, speed)
            if path is not None:
                break
            if swing is None:
                swing = (self._swing(last), ph)
        else:
            if not seen:
                hint = "" if pitch is None else " at this pitch, leave pitch out"
                return "unreachable: no arm pose puts the fingertip there" + hint
            path, ph = swing
            if path is None:
                return "unreachable: no straight line from here, go up to 80 mm or more first"
        told = deque([start], maxlen=int(HZ * DELAY))
        lag0 = self._behind(told)
        for k, q in enumerate(path):
            self._follow(q)
            told.append(arm.tip(arm.cmd))
            # behind every recent command, not only the newest: slow motors are no obstacle
            if self._behind(told) - lag0 > LAG_STOP:
                hold = arm.q.copy()  # let go of the strain instead of pushing on
                hold[5] = arm.cmd[5]
                for _ in range(15):
                    self._tick(hold)
                self.pitch += (k + 1) / len(path) * (ph - self.pitch)
                return "resistance"
        for _ in range(20):
            self._tick(path[-1])
        self.pitch = float(ph)
        return "arrived"

    def _line(self, start, goal, ph, roll, speed):
        """Joint waypoints along the straight line, tool angle and roll changing on the way."""
        roll0 = float(self.arm.cmd[4])
        turning = max(abs(ph - self.pitch), abs(roll - roll0))  # rad
        n = max(2, int(HZ * max(np.linalg.norm(goal - start) / (speed / 1e3), turning / 0.7)))
        path, q = [], self.arm.cmd.copy()
        for s in np.linspace(0, 1, n + 1)[1:]:
            p, r = start + s * (goal - start), roll0 + s * (roll - roll0)
            want = self.pitch + s * (ph - self.pitch)
            for off in np.radians([0, -4, 4, -8, 8, -14, 14, -20, 20]) if s < 1 else [0]:
                new = self.arm.ik.solve(p, want + off, r, seed=q, margin=0.05)
                if new is not None and np.abs(new[:5] - q[:5]).max() < 0.25:
                    break
            else:
                return None
            new[5] = self.arm.cmd[5]
            path.append(new)
            q = new
        return path

    def _swing(self, last):
        """Joint-space path to ``last``, or None if the fingertip would come low on the way."""
        last = np.r_[last[:5], self.arm.cmd[5]]
        n = max(2, int(HZ * np.abs(last - self.arm.cmd).max() / 0.8))
        path = np.linspace(self.arm.cmd, last, n + 1)[1:]
        low = min(self.arm.tip(q)[2] for q in path[::5]) - TABLE_Z
        return None if low < SWING_Z else list(path)

    def aside(self) -> str:
        """Raise the wrist, swing to the side, so the camera sees the table (`RigArm.observe`)."""
        if self.arm.tip(self.arm.cmd)[2] - TABLE_Z < SWING_Z:
            return "unreachable: go up to 80 mm or more first"
        home = np.r_[HOME_ARM, self.arm.cmd[5]]
        lifted, raised, over, side = self.arm.cmd.copy(), home.copy(), home.copy(), home.copy()
        # the wrist goes up first, wherever the arm is: at HOME the fingers hang lower than here
        lifted[3] = raised[3] = over[3] = WRIST_UP
        over[0] = side[0] = OBS_PAN
        for goal in (lifted, raised, over, side):
            self._follow(goal)
        for _ in range(20):
            self._tick(side)
        self.pitch = float(self.arm.ik.task(self.arm.cmd)[3])
        return "arrived"

    def grip(self, width=None) -> str:
        q = self.arm.cmd.copy()
        q[5] = GRIP_CLOSED if width is None else max(GRIP_OPEN, -width / GAP)
        self._follow(q)
        for _ in range(40):
            self._tick(q)
        return "closed" if width is None else "opened"

    def close_low(self) -> str:
        """Close with the fingers `HOVER` above the table, by the encoders, whatever the hand was
        told before. Motors that stick stop millimetres short, and jaws that high meet the upper
        half of a small thing and squeeze it out. Never commands more than `LAG_STOP` below the
        hand, and does not feel for the table: a stiff arm presses hard within a millimetre."""
        arm, last, point = self.arm, self.arm.cmd.copy(), self.arm.tip(self.arm.cmd)
        pitch, roll, there, shut = float(last[1:4].sum()), float(last[4]), 0, 0
        for k in range(600):
            tip, now = arm.tip()[2], arm.q[5]
            # the fingers swing on an arc: keep clear for where they are and where they come next
            swing = [now] if shut > 40 else np.linspace(now, min(now + SWING, GRIP_CLOSED), 4)
            drop = max(self.fingers.drop(np.r_[arm.q[:5], g]) for g in swing)
            high = tip - TABLE_Z - HOVER - drop
            if high > 0.0005 and point[2] > tip - LAG_STOP:
                point[2] -= SINK / HZ
            elif high < -0.001:
                point[2] += SINK / HZ
            there += abs(high) < 0.001
            if not shut and (there > 5 or k > 250 or (k > 40 and point[2] <= tip - LAG_STOP)):
                shut = 1
                point[2] = max(point[2], tip - 0.002)  # let go of the strain, friction holds
            if shut:
                shut += 1
                point[2] = max(point[2], tip - LAG_STOP / 2)
            q = arm.ik.solve(point, pitch, roll, seed=last, margin=0.0)
            if q is not None and np.abs(q[:5] - last[:5]).max() < 0.05:
                last = q.copy()
            self._tick(np.r_[last[:5], GRIP_CLOSED if shut else arm.cmd[5]])
            if shut > 90:
                break
        return "closed"

    # ------------------------------------------------------------ commands
    def command(self, c: dict) -> dict:
        do = c.get("do")
        extra = set(c) - {"do", "why"}
        allowed = {
            "look": set(),
            "aside": set(),
            "where": {"px", "height"},
            "move": {"x", "y", "z", "by", "turn", "pitch", "speed"},
            "grip": {"width", "close", "low"},
            "done": {"ok"},
        }
        if do not in allowed:
            raise ValueError(f"Unknown command. Use one of: reset, {', '.join(allowed)}.")
        if extra - allowed[do]:
            raise ValueError(f"Unknown fields: {', '.join(sorted(extra - allowed[do]))}.")
        if self.done and do in ("move", "grip", "aside", "done"):
            raise ValueError("Episode finished. Reset to start another.")
        if do == "look":
            return self.state(goal=GOAL, place_px=[round(float(v)) for v in self.scene.place_px])
        if do == "aside":
            return self.state(result=self.aside())
        if do == "where":
            px, h = np.asarray(c["px"], float), _number(c.get("height", 0), 0, 200)
            if px.shape != (2,) or not np.all((px >= 0) & (px < self.cam.size)):
                raise ValueError("px must be [u, v] inside the 640 x 480 picture.")
            p = self.cam.pixel_to_plane([px], TABLE_Z + h / 1e3)[0]
            return dict(x=round(1e3 * p[0], 1), y=round(1e3 * p[1], 1), height=h)
        if do == "move":
            goal = self._here() - [0, 0, TABLE_Z]
            if "by" in c:
                by = [_number(v, -200, 200) for v in c["by"]]
                if len(by) != 3 or {"x", "y", "z"} & set(c):
                    raise ValueError("Use either by: [dx, dy, dz] or x, y, z.")
                goal = goal + np.array(by) / 1e3
            for i, k in enumerate("xyz"):
                if k in c:
                    goal[i] = _number(c[k], -500, 500) / 1e3
            for v, k, (lo, hi) in zip(goal, "xyz", (X, Y, Z)):
                if not lo - 1e-9 <= v <= hi + 1e-9:
                    raise ValueError(f"{k} must stay within {1e3 * lo:.0f} to {1e3 * hi:.0f} mm.")
            pitch = None if c.get("pitch") is None else _number(c["pitch"], 0, 100)
            turn = None if c.get("turn") is None else _number(c["turn"], -360, 360)
            result = self.move(
                goal + [0, 0, TABLE_Z], pitch, turn, _number(c.get("speed", 60), *SPEED)
            )
            return self.state(result=result)
        if do == "grip":
            if ("width" in c) == bool(c.get("close")):
                raise ValueError("Use either width in mm or close: true.")
            if c.get("low"):
                if not c.get("close"):
                    raise ValueError("low goes with close: true.")
                if not isinstance(self.scene, SimScene):
                    raise ValueError("low is for the twin only until the real table is measured.")
                return self.state(result=self.close_low())
            result = self.grip(None if c.get("close") else _number(c["width"], 0, GAP * -GRIP_OPEN))
            return self.state(result=result)
        if "ok" in c and (isinstance(self.scene, SimScene) or not isinstance(c["ok"], bool)):
            raise ValueError("ok is true or false, and only for the real arm.")
        self.done = True
        reply = self.judge()
        return {**reply, "success": c["ok"]} if "ok" in c else reply

    def judge(self) -> dict:
        for _ in range(25):
            self._tick(self.arm.cmd)
        return {**self.scene.judge(), "seconds": round(self.ticks / HZ, 1)}


def _number(v, lo, hi) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
        raise ValueError(f"Expected a number from {lo:g} to {hi:g}.")
    return float(v)


class Teleop:
    """Runs the session on its own thread (rendering needs that); keeps the log and pictures."""

    def __init__(
        self, folder=REPO / "runs" / "teleop", panel=None, feeds=None, fault=None, mpc=False
    ):
        if mpc and panel is not None:
            raise ValueError("The MPC mover has only been tested in the twin.")
        self.panel, self.feeds, self.fault, self.mpc = panel, feeds, fault, mpc
        self.folder, self.session, self.log = folder, None, None
        self.frames, self.history = {}, []
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lock = threading.Lock()

    def command(self, c: dict) -> dict:
        if c.get("do") == "stop":
            if self.panel is not None:
                self.panel.aborted = True
            if self.session is not None:
                self.session.stopped = True
            return {"result": "stopped"}
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("The arm is still moving. Wait for the previous reply.")
        try:
            return self.pool.submit(self._run, c).result()
        finally:
            self.lock.release()

    def close(self):
        """Free the renderer on the thread that made it."""
        self.pool.submit(setattr, self, "session", None).result()
        self.pool.shutdown()

    def _run(self, c: dict) -> dict:
        if c.get("do") == "reset":
            live = self.panel is not None
            if set(c) - {"do", "why", "place_px" if live else "seed"}:
                raise ValueError("reset takes place_px on the real arm, a seed in the twin.")
            if live:
                u, v = c.get("place_px", (-1, -1))
                tag = "live"
                px = [_number(u, 0, 639), _number(v, 0, 479)]
                scene = LiveScene(self.panel, self.feeds, px)
            else:
                seed = int(_number(c.get("seed", 0), 0, 1e6))
                scene, tag, c = (
                    SimScene(seed, fault=self.fault),
                    f"cube-{seed}",
                    {**c, "seed": seed},
                )
            kind = Session
            if self.mpc:
                from robot_manipulator.assistant.mpc import MpcSession as kind
            self.session = kind(scene, None if live else self.frames.update)
            self.folder.mkdir(parents=True, exist_ok=True)
            self.log = self.folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}.jsonl"
            self.history = []
            reply = self.session.command({"do": "look"})
        else:
            if self.session is None:
                raise ValueError("Start with a reset.")
            try:
                reply = self.session.command(c)
            except RuntimeError as exc:  # a guard or Stop: keep the failure, it is the useful row
                self._save(c, {"error": str(exc)})
                if self.panel is not None:
                    self.panel.aborted = True
                raise
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Missing or malformed field: {exc}") from exc
        self._save(c, reply)
        return reply

    def _save(self, c, reply):
        self.frames.update(self.session.pictures())
        n = len(self.history)
        if c["do"] not in ("look", "where") and "workspace" in self.frames:
            folder = self.log.with_suffix("")
            folder.mkdir(exist_ok=True)
            for name, jpeg in self.frames.items():
                (folder / f"{n:03d}-{name}.jpg").write_bytes(jpeg)
        self.history.append({"n": n, "command": c, "reply": reply})
        with self.log.open("a") as f:
            f.write(json.dumps(self.history[-1]) + "\n")
