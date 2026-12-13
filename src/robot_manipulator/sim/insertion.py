"""Controlled peg-in-hole on the SO-101 twin: which error sources move the 1 mm / 2 mm line?

    uv run insertion-study smoke                    # one perfect insertion per clearance
    uv run insertion-study sweep --n 40             # success vs clearance, per error factor

A square peg is fixed at the fingertip along the tool axis (no grasp: only the arm's accuracy
matters), and a square hole with an exact diametral clearance (+ optional chamfer) sits on the
table. A scripted straight-down insertion uses the closed-form IK. Error sources, each with the
value measured on the real arm (2026-10-18..20), are switched on one at a time and together:

- ``deadband``: each joint stops short of its command on the side it came from (play operator,
  real: ~2 deg on lift/elbow; P/D servo loop with I = 0 against gearbox friction)
- ``lag``: commands reach the joints late (real: 68 ms vs 17 ms nominal twin)
- ``soft``: servo stiffness instead of the stiff Menagerie actuator (real: ~18 N.m/rad lift)
- ``perception``: the hole is located with a random error (real overhead camera: ~1 mm/px,
  board pose vs the arm: 2-9 mm)
- ``trim``: the settle trim (software integral action, bounded +-4 deg) on top, kept on
  through the slow descent
- ``search``: the classical baseline for perception error - on contact (the commanded descent
  keeps going, the peg doesn't), hold the press and run an Archimedean spiral around the
  estimated hole until the peg drops (no force sensor: contact and the drop are read from the
  joint encoders, as on the real arm)

Success = the peg reaches ``DEPTH_M`` into the hole within the time limit.
"""

from __future__ import annotations

import json
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
import typer

from robot_manipulator.eval.stats import mcnemar_p, wilson  # noqa: F401 (re-exported)
from robot_manipulator.sim.model import (
    ASSET_DIR,
    JOINTS,
    joint_dof_adr,
    joint_qpos_adr,
    joint_ranges,
)

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "runs" / "insertion"
TABLE_Z = -0.0275
PEG_SIDE = 0.012  # m, square peg
PEG_LEN = 0.025  # m beyond the fingertip (straight down needs wrist_flex <= 95 deg: keep it low)
HOLE_H = 0.02  # fixture height above the table
DEPTH_M = 0.012  # success: peg bottom this far below the hole top
# Stiff contacts: with MuJoCo's defaults (5 ms, solref 0.02) a position-controlled arm pushes the
# peg 2-4 mm into the walls and "inserts" through them. 1 ms + solref 2 ms keeps penetration
# under 0.1 mm and agrees with 0.5 ms (checked 2026-10-20). Every episode reports its penetration.
TIMESTEP = 0.001
CONTACT_SOLREF = [0.002, 1.0]
CONTACT_SOLIMP = [0.99, 0.999, 0.0005, 0.5, 2.0]
MAX_PEN_MM = 0.2  # an episode deeper than this is a physics failure, not a result
FRICTION = 0.35  # printed PLA on PLA; MuJoCo's default 1.0 jams a 45 deg chamfer
HOLE_XY = np.array([0.22, 0.0])
HZ = 50.0
# spiral search: pitch <= the smallest diametral clearance studied, so no pass skips the hole
SEARCH_PITCH = 0.0005  # m between turns
SEARCH_SPEED = 0.005  # m/s along the spiral
SEARCH_R_MAX = 0.0035  # m
SEARCH_S = 10.0  # s, give up after
SEARCH_XY_GAIN = 0.1  # per tick, lateral integral during the search (0 = open loop)
SEARCH_PRESS = 0.0005  # m below the contact height (command frame): sets the normal force
CONTACT_BAND = 0.002  # m above the fixture top (known from CAD) where a stall is contact
SEARCH_DROP = 0.0005  # m below the contact height = found the hole
# peck search (compliant arms: in sliding contact friction pins the peg and the soft wrist tilts
# it instead of moving it): lift, move in free air, lower, look for a drop; grid <= clearance
PECK_GRID = 0.0008  # m
PECK_HOVER = 0.002  # m above the contact height while moving
PECK_PROBE = 0.0015  # m pushed past the surface height at each point
PECK_TOL = 0.0004  # m, measured peg within this of the grid point (3 ticks) before lowering
PECK_CLEAR = 0.0003  # m risen above the contact height = off the surface
PECK_SPEED = 0.02  # m/s for lift and move
PECK_LOWER_SPEED = 0.005  # m/s: a fast Cartesian descent curves (the joints lag unequally)
PECK_WAIT = 4  # ticks to settle before lowering, and at the bottom
STALL_WINDOW_S = 0.2  # contact = command fell >= 1.5 mm in this window, peg < 0.3 mm
ROLL = np.radians(-80.0)

app = typer.Typer(add_completion=False, help=__doc__)


@dataclass
class Factors:
    deadband_deg: float = 0.0  # per arm joint (lift/elbow/wflex), play-operator half width
    lag_ticks: int = 0  # extra command delay at 50 Hz (68 ms ~ 3 ticks beyond the twin's own)
    soft: bool = False  # servo-like stiffness (kp scaled to the measured ~18 N.m/rad)
    perception_mm: float = 0.0  # std of the error in the estimated hole position (x, y)
    trim: bool = False  # settle trim before the final descent
    trim_descent: bool = True  # keep the trim running during the descent (else frozen)
    # model-based command correction (correct the action labels through the identified servo
    # model instead of closing a loop): gravity feedforward q_cmd = q + tau_g(q) / k_est and play
    # compensation (overshoot by b_est in the approach direction). k_est = k * model_scale,
    # b_est = b * model_scale; 0 = off, 1 = exact model, 0.7 / 1.3 = 30 % wrong.
    model_scale: float = 0.0
    chamfer_mm: float = 0.0
    search: str = ""  # on contact: "slide" (spiral, pressing) or "peck" (lift, move, lower)
    tags: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- scene
def build(
    clearance_mm: float,
    chamfer_mm: float = 0.0,
    hole_xy=HOLE_XY,
    yaw_deg: float | None = None,
    friction: float = FRICTION,
    cameras: dict[str, tuple] | None = None,
) -> mujoco.MjModel:
    """Scene with the hole turned to the peg's yaw at the insertion pose (``peg_yaw``): the wrist
    roll and pan turn the square peg ~7 deg off the table axes, which alone needs ~1.4 mm of
    clearance. ``yaw_deg`` overrides it (e.g. to study misalignment)."""
    if yaw_deg is None:
        yaw_deg = peg_yaw(hole_xy)
    spec = mujoco.MjSpec.from_file(str(ASSET_DIR / "scene_pinc.xml"))
    spec.option.timestep = TIMESTEP
    # peg on the fingertip, colliding only with the fixture (contype/conaffinity bit 2)
    pinc = spec.body("pinc_base")
    peg = pinc.add_geom()
    peg.name = "peg"
    peg.type = mujoco.mjtGeom.mjGEOM_BOX
    tip_x = 0.1241  # closed fingertip along the tool axis (calib.extrinsics.TipFK)
    peg.pos = [tip_x + PEG_LEN / 2, 0.0, -0.005]
    peg.size = [PEG_LEN / 2, PEG_SIDE / 2, PEG_SIDE / 2]
    peg.contype, peg.conaffinity = 2, 0
    peg.rgba = [0.9, 0.5, 0.1, 1]
    peg.mass = 0.005
    peg.friction = [friction, 0.005, 0.0001]
    peg.solref, peg.solimp = CONTACT_SOLREF, CONTACT_SOLIMP
    # square hole from four walls; side = peg + clearance
    half_hole = (PEG_SIDE + clearance_mm / 1000) / 2
    wall_t, outer = 0.02, half_hole + 0.02
    ch = chamfer_mm / 1000
    body = spec.worldbody.add_body()
    body.name = "fixture"
    body.pos = [hole_xy[0], hole_xy[1], 0]
    qz = np.zeros(4)
    mujoco.mju_axisAngle2Quat(qz, np.array([0.0, 0.0, 1.0]), np.radians(yaw_deg))
    body.quat = qz.tolist()
    for k, (dx, dy, sx, sy) in enumerate(
        (
            (half_hole + wall_t / 2, 0, wall_t / 2, outer),
            (-half_hole - wall_t / 2, 0, wall_t / 2, outer),
            (0, half_hole + wall_t / 2, half_hole, wall_t / 2),
            (0, -half_hole - wall_t / 2, half_hole, wall_t / 2),
        )
    ):
        h = HOLE_H - ch  # the chamfer ramp takes the top `ch` of the inner edge
        g = body.add_geom()
        g.name = f"wall{k}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = [dx, dy, TABLE_Z + h / 2]
        g.size = [sx, sy, h / 2]
        g.contype, g.conaffinity = 0, 2
        g.friction = [friction, 0.005, 0.0001]
        g.solref, g.solimp = CONTACT_SOLREF, CONTACT_SOLIMP
        g.rgba = [0.3, 0.3, 0.35, 1]
        if ch > 0:  # 45 deg ramp from the hole edge (height h) out to `ch` away (height H)
            r = body.add_geom()
            r.name = f"chamfer{k}"
            r.friction = [friction, 0.005, 0.0001]
            r.solref, r.solimp = CONTACT_SOLREF, CONTACT_SOLIMP
            r.type = mujoco.mjtGeom.mjGEOM_BOX
            out_dir = np.sign([dx, dy]) * (np.abs([dx, dy]) > 1e-9)
            edge = out_dir * half_hole
            mid = np.r_[edge + out_dir * ch / 2, TABLE_Z + h + ch / 2]
            t = 0.004
            n = np.r_[-out_dir / np.sqrt(2), 1 / np.sqrt(2)]  # ramp normal: into the hole, up
            r.pos = (mid - n * t).tolist()
            along = 0.5 * np.hypot(ch, ch)
            length = outer if abs(dx) > 1e-9 else half_hole
            r.size = [along, length, t] if abs(dx) > 1e-9 else [length, along, t]
            axis = [0, 1, 0] if abs(dx) > 1e-9 else [1, 0, 0]
            ang = np.radians(45) * (-np.sign(dx) if abs(dx) > 1e-9 else np.sign(dy))
            q = np.zeros(4)
            mujoco.mju_axisAngle2Quat(q, np.array(axis, float), ang)
            r.quat = q.tolist()
            r.contype, r.conaffinity = 0, 2
            r.rgba = [0.4, 0.4, 0.45, 1]
    for name, (pos, target, fovy) in (cameras or {}).items():  # fixed render cameras
        pos, target = np.asarray(pos, float), np.asarray(target, float)
        fwd = (target - pos) / np.linalg.norm(target - pos)
        x = np.cross(fwd, [0.0, 0.0, 1.0])
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
        y = np.cross(x, fwd)  # MuJoCo cameras look along -z with +y up
        R = np.column_stack([x, y, -fwd])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.flatten())
        spec.worldbody.add_camera(name=name, pos=pos.tolist(), quat=q.tolist(), fovy=float(fovy))
    return spec.compile()


_YAW_CACHE: dict[tuple, float] = {}


def peg_yaw(hole_xy=HOLE_XY) -> float:
    """The peg's yaw about the vertical (deg) when it sits straight down over ``hole_xy``."""
    key = tuple(np.round(hole_xy, 5))
    if key not in _YAW_CACHE:
        from robot_manipulator.ik.analytic import AnalyticIK
        from robot_manipulator.sim.model import apply_joint_couplings

        m = build(1.0, hole_xy=hole_xy, yaw_deg=0.0)
        d = mujoco.MjData(m)
        q = AnalyticIK().solve(np.r_[hole_xy, TABLE_Z + HOLE_H + PEG_LEN], np.pi / 2, ROLL)
        d.qpos[joint_qpos_adr(m, JOINTS)] = q
        apply_joint_couplings(m, d)
        mujoco.mj_forward(m, d)
        R = d.geom_xmat[m.geom("peg").id].reshape(3, 3)
        _YAW_CACHE[key] = float(np.degrees(np.arctan2(R[1, 1], R[0, 1])) - 90.0)
    return _YAW_CACHE[key]


# ---------------------------------------------------------------- plant + controller
class Plant:
    """MuJoCo arm + the measured imperfections between command and joint."""

    def __init__(self, model: mujoco.MjModel, f: Factors, rng) -> None:
        from robot_manipulator.sim.model import actuator_ids

        self.m, self.f, self.rng = model, f, rng
        self.d = mujoco.MjData(model)
        self.qadr = joint_qpos_adr(model, JOINTS)
        self.act = actuator_ids(model, JOINTS)
        self.n_sub = max(1, round(1 / (HZ * model.opt.timestep)))
        if f.soft:  # measured holding stiffness ~18 N.m/rad on the lift; P-scaled elsewhere
            for j, k in zip(range(5), (12.0, 18.0, 18.0, 12.0, 12.0)):
                a = self.act[j]
                scale = k / model.actuator_gainprm[a, 0]
                model.actuator_gainprm[a, 0] *= scale
                model.actuator_biasprm[a, 1] *= scale
        self.engaged = None  # play-operator output per joint
        self.pending: deque = deque()
        self.peg = model.geom("peg").id
        self.max_pen = 0.0  # deepest peg contact penetration seen (m)

    def reset(self, q0: np.ndarray) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] = q0
        self.d.ctrl[self.act] = q0
        mujoco.mj_forward(self.m, self.d)
        self.engaged = q0.copy()
        self.pending = deque(q0.copy() for _ in range(self.f.lag_ticks))

    def q(self) -> np.ndarray:
        return self.d.qpos[self.qadr].copy()

    def step(self, cmd: np.ndarray) -> None:
        cmd = np.asarray(cmd, float)
        if self.f.lag_ticks:
            self.pending.append(cmd)
            cmd = self.pending.popleft()
        b = np.radians(self.f.deadband_deg)
        out = cmd.copy()
        if b > 0:  # play operator on lift/elbow/wflex: output lags the command by up to b
            for j in (1, 2, 3):
                lo, hi = cmd[j] - b, cmd[j] + b
                self.engaged[j] = min(max(self.engaged[j], lo), hi)
                out[j] = self.engaged[j]
        self.d.ctrl[self.act] = out
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)
            for c in self.d.contact[: self.d.ncon]:
                if self.peg in (c.geom1, c.geom2):
                    self.max_pen = max(self.max_pen, -c.dist)

    def peg_bottom(self) -> np.ndarray:
        """Centre of the peg's far face (world)."""
        R = self.d.geom_xmat[self.peg].reshape(3, 3)
        return self.d.geom_xpos[self.peg] + R[:, 0] * PEG_LEN / 2


def _corrector(model, plant, f: Factors, q0: np.ndarray):
    """q -> command that lands on q under the identified servo model (or identity when off)."""
    if f.model_scale <= 0:
        return lambda q: q
    d = mujoco.MjData(model)
    dof = joint_dof_adr(model, JOINTS)[:5]
    k_est = model.actuator_gainprm[plant.act[:5], 0] * f.model_scale
    b_est = np.radians(f.deadband_deg) * f.model_scale
    state = {"last": np.asarray(q0, float).copy(), "dir": np.zeros(6)}

    def correct(q):
        q = np.asarray(q, float)
        d.qpos[plant.qadr] = q
        d.qvel[:] = 0.0
        mujoco.mj_forward(model, d)
        out = q.copy()
        out[:5] += d.qfrc_bias[dof] / k_est  # static: k (q_cmd - q) = tau_gravity
        moved = np.abs(q - state["last"]) > 1e-6
        state["dir"][moved] = np.sign(q - state["last"])[moved]
        state["last"] = q.copy()
        if b_est > 0:  # the play operator lags the command by b: lead it in the motion direction
            out[[1, 2, 3]] += b_est * state["dir"][[1, 2, 3]]
        return out

    return correct


def _peck_points(grid: float = PECK_GRID, r_max: float = SEARCH_R_MAX) -> np.ndarray:
    """Search offsets on a square grid around the estimate, nearest first (the centre is where
    the contact happened, so it is skipped)."""
    n = int(r_max / grid)
    g = np.array([(i * grid, j * grid) for i in range(-n, n + 1) for j in range(-n, n + 1)])
    r = np.linalg.norm(g, axis=1)
    keep = (r > 0) & (r <= r_max)
    order = np.lexsort((np.arctan2(g[keep, 1], g[keep, 0]), np.round(r[keep], 9)))
    return g[keep][order]


def run_episode(model, f: Factors, rng, hole_xy=HOLE_XY, trace: list | None = None) -> dict:
    """One scripted insertion. ``trace``: if a list, one row per descent tick is appended
    (t, phase, commanded tip xy/z, peg bottom xyz; world, m)."""
    from robot_manipulator.ik.analytic import AnalyticIK

    ik = AnalyticIK()
    plant = Plant(model, f, rng)
    lo, hi = joint_ranges(model, JOINTS)
    est = hole_xy + rng.normal(0, f.perception_mm / 1000, 2)  # where the arm *thinks* it is
    top = TABLE_Z + HOLE_H

    def tip_target(z_peg_bottom: float, xy) -> np.ndarray | None:
        # the IK point is the fingertip; the peg extends PEG_LEN below it (tool straight down)
        return ik.solve(np.r_[xy, z_peg_bottom + PEG_LEN], np.pi / 2, ROLL)

    start = tip_target(top + 0.02, est)
    if start is None:
        return {"ok": False, "reason": "unreachable"}
    plant.reset(np.clip(start, lo, hi))
    # settle above the hole (with trim: integral action until the joints sit on target)
    above = tip_target(top + 0.005, est)
    trim = np.zeros(6)
    correct = _corrector(model, plant, f, start)

    def trim_step(target: np.ndarray) -> None:
        """Settle trim (software integral action, as deployed): bounded, with a deadband."""
        nonlocal trim
        err = target - plant.q()
        act = np.abs(err) > np.radians(0.15)
        trim[act] += 0.08 * err[act]
        trim = np.clip(trim, -np.radians(4), np.radians(4))

    # settle above the hole until the arm stops moving (and, with trim, sits on target)
    q_prev = plant.q()
    for k in range(int(3.0 * HZ)):
        if f.trim:
            trim_step(above)
        plant.step(correct(above) + trim)
        q_now = plant.q()
        still = np.abs(q_now - q_prev)[:5].max() < np.radians(0.02)
        on_target = not f.trim or np.abs(above - q_now)[:5].max() < np.radians(0.2)
        if k > 10 and still and on_target:
            break
        q_prev = q_now
    lateral = float(np.linalg.norm(plant.peg_bottom()[:2] - hole_xy))
    # straight-down descent at 1 cm/s, Cartesian via per-tick IK; the trim stays on (bounded)
    z, xy, floor = top + 0.005, est.copy(), top - DEPTH_M - 0.005
    hist: deque = deque(maxlen=int(STALL_WINDOW_S * HZ))  # (z command, peg z, trim): stall test
    search, search_s, trim_on = None, 0.0, True
    for k in range(int((4.0 + (SEARCH_S if f.search else 0.0)) * HZ)):
        zb = plant.peg_bottom()[2]  # encoder FK: the sim's joints are the encoders
        if search is None:
            z = max(z - 0.01 / HZ, floor)
            hist.append((z, zb, trim.copy()))
            # a stall only counts near the fixture's known top height: reversing the joints at
            # the start of the descent takes up the play, and the peg also stops following then
            stalled = (
                len(hist) == hist.maxlen
                and hist[0][0] - z >= 0.0015
                and hist[0][1] - zb < 0.0003
                and zb < top + CONTACT_BAND
            )
            if f.search and stalled and search_s == 0.0:  # one search per episode
                # contact height in the command frame: peg z + the free-motion following offset
                # before contact. The trim goes back to its pre-contact value (it wound up
                # against the wall during the stall window).
                touch = zb + (hist[0][0] - hist[0][1])
                trim = hist[0][2].copy()
                search = {"k0": k, "z_contact": zb, "touch": touch, "theta": 0.0}
                search["corr"], search["pts"], search["i"] = np.zeros(2), _peck_points(), 0
                search["phase"], search["wait"] = "lift", 0
                z = touch - SEARCH_PRESS if f.search == "slide" else z
        else:
            elapsed = (k - search["k0"]) / HZ
            dropped = zb < search["z_contact"] - SEARCH_DROP
            done = (
                search["i"] >= len(search["pts"])
                if f.search == "peck"
                else SEARCH_PITCH * search["theta"] / (2 * np.pi) > SEARCH_R_MAX
            )
            if dropped or done or elapsed > SEARCH_S:
                search_s = max(elapsed, 1 / HZ)
                if not dropped:
                    break
                search, trim_on = None, True  # found it: carry on straight down from here
                hist.clear()
            elif f.search == "slide":  # z held (the press); trim frozen (it winds up in contact)
                trim_on = False
                search["theta"] += (
                    SEARCH_SPEED
                    / HZ
                    / max(SEARCH_PITCH * search["theta"] / (2 * np.pi), SEARCH_PITCH)
                )
                r = SEARCH_PITCH * search["theta"] / (2 * np.pi)
                want = est + r * np.array([np.cos(search["theta"]), np.sin(search["theta"])])
                # in contact the compliant arm walks the tip sideways: close the lateral loop
                # on the encoder FK (Cartesian integral in x, y only; the press stays open loop)
                if SEARCH_XY_GAIN > 0:
                    err = want - plant.peg_bottom()[:2]
                    search["corr"] = np.clip(search["corr"] + SEARCH_XY_GAIN * err, -0.005, 0.005)
                xy = want + search["corr"]
            else:  # peck: lift off, move in free air (the trim tracks there), lower, check drop
                # phases end on what the encoders say (a soft servo lags its command), with a
                # timeout each so the time budget stays honest
                step, ph = PECK_SPEED / HZ, search["phase"]
                search["wait"] += 1
                near = zb < search["z_contact"] + 0.0003  # back on the surface
                trim_on = not (ph == "lower" and near)  # the trim winds up against a contact
                if ph == "lift":
                    z = min(z + step, search["touch"] + PECK_HOVER)
                    if zb > search["z_contact"] + PECK_CLEAR or search["wait"] > 0.5 * HZ:
                        search["phase"], search["wait"], search["held"] = "move", 0, 0
                elif ph == "move":
                    goal = est + search["pts"][search["i"]]
                    d = goal - xy
                    n = float(np.linalg.norm(d))
                    xy = goal if n <= step else xy + d / n * step
                    ok = n <= step and np.linalg.norm(goal - plant.peg_bottom()[:2]) < PECK_TOL
                    search["held"] = search["held"] + 1 if ok else 0
                    if search["held"] >= 3 or search["wait"] > 0.6 * HZ:
                        search["phase"], search["wait"], search["held"] = "lower", 0, 0
                else:  # lower to the surface, then probe PECK_PROBE further: a drop = the hole
                    if near and "probe" not in search:
                        search["probe"] = z - PECK_PROBE
                    z = max(z - PECK_LOWER_SPEED / HZ, search.get("probe", search["touch"] - 0.004))
                    search["held"] = search["held"] + 1 if z <= search.get("probe", -1) else 0
                    if search["held"] > PECK_WAIT or search["wait"] > 2 * HZ:
                        search.pop("probe", None)
                        search["phase"], search["wait"] = "lift", 0
                        search["i"] += 1
        q = tip_target(z, xy)
        if q is None:
            break
        if f.trim and f.trim_descent and trim_on:
            trim_step(q)
        plant.step(correct(q) + trim)
        if trace is not None:
            phase = "descend" if search is None else search.get("phase", f.search)
            trace.append((k / HZ, phase, *xy, z, *plant.peg_bottom()))
        if plant.peg_bottom()[2] < top - DEPTH_M:
            pen = 1000 * plant.max_pen
            return {
                "ok": True,
                "lateral_mm": 1000 * lateral,
                "t": k / HZ,
                "pen_mm": pen,
                "search_s": search_s,
            }
    return {
        "ok": False,
        "reason": "search exhausted" if search_s and search is not None else "stuck",
        "lateral_mm": 1000 * lateral,
        "depth_mm": float(1000 * (top - plant.peg_bottom()[2])),
        "pen_mm": 1000 * plant.max_pen,
        "t": k / HZ,
        "search_s": search_s,
    }


FACTOR_SETS = {
    "ideal": Factors(),
    "deadband 2deg": Factors(deadband_deg=2.0),
    "deadband 2deg + trim": Factors(deadband_deg=2.0, trim=True),
    "lag 68ms": Factors(lag_ticks=3),
    "soft servo": Factors(soft=True),
    "soft + trim": Factors(soft=True, trim=True),
    "perception 1mm": Factors(perception_mm=1.0),
    "perception 2mm": Factors(perception_mm=2.0),
    "all (as measured)": Factors(deadband_deg=2.0, lag_ticks=3, soft=True, perception_mm=1.0),
    "all + trim": Factors(deadband_deg=2.0, lag_ticks=3, soft=True, perception_mm=1.0, trim=True),
    # correcting the action labels through the identified servo model vs closing a loop (trim)
    "actuation (soft+play+lag)": Factors(deadband_deg=2.0, lag_ticks=3, soft=True),
    "actuation + trim": Factors(deadband_deg=2.0, lag_ticks=3, soft=True, trim=True),
    "actuation + model": Factors(deadband_deg=2.0, lag_ticks=3, soft=True, model_scale=1.0),
    "actuation + model -30%": Factors(deadband_deg=2.0, lag_ticks=3, soft=True, model_scale=0.7),
    "actuation + model +30%": Factors(deadband_deg=2.0, lag_ticks=3, soft=True, model_scale=1.3),
    "actuation + model -20%": Factors(deadband_deg=2.0, lag_ticks=3, soft=True, model_scale=0.8),
    "actuation + model -10%": Factors(deadband_deg=2.0, lag_ticks=3, soft=True, model_scale=0.9),
    "actuation + model +10%": Factors(deadband_deg=2.0, lag_ticks=3, soft=True, model_scale=1.1),
    "actuation + model +20%": Factors(deadband_deg=2.0, lag_ticks=3, soft=True, model_scale=1.2),
    "actuation + model + trim": Factors(
        deadband_deg=2.0, lag_ticks=3, soft=True, model_scale=1.0, trim=True
    ),
    "all + model": Factors(
        deadband_deg=2.0, lag_ticks=3, soft=True, perception_mm=1.0, model_scale=1.0
    ),
    # does a chamfer need lateral give, and does the trim cancel it during the descent?
    "perception 1mm + soft + trim": Factors(soft=True, perception_mm=1.0, trim=True),
    "perception 1mm + soft + settle-only trim": Factors(
        soft=True, perception_mm=1.0, trim=True, trim_descent=False
    ),
    "all + settle-only trim": Factors(
        deadband_deg=2.0, lag_ticks=3, soft=True, perception_mm=1.0, trim=True, trim_descent=False
    ),
    # classical baseline for perception error: spiral search on contact
    "perception 1mm + slide search": Factors(perception_mm=1.0, search="slide"),
    "perception 1mm + peck search": Factors(perception_mm=1.0, search="peck"),
    "perception 2mm + peck search": Factors(perception_mm=2.0, search="peck"),
    "perception 1mm + soft + trim + peck search": Factors(
        soft=True, perception_mm=1.0, trim=True, search="peck"
    ),
    "all + trim + slide search": Factors(
        deadband_deg=2.0, lag_ticks=3, soft=True, perception_mm=1.0, trim=True, search="slide"
    ),
    "all + trim + peck search": Factors(
        deadband_deg=2.0, lag_ticks=3, soft=True, perception_mm=1.0, trim=True, search="peck"
    ),
}


def _cell(job: tuple) -> list[tuple[bool, float, float]]:
    """Episodes ``idx`` of one cell. Episode i always draws from rng([seed, i]): paired across
    rows, chamfers and sweeps, and independent of how the work is split over processes."""
    f, clearance, chamfer, friction, seed, idx = job
    model = build(clearance, chamfer, friction=friction)
    res = [run_episode(model, f, np.random.default_rng([seed, i])) for i in idx]
    return [(bool(r["ok"]), float(r.get("pen_mm", 0.0)), float(r.get("t", 0.0))) for r in res]


def run_cell(f: Factors, clearance, chamfer, friction, n, seed, pool) -> list[tuple]:
    """(ok, deepest penetration mm, descent time s) per episode."""
    chunks = [list(range(n))[k :: os.cpu_count() or 1] for k in range(os.cpu_count() or 1)]
    jobs = [(f, clearance, chamfer, friction, seed, c) for c in chunks if c]
    out = [(False, 0.0, 0.0)] * n
    for c, oks in zip([c for c in chunks if c], pool.map(_cell, jobs), strict=True):
        for i, ok in zip(c, oks, strict=True):
            out[i] = ok
    return out


@app.command()
def smoke() -> None:
    """One ideal insertion per clearance (sanity check of the scene and controller)."""
    rng = np.random.default_rng(0)
    for c in (0.5, 1.0, 2.0, 3.0):
        r = run_episode(build(c), Factors(), rng)
        typer.echo(f"clearance {c} mm: {r}")


@app.command()
def sweep(
    n: int = typer.Option(30, help="episodes per cell"),
    clearances: str = typer.Option("0.5,1,2,3", help="diametral clearance, mm"),
    chamfer: float = typer.Option(0.0, help="chamfer size, mm"),
    friction: float = typer.Option(FRICTION, help="peg/fixture sliding friction"),
    only: str = typer.Option("", help="comma list of factor sets (default: all)"),
    seed: int = 0,
) -> None:
    """Success rate vs clearance for each error factor -> runs/insertion/<ts>.json.

    Every cell uses the same seed, so episode i draws the same perception error in every row and
    every sweep: compare variants pair by pair (``outcomes``), not by the rates alone.
    """
    cl = [float(c) for c in clearances.split(",")]
    sets = {k: v for k, v in FACTOR_SETS.items() if not only or k in only.split(",")}
    rows, outcomes, pens, times, insert_s = {}, {}, {}, {}, {}
    worst_ok = worst_fail = 0.0
    pool = ProcessPoolExecutor()
    typer.echo(f"n = {n} per cell; 95 % Wilson interval in brackets")
    typer.echo(f"{'factors':22} " + " ".join(f"{c:>14.1f}mm" for c in cl))
    for name, f in sets.items():
        f = Factors(**{**asdict(f), "chamfer_mm": chamfer})
        rates, oks = [], []
        for c in cl:
            res = run_cell(f, c, chamfer, friction, n, seed, pool)
            ok = [r[0] for r in res]
            # a deep contact only fakes a result if the episode succeeded through it
            p_ok = max([r[1] for r in res if r[0]], default=0.0)
            p_fail = max([r[1] for r in res if not r[0]], default=0.0)
            pens.setdefault(name, []).append([p_ok, p_fail])
            # time from the start of the descent to insertion (successes): what a search costs
            insert_s.setdefault(name, []).append([r[2] if r[0] else None for r in res])
            times.setdefault(name, []).append(
                float(np.median([r[2] for r in res if r[0]] or [np.nan]))
            )
            worst_ok, worst_fail = max(worst_ok, p_ok), max(worst_fail, p_fail)
            oks.append(ok)
            rates.append(float(np.mean(ok)))
        rows[name], outcomes[name] = rates, oks
        cells = []
        for ok in oks:
            lo, hi = wilson(sum(ok), n)
            cells.append(f"{100 * np.mean(ok):4.0f}% [{100 * lo:2.0f}-{100 * hi:3.0f}]")
        tm = " ".join(f"{t:4.1f}" for t in times[name])
        typer.echo(f"{name:22} " + " ".join(f"{c:>16}" for c in cells) + f"   median s: {tm}")
    pool.shutdown()
    flag = "OK" if worst_ok <= MAX_PEN_MM else "INVALID: a success went through the walls"
    typer.echo(
        f"deepest peg penetration: successes {worst_ok:.2f} mm (limit {MAX_PEN_MM}) -> {flag}; "
        f"failures {worst_fail:.2f} mm"
    )
    bad = [k for k, v in pens.items() if any(c[0] > MAX_PEN_MM for c in v)]
    if bad:
        typer.echo(f"  cells with deep successes: {', '.join(bad)}")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"sweep_{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(
        json.dumps(
            {
                "clearances_mm": cl,
                "chamfer_mm": chamfer,
                "friction": friction,
                "n": n,
                "seed": seed,
                "timestep": TIMESTEP,
                "max_penetration_mm": {"successes": worst_ok, "failures": worst_fail},
                "penetration_mm": pens,
                "median_insert_s": times,
                "insert_s": insert_s,
                "success": rows,
                "outcomes": outcomes,
            },
            indent=1,
        )
    )
    typer.echo(f"-> {path}")


if __name__ == "__main__":
    app()


@app.command()
def compare(
    a: Path = typer.Argument(..., help="sweep json (A)"),
    row_a: str = typer.Argument(..., help="factor set in A"),
    b: Path = typer.Argument(..., help="sweep json (B); may be the same file"),
    row_b: str = typer.Argument(..., help="factor set in B"),
) -> None:
    """Paired comparison of two rows, episode by episode (exact McNemar test per clearance)."""
    da, db = json.loads(a.read_text()), json.loads(b.read_text())
    if da.get("seed") != db.get("seed") or da["clearances_mm"] != db["clearances_mm"]:
        raise typer.BadParameter("sweeps differ in seed or clearances: not paired")
    typer.echo(f"A = {row_a} ({a.name}), B = {row_b} ({b.name})")
    for k, cl in enumerate(da["clearances_mm"]):
        oa = np.array(da["outcomes"][row_a][k])
        ob = np.array(db["outcomes"][row_b][k])
        only_a, only_b = int(np.sum(oa & ~ob)), int(np.sum(~oa & ob))
        typer.echo(
            f"{cl:4.1f} mm: A {oa.mean():4.0%}  B {ob.mean():4.0%}  "
            f"only A {only_a:3d}  only B {only_b:3d}  p = {mcnemar_p(only_a, only_b):.3f}"
        )


# ---------------------------------------------------------------- sim commands on the real arm
def scripted_commands(lift_m: float = 0.03, hole_xy=HOLE_XY, hold_s: float = 1.0) -> np.ndarray:
    """The ideal insertion's joint commands (CMD order, rad, 50 Hz): hover, hold, descend at
    1 cm/s to insertion depth, hold. ``lift_m`` raises everything so the real arm, without a peg
    or fixture, replays it in free air above the table."""
    from robot_manipulator.ik.analytic import AnalyticIK

    ik = AnalyticIK()
    top = TABLE_Z + HOLE_H + lift_m

    def q_at(z):
        q = ik.solve(np.r_[hole_xy, z + PEG_LEN], np.pi / 2, ROLL)
        if q is None:
            raise ValueError(f"IK failed at z = {z:.3f} m")
        return q

    rows = [q_at(top + 0.005)] * int(hold_s * HZ)
    z, z_end = top + 0.005, top - DEPTH_M - 0.005
    while z > z_end:
        z = max(z - 0.01 / HZ, z_end)
        rows.append(q_at(z))
    rows += [rows[-1]] * int(hold_s * HZ)
    return np.array(rows)


def peg_tips(model: mujoco.MjModel, qs: np.ndarray) -> np.ndarray:
    """Peg-bottom position (world, m) for each joint vector (forward kinematics only)."""
    d = mujoco.MjData(model)
    adr = joint_qpos_adr(model, JOINTS)
    peg = model.geom("peg").id
    out = []
    for q in qs:
        d.qpos[adr] = q
        mujoco.mj_kinematics(model, d)
        R = d.geom_xmat[peg].reshape(3, 3)
        out.append(d.geom_xpos[peg] + R[:, 0] * PEG_LEN / 2)
    return np.array(out)


@app.command("export-motion")
def export_motion(
    lift_mm: float = typer.Option(30.0, help="raise the whole motion (free-air replay, no peg)"),
    name: str = typer.Option("insertion_replay", help="config/gap_motions/<name>.csv"),
) -> None:
    """Write the scripted insertion as a gap motion, for `gap run --motion <name>` on the arm."""
    from robot_manipulator.sim.gap.motions import write_csv

    m = scripted_commands(lift_m=lift_mm / 1000)
    tips = peg_tips(build(2.0), m)
    fingertip_above_table = 1000 * (tips[:, 2].min() + PEG_LEN - TABLE_Z)
    path = write_csv(REPO / "config" / "gap_motions" / f"{name}.csv", m)
    typer.echo(
        f"{len(m)} ticks ({len(m) / HZ:.1f} s); lowest fingertip {fingertip_above_table:.0f} mm "
        f"above the table (no peg) -> {path}"
    )
    typer.echo(f"replay: uv run gap run --backend real --live --motion {name} --max-vel 0.5")


@app.command("replay-check")
def replay_check(
    run_dir: Path = typer.Argument(..., help="runs/gap/<ts>_real with the replayed motion"),
    name: str = typer.Option("insertion_replay"),
) -> None:
    """Where the sim's insertion commands put the peg tip on the real arm (encoder FK) vs where
    the commands say and where the nominal twin goes. Encoders only: link flex and the tool
    model are not in this number (tip-accuracy measures those)."""
    from robot_manipulator.sim.gap.cli import _load, _sim_from_commands

    real = _load(run_dir / f"{name}.npz")
    sim = _sim_from_commands(real)
    model = build(2.0)
    want, got, twin = (peg_tips(model, x) for x in (real.q_cmd, real.q, sim.q))
    n = min(len(want), len(got), len(twin))
    want, got, twin = want[:n], got[:n], twin[:n]
    hold = slice(n - int(0.5 * HZ), n)  # last 0.5 s of the final hold
    for label, a in (
        ("real vs command", got - want),
        ("real vs twin", got - twin),
        ("twin vs command", twin - want),
    ):
        lat = 1000 * np.linalg.norm(a[:, :2], axis=1)
        z = 1000 * a[:, 2]
        typer.echo(
            f"{label:16}: final lateral {np.median(lat[hold]):5.2f} mm, "
            f"z {np.median(z[hold]):+6.2f} mm | whole motion lateral max {lat.max():5.2f} mm"
        )
    typer.echo("clearance needed to insert without search ~ 2 x final lateral (diametral)")
