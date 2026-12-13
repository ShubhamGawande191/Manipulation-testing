"""Scripted fader and encoder skills on the MiniLab twin, closed loop on sim MIDI.

    uv run minilab-sim fader --index 1 --start 20 --target 90
    uv run minilab-sim encoder --index 6 --delta 12
    uv run minilab-sim cc-suite --task fader --trials 40 --xy-mm 2 --yaw-deg 1

Both skills steer one point of the closed gripper, the lowest point of the fingers at the working
tool pitch (`Bench.low`), along straight lines in the keyboard frame, and use the CC stream as
the position sensor:

- Fader: come down in the fader's lane on the player side, push away until the CC value reaches
  the target. If the first CC value is already past the target, lift over the cap and pull back.
- Encoder: run the side of the finger past the side of the knob so the knob rolls along it. Move
  in sideways a little after every stroke that produced no CC. Return strokes are made clear of
  the knob, like a ratchet.

Scoring is `eval.scorer.FaderTarget` / `EncoderDelta` on the emitted events. Radians in CMD order
go to `SimBackend` (the calibrated twin by default), as in `minilab_press`.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import typer

from robot_manipulator.eval.scorer import EncoderDelta, FaderTarget, score
from robot_manipulator.eval.stats import bootstrap_ci, wilson
from robot_manipulator.io.midi import CONTROL_CHANGE, NOTE_ON
from robot_manipulator.sim import minilab as ml
from robot_manipulator.sim.minilab_press import (
    REPO,
    aligned_roll,
    app,
    make_backend,
    make_ik,
    perturb_pose,
)

TOOL_PITCHES_DEG = (60.0, 50.0, 70.0, 40.0)
# Faders: at 50 deg the far fingertip rides 7.6 mm above the near one, so it passes over the cap
# (7.7 mm stands proud of the pads) while the near one meets the cap 4.5 mm below its top. At
# 60 deg the gap is 5.5 mm and the cap wedges between the two fingertips.
FADER_PITCHES_DEG = (50.0, 45.0)


class Unreachable(RuntimeError):
    pass


@dataclass
class CCParams:
    hz: float = 50.0
    margin: float = 0.05  # rad kept from the joint limits
    travel_mps: float = 0.06  # free moves
    safe_z: float = 0.066  # keyboard-frame height for moves across the panel
    settle_s: float = 0.3
    # After a stop the command is pulled back to where the finger really is (it lags the command
    # and is wound up against the control's friction), plus this much further. Only used where
    # backing away is safe: reversing takes up the servo play and the fingertip dips ~3 mm.
    release_back_m: float = 0.006
    feedback: bool = True  # False = open loop on calibrated contact offsets
    # fader
    fader_fast_mps: float = 0.020
    fader_slow_mps: float = 0.004
    fader_slow_within: int = 12  # CC counts from the target at which to slow down
    fader_overshoot: int = 12  # the push goes this many counts past the target, the pull returns
    fader_pull_lead: int = 1  # stop the pull this many counts early (the arm coasts 1-2 counts)
    fader_hop_clear_m: float = 0.008  # fingertip height above the cap top when hopping over it
    fader_hop_forward_m: float = 0.012  # forward travel while climbing over the cap
    # The finger comes down this far on the player side of the cap's CC 0 position. It has to fit
    # between the pads (which end 20.7 mm from there) and a cap sitting at CC 0: at 50 deg the
    # fingertip is 15.8 mm long, which leaves about 1 mm each side.
    fader_lead_m: float = 0.0092
    fader_far_lead_m: float = 0.024  # and this far behind the cap for a pull
    fader_run_below_top_m: float = 0.0045  # finger height: this far under the cap's top face
    fader_push_offset_m: float = 0.0  # open loop only: finger point minus cap centre at a stop
    fader_pull_offset_m: float = 0.0
    # encoder
    enc_fast_mps: float = 0.012
    enc_slow_mps: float = 0.004
    enc_slow_within: int = 4  # counts from the target at which to slow down
    enc_stop_lead: int = 1  # stop this many counts early (the knob coasts 1-2 counts)
    enc_half_stroke_m: float = 0.006  # sideways stroke each way from the knob centre
    # First stroke: finger face this far outside the knob (far row / near row). Starting outside
    # and stepping in beats starting deep: too deep and the fingertip rides up onto the knob.
    enc_start_gap_m: float = 0.004
    enc_start_gap_near_m: float = 0.001
    enc_min_gap_m: float = -0.010  # deepest commanded overlap (the soft arm gives way)
    enc_step_in_m: float = 0.0015
    enc_weak_counts: int = 4  # a full stroke should give ~20 counts; fewer than this is a miss
    enc_flip_counts: int = 5  # counts the wrong way that show the CC direction is reversed
    enc_clear_m: float = 0.007  # retreat from the knob for return strokes
    enc_near_below_top_m: float = 0.0085  # steered point below the knob top, near row
    enc_far_below_top_m: float = 0.0126  # same, far row
    enc_max_strokes: int = 30


class Bench:
    """One episode's sim: scene, twin backend, MIDI emitter and Cartesian moves of the finger's
    low point. Plans use ``cfg`` (what the arm believes); physics uses ``true_cfg``."""

    def __init__(
        self,
        cfg: dict,
        start_kb,
        true_cfg: dict | None = None,
        pp: CCParams | None = None,
        twin: bool = True,
        must_reach=(),
        pitches_deg=TOOL_PITCHES_DEG,
    ) -> None:
        """``must_reach``: other keyboard-frame points the episode will visit; the tool pitch is
        the first one that reaches them all."""
        from robot_manipulator.ik.analytic import ArmGeometry
        from robot_manipulator.sim.minilab_midi import SimMidiEmitter

        self.cfg, self.true_cfg = cfg, true_cfg or cfg
        self.pp = pp or CCParams()
        self.ik = make_ik()
        self.ik.polish_iters = 8
        self.psi = np.radians(cfg["pose"]["yaw_deg"]) - np.pi
        # pass 1: nominal tip, to find the tool pitch and roll; pass 2: the fingers' low point
        p0 = ml.to_base(cfg, start_kb)
        nominal_tip = self.ik.fk.tip_local_nominal.copy()
        q0 = None
        for pitch in pitches_deg:
            self.phi = np.radians(pitch)
            self.ik.fk.tip_local_nominal = nominal_tip
            self.ik.g = ArmGeometry.from_fk(self.ik.fk)
            q = self.ik.solve(p0, self.phi, margin=self.pp.margin)
            roll = None if q is None else aligned_roll(self.ik, q, self.psi)
            if roll is None:
                continue
            q = self.ik.solve(p0, self.phi, roll=roll, margin=self.pp.margin)
            if q is None:
                continue
            self.ik.fk.tip_local_nominal = self._low_point_local(q)
            self.ik.g = ArmGeometry.from_fk(self.ik.fk)
            q0 = self.ik.solve(p0, self.phi, roll=roll, margin=self.pp.margin)
            if q0 is not None and all(
                self.ik.solve(ml.to_base(cfg, p), self.phi, roll=roll, margin=self.pp.margin)
                is not None
                for p in must_reach
            ):
                self.roll = roll
                break
            q0 = None
        if q0 is None:
            raise Unreachable(f"no tool pitch reaches {np.round(start_kb, 3)} and the stroke")
        self.q, self.p = q0, np.asarray(start_kb, dtype=float)
        scene_cfg = None if self.true_cfg is cfg and _is_default(cfg) else self.true_cfg
        self.model = ml.load_scene(scene_cfg)
        self.backend = make_backend(self.model, self.pp.hz, twin)
        self.emitter = SimMidiEmitter(self.model, self.true_cfg)
        self.backend.reset(q0)
        self.pad_touches = 0  # physics steps with the arm touching a pad (real pads send notes)
        pads = {g for g in range(self.model.ngeom) if self.model.geom(g).name.startswith("ml_pad_")}

        def hook(_m, d) -> None:
            self.emitter.step(d)
            if any(c.geom1 in pads or c.geom2 in pads for c in d.contact[: d.ncon]):
                self.pad_touches += 1

        self.backend.substep_hook = hook

    def _low_point_local(self, q: np.ndarray) -> np.ndarray:
        """The steered point, in the EE body frame: the lowest point of the finger collision
        meshes at pose ``q``, centred sideways on the finger's bottom 4 mm."""
        fk = self.ik.fk
        p_body, r_body = fk._pose(q)
        m, d = fk.m, fk.d
        mujoco.mj_forward(m, d)
        pts = []
        for name in ("pinc_left_finger", "pinc_right_finger"):
            for g in range(m.ngeom):
                if m.geom_bodyid[g] != m.body(name).id or m.geom_contype[g] == 0:
                    continue
                if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                pts.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
        pts = np.concatenate(pts)
        z_min = pts[:, 2].min()
        low = pts[pts[:, 2] < z_min + 0.0005].mean(axis=0)
        # Sideways (across the keyboard's x axis) the finger is not symmetric about its lowest
        # vertices, so centre the steered point on the part that meets a cap or a knob: the
        # bottom 4 mm.
        side = np.array([-np.sin(self.psi), np.cos(self.psi), 0.0])
        band = pts[pts[:, 2] < z_min + 0.004] @ side
        low = low + ((band.min() + band.max()) / 2 - low @ side) * side
        self.half_width = float((band.max() - band.min()) / 2)
        # the finger surface relative to the steered point, in keyboard axes (for contact offsets)
        yaw = self.psi + np.pi
        r_kb = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        self.finger_rel = (pts - low) @ r_kb
        return r_body.T @ (low - p_body)

    # --- motion
    def _solve(self, p_kb: np.ndarray) -> np.ndarray:
        target = np.r_[ml.to_base(self.cfg, p_kb), self.phi]
        q = self.ik.polish(self.q, target)
        if np.linalg.norm(self.ik.task(q)[:3] - target[:3]) > 5e-4 or not self.ik.within_limits(
            q, self.pp.margin
        ):
            q = self.ik.solve(target[:3], self.phi, roll=self.roll, seed=self.q)
            if q is None:
                raise Unreachable(f"cannot reach {np.round(p_kb, 3)}")
        return q

    def goto(self, p_kb, speed: float, stop=None) -> bool:
        """Move the low point in a straight line to ``p_kb`` (keyboard frame). ``stop()`` is
        polled every control tick and ends the move early; returns whether it did."""
        p_kb = np.asarray(p_kb, dtype=float)
        start = self.p.copy()
        dist = float(np.linalg.norm(p_kb - start))
        n = max(1, int(np.ceil(dist / speed * self.pp.hz)))
        for i in range(1, n + 1):
            self.p = start + (p_kb - start) * i / n
            self.q = self._solve(self.p)
            self.backend.command(self.q)
            if stop is not None and stop():
                return True
        return False

    def measured_kb(self) -> np.ndarray:
        """The steered point in the keyboard frame, from the measured joint angles."""
        d = self.ik.task(self.backend.read()["q"])[:3] - ml.to_base(self.cfg, [0.0, 0.0, 0.0])
        c, s = np.cos(self.psi + np.pi), np.sin(self.psi + np.pi)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])

    def release(self, direction, back_m: float) -> None:
        """Take the load off after a stop. While pushing, the soft servos lag behind the command
        and are wound up against the control's friction; frozen there they keep creeping forward
        (several CC counts). So jump the command to where the finger really is, minus a little."""
        direction = np.asarray(direction, dtype=float)
        here = self.measured_kb()
        along = float((here - self.p) @ direction)  # negative: the finger is behind the command
        # back off rising at 45 deg: the cap leans on the sloped underside of the fingertip, and a
        # level retreat with stiff servos drags it along by friction
        up = np.array([0.0, 0.0, back_m])
        self.goto(self.p + (min(along, 0.0) - back_m) * direction + up, self.pp.travel_mps)
        self.hold(0.3)

    def finger_x_extent(self, z_lo: float, z_hi: float) -> tuple[float, float]:
        """(min, max) keyboard-x of the finger surface, relative to the steered point, between
        two heights above it."""
        z = self.finger_rel[:, 2]
        x = self.finger_rel[(z >= z_lo) & (z <= z_hi), 0]
        return float(x.min()), float(x.max())

    def hold(self, seconds: float) -> None:
        for _ in range(int(round(seconds * self.pp.hz))):
            self.backend.command(self.q)

    # --- MIDI and state
    def cc_values(self, cc: int) -> list[int]:
        return [
            e.value for e in self.emitter.log.events if e.kind == CONTROL_CHANGE and e.number == cc
        ]

    def joint_pos(self, joint: str) -> float:
        return float(self.backend.data.qpos[self.model.jnt_qposadr[self.model.joint(joint).id]])

    def set_joint(self, joint: str, value: float) -> None:
        self.backend.data.qpos[self.model.jnt_qposadr[self.model.joint(joint).id]] = value
        mujoco.mj_forward(self.model, self.backend.data)

    def low_true(self) -> np.ndarray:
        """Where the low point really is (base frame), from the simulated joint angles."""
        return self.ik.task(self.backend.read()["q_true"])[:3]

    @property
    def t(self) -> float:
        return float(self.backend.data.time)


def _is_default(cfg: dict) -> bool:
    return ml.OUT.exists() and ml.scene_xml(cfg) == ml.OUT.read_text()


@dataclass
class CCResult:
    task: str
    index: int
    target: int  # fader: CC value; encoder: CC delta
    planned: bool = True
    success: bool = False
    clean: bool = False  # no other control moved, no note sounded, no pad touched
    cc_error: float | None = None  # as scored
    true_error: float | None = None  # from the joint position (CC units)
    time_to_success_s: float | None = None
    start: int | None = None
    final: int | None = None
    strokes: int = 0
    other_events: int = 0
    pad_touches: int = 0  # physics steps in contact with a pad
    push_offset_m: float | None = None  # fader: commanded finger point minus cap centre at a stop
    pull_offset_m: float | None = None
    note: str = ""
    events: list = field(default_factory=list)


def _others(bench: Bench, cc: int) -> int:
    return sum(
        1
        for e in bench.emitter.log.events
        if e.kind == NOTE_ON or (e.kind == CONTROL_CHANGE and e.number != cc)
    )


def run_fader(
    cfg: dict,
    index: int,
    start: int,
    target: int,
    true_cfg: dict | None = None,
    pp: CCParams | None = None,
    twin: bool = True,
) -> CCResult:
    """Move fader ``index`` (0-based) from CC ``start`` to CC ``target``. The skill is not told
    ``start`` unless ``pp.feedback`` is off (the open-loop baseline needs it).

    Every move ends with a pull towards the player. Pushing away leaves the far fingertip
    hanging over the cap, and it drags the cap back by 5-11 counts when the arm leaves; after a
    pull nothing is beyond the cap. So: push past the target (or to the end stop), hop over the
    cap, pull back to the target."""
    pp = pp or CCParams()
    fd = cfg["faders"]
    cc, y, travel = fd["cc"][index], fd["y"][index], fd["travel"]
    z_run = fd["cap_top_z"] - pp.fader_run_below_top_m
    z_hop = fd["cap_top_z"] + pp.fader_hop_clear_m
    away, back = np.array([-1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    res = CCResult("fader", index, target, start=start)

    def cap_x(value: float) -> float:
        return fd["near_x"] - value / 127.0 * travel

    try:
        x_behind = cap_x(127) - pp.fader_far_lead_m
        reach = [[x_behind, y, pp.safe_z], [x_behind, y, z_run]]
        bench = Bench(
            cfg,
            [fd["near_x"] + pp.fader_lead_m, y, pp.safe_z],
            true_cfg,
            pp,
            twin,
            reach,
            FADER_PITCHES_DEG,
        )
    except Unreachable as e:
        res.planned, res.note = False, str(e)
        return res
    bench.set_joint(ml.fader_joint(index), start / 127.0 * travel)
    bench.hold(pp.settle_s)

    def value() -> int | None:
        v = bench.cc_values(cc)
        return v[-1] if v else None

    def lower() -> None:
        bench.goto([bench.p[0], y, z_run], pp.travel_mps)
        bench.hold(0.2)

    past = min(127, target + pp.fader_overshoot)  # where the push stops
    try:
        lower()
        # 1. push away from the player, past the target
        if pp.feedback:
            x_far = cap_x(127) - 0.004
            bench.goto(
                [x_far, y, z_run],
                pp.fader_fast_mps,
                lambda: value() is not None and value() >= past,
            )
            bench.release(away, 0.0)
            # No CC on the way out means the cap was already at the far end (a fader at its
            # stop sends nothing when pushed), so treat it as 127.
            v = value() if value() is not None else 127
        else:
            v = max(start, past)
            bench.goto([cap_x(v) + pp.fader_push_offset_m, y, z_run], pp.fader_fast_mps)
        res.push_offset_m = float(bench.p[0] - cap_x(v))
        # 2. hop over the cap, climbing forwards: a straight lift swings the fingertip back
        # towards the player and the far fingertip drags the cap with it
        bench.goto([bench.p[0] - pp.fader_hop_forward_m, y, z_hop], pp.fader_fast_mps)
        bench.goto([cap_x(v) - pp.fader_far_lead_m, y, z_hop], pp.travel_mps)
        v = value() if (pp.feedback and value() is not None) else v  # the hop may nudge the cap
        lower()
        res.strokes = 1
        # 3. pull back to the target
        if v > target:
            x_near = fd["near_x"] + 0.02
            if pp.feedback:

                def reached() -> bool:
                    return value() is not None and value() <= target + pp.fader_pull_lead

                def close() -> bool:
                    return value() is not None and value() - target <= pp.fader_slow_within

                bench.goto([x_near, y, z_run], pp.fader_fast_mps, close)
                if bench.goto([x_near, y, z_run], pp.fader_slow_mps, reached):
                    res.pull_offset_m = float(bench.p[0] - cap_x(value()))
            else:
                bench.goto([cap_x(target) + pp.fader_pull_offset_m, y, z_run], pp.fader_fast_mps)
            bench.release(back, pp.release_back_m)
            res.strokes = 2
        bench.goto([bench.p[0], y, pp.safe_z], pp.travel_mps)
        bench.hold(pp.settle_s)
    except Unreachable as e:
        res.note = str(e)
    events = bench.emitter.log.events
    s = score(FaderTarget(cc, target), events, t_end=bench.t)
    res.success, res.cc_error, res.time_to_success_s = s.success, s.cc_error, s.time_to_success_s
    res.final = value()
    res.true_error = abs(bench.joint_pos(ml.fader_joint(index)) / travel * 127.0 - target)
    res.other_events = _others(bench, cc)
    res.pad_touches = bench.pad_touches
    res.clean = res.success and res.other_events == 0 and res.pad_touches == 0
    res.events = list(events)
    bench.backend.close()
    return res


def run_encoder(
    cfg: dict,
    index: int,
    delta: int,
    true_cfg: dict | None = None,
    pp: CCParams | None = None,
    twin: bool = True,
) -> CCResult:
    """Turn encoder ``index`` (0-based) until its CC has moved by ``delta`` counts.

    The finger is laid against the side of the knob that has free space next to it (the player
    side for the near row, the back for the far row) and moved sideways, so the knob rolls along
    the finger. Strokes are short (the next knob is 33 mm away) and return strokes are made
    clear of the knob. Engagement depth is found by feel: every stroke that gives no CC is
    repeated a little closer."""
    pp = pp or CCParams()
    en = cfg["encoders"]
    cc = en["cc"][index]
    kx, ky = ml.encoder_xy(cfg)[index]
    radius = en["radius"]
    near_row = index >= 4
    # Near row: the finger lies over the pads, so run high (the upper fingertip still meets the top
    # of the knob). Far row: nothing underneath, run low so the sloped fingertip meets the knob.
    z_run = en["top_z"] - (pp.enc_near_below_top_m if near_row else pp.enc_far_below_top_m)
    res = CCResult("encoder", index, delta, start=en["start_value"])
    a = pp.enc_half_stroke_m
    # which way the finger backs off, and which way a +y stroke turns the CC
    out = 1.0 if near_row else -1.0
    turn = 1.0 if near_row else -1.0
    try:
        probe = [kx + out * 0.04, ky, pp.safe_z]
        reach = [[kx + out * 0.012, ky + sy * a, z_run] for sy in (-1, 1)]
        bench = Bench(cfg, probe, true_cfg, pp, twin, reach + [[kx + out * 0.04, ky, z_run]])
    except Unreachable as e:
        res.planned, res.note = False, str(e)
        return res
    # finger face that meets the knob, over the knob's height
    lo, hi = bench.finger_x_extent(en["base_z"] - z_run, en["top_z"] - z_run)
    face = lo if near_row else hi
    x_touch = kx + out * radius - face  # steered point with the face just touching the knob

    def x_at(gap: float) -> float:
        return x_touch + out * gap

    joint = ml.encoder_joint(index)
    angle0 = bench.joint_pos(joint)
    bench.hold(pp.settle_s)

    def net() -> int:
        """Counts turned so far, as the device would let us infer it: the first CC event is
        already one step from the unknown starting value."""
        v = bench.cc_values(cc)
        if not v:
            return 0
        first_step = int(np.sign(v[1] - v[0])) if len(v) > 1 else int(np.sign(delta))
        return v[-1] - v[0] + first_step

    def remaining() -> int:
        return delta - net()

    def done() -> bool:
        return (remaining() - np.sign(delta) * pp.enc_stop_lead) * np.sign(delta) <= 0

    clear = pp.enc_clear_m
    gap = pp.enc_start_gap_near_m if near_row else pp.enc_start_gap_m
    flipped = False
    try:
        bench.goto([x_at(gap + clear), ky, pp.safe_z], pp.travel_mps)
        bench.goto([bench.p[0], ky, z_run], pp.travel_mps)
        # open-loop baseline: no CC. Assume the knob rolls without slipping on the finger, so
        # |delta| counts need |delta| * step * radius of sideways travel at the nominal depth.
        left = abs(delta) * 2 * np.pi / en["counts_per_rev"] * radius
        while not pp.feedback and left > 1e-6:
            sy, length = turn * np.sign(delta), min(2 * a, left)
            y0, y1 = ky - sy * length / 2, ky + sy * length / 2
            bench.goto([x_at(gap + clear), y0, z_run], pp.travel_mps)
            bench.goto([x_at(gap), y0, z_run], pp.enc_fast_mps)
            bench.hold(0.15)
            bench.goto([x_at(gap), y1, z_run], pp.enc_fast_mps)
            bench.goto([x_at(gap + clear), y1, z_run], pp.travel_mps)
            bench.hold(0.15)
            res.strokes += 1
            left -= length
        while pp.feedback and res.strokes < pp.enc_max_strokes and not done():
            sy = turn * np.sign(delta)  # stroke direction along y
            y0, y1 = ky - sy * a, ky + sy * a
            before = net()
            bench.goto([x_at(gap + clear), y0, z_run], pp.travel_mps)  # clear of the knob
            bench.goto([x_at(gap), y0, z_run], pp.enc_fast_mps)  # engage
            bench.hold(0.15)
            hit = bench.goto(
                [x_at(gap), y1, z_run],
                pp.enc_fast_mps,
                lambda: done() or abs(remaining()) <= pp.enc_slow_within,
            )
            if hit and not done():
                hit = bench.goto([x_at(gap), y1, z_run], pp.enc_slow_mps, done)
            bench.goto([x_at(gap + clear), bench.p[1], z_run], pp.travel_mps)  # let go
            bench.hold(0.15)
            res.strokes += 1
            moved = (net() - before) * int(np.sign(delta))  # counts in the wanted direction
            if moved <= -pp.enc_flip_counts and not flipped:
                turn, flipped = -turn, True  # the device counts the other way round
            elif not hit and moved < pp.enc_weak_counts:
                # a full stroke that barely turned the knob: not pressing hard enough
                if gap <= pp.enc_min_gap_m:
                    res.note = "weak strokes at the deepest allowed pass"
                    break
                gap -= pp.enc_step_in_m
        bench.goto([bench.p[0], bench.p[1], pp.safe_z], pp.travel_mps)
        bench.hold(pp.settle_s)
    except Unreachable as e:
        res.note = str(e)
    events = bench.emitter.log.events
    s = score(EncoderDelta(cc, delta), events, t_end=bench.t)
    res.success, res.cc_error, res.time_to_success_s = s.success, s.cc_error, s.time_to_success_s
    v = bench.cc_values(cc)
    res.final = v[-1] if v else None
    step = 2 * np.pi / en["counts_per_rev"]
    res.true_error = abs((bench.joint_pos(joint) - angle0) / step - delta)
    res.other_events = _others(bench, cc)
    res.pad_touches = bench.pad_touches
    res.clean = res.success and res.other_events == 0 and res.pad_touches == 0
    res.events = list(events)
    res.note = res.note or f"gap {gap * 1000:.1f} mm"
    bench.backend.close()
    return res


def calibrate_fader_offsets(cfg: dict, twin: bool = True) -> tuple[float, float]:
    """Contact offsets for the open-loop baseline: where the commanded finger point sits relative
    to the cap centre when a closed-loop push / pull stops, at the nominal keyboard pose."""
    runs = [run_fader(cfg, i, s, t, twin=twin) for i in range(4) for s, t in ((10, 60), (40, 100))]
    push = [r.push_offset_m for r in runs if r.push_offset_m is not None]
    pull = [r.pull_offset_m for r in runs if r.pull_offset_m is not None]
    return float(np.mean(push)), float(np.mean(pull))


def sample_fader_trials(n: int, rng: np.random.Generator) -> list[tuple[int, int, int]]:
    """(fader, start, target): targets at least 10 counts away, since a fader that never moves
    sends nothing and cannot be scored."""
    out = []
    while len(out) < n:
        start, target = (int(v) for v in rng.integers(0, 128, 2))
        if abs(start - target) >= 10:
            out.append((len(out) % 4, start, target))
    return out


def sample_encoder_trials(n: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """(encoder, delta) with |delta| in 4..30 counts, both directions."""
    return [(i % 8, int(rng.integers(4, 31)) * (1 if rng.random() < 0.5 else -1)) for i in range(n)]


def run_cc_suite(
    cfg: dict,
    task: str,
    trials: int,
    xy_mm: float = 0.0,
    yaw_deg: float = 0.0,
    seed: int = 0,
    twin: bool = True,
    pp: CCParams | None = None,
) -> list[CCResult]:
    rng = np.random.default_rng(seed)
    specs = (
        sample_fader_trials(trials, rng) if task == "fader" else sample_encoder_trials(trials, rng)
    )
    out = []
    for spec in specs:
        true = perturb_pose(cfg, rng, xy_mm, yaw_deg) if (xy_mm or yaw_deg) else cfg
        if task == "fader":
            out.append(run_fader(cfg, *spec, true_cfg=true, pp=pp, twin=twin))
        else:
            out.append(run_encoder(cfg, *spec, true_cfg=true, pp=pp, twin=twin))
    return out


def summarize_cc(results: list[CCResult]) -> dict:
    n = len(results)

    def rate(k: int) -> dict:
        lo, hi = wilson(k, n)
        return {"k": k, "n": n, "rate": k / n, "ci95": [lo, hi]}

    err = np.array([r.true_error for r in results if r.true_error is not None])
    med = float(np.median(err)) if len(err) else None
    ci = bootstrap_ci(err, np.median) if len(err) > 1 else (med, med)
    return {
        "success": rate(sum(r.success for r in results)),
        "clean": rate(sum(r.clean for r in results)),
        "unplanned": sum(not r.planned for r in results),
        "true_error_cc": {
            "median": med,
            "ci95": [float(ci[0]), float(ci[1])],
            "max": float(err.max()),
        },
        "strokes_median": float(np.median([r.strokes for r in results])),
        "failed": [[r.index, r.start, r.target, r.final] for r in results if not r.success],
    }


def _echo_events(r: CCResult, cc: int) -> None:
    ev = [e for e in r.events if e.kind == CONTROL_CHANGE and e.number == cc]
    typer.echo(
        f"  {len(ev)} CC events: {[e.value for e in ev][:6]} ... {[e.value for e in ev][-4:]}"
    )


@app.command()
def fader(
    index: int = typer.Option(1, help="fader 1-4"),
    start: int = 20,
    target: int = 90,
    ideal: bool = typer.Option(False, help="nominal servos, no twin"),
) -> None:
    """Move one fader to a CC value in sim."""
    cfg = ml.load_config()
    r = run_fader(cfg, index - 1, start, target, twin=not ideal)
    _echo_events(r, cfg["faders"]["cc"][index - 1])
    typer.echo(
        f"fader {index} {start}->{target}: success={r.success} clean={r.clean} final={r.final} "
        f"true error {r.true_error:.1f} CC, strokes {r.strokes} {r.note}"
    )


@app.command()
def encoder(
    index: int = typer.Option(6, help="encoder 1-8"),
    delta: int = 12,
    ideal: bool = typer.Option(False, help="nominal servos, no twin"),
) -> None:
    """Turn one encoder by a CC delta in sim."""
    cfg = ml.load_config()
    r = run_encoder(cfg, index - 1, delta, twin=not ideal)
    _echo_events(r, cfg["encoders"]["cc"][index - 1])
    typer.echo(
        f"encoder {index} {delta:+d}: success={r.success} clean={r.clean} final={r.final} "
        f"true error {r.true_error:.1f} counts, strokes {r.strokes}, other events "
        f"{r.other_events}, pad contact steps {r.pad_touches}; {r.note}"
    )


@app.command("cc-suite")
def cc_suite(
    task: str = typer.Option("fader", help="fader | encoder"),
    trials: int = 40,
    xy_mm: float = typer.Option(0.0, help="sd of the keyboard position error, mm"),
    yaw_deg: float = typer.Option(0.0, help="sd of the keyboard yaw error, deg"),
    seed: int = 0,
    ideal: bool = typer.Option(False, help="nominal servos, no twin"),
    open_loop: bool = typer.Option(False, help="no CC feedback (calibrated offsets / rolling)"),
    out: Path | None = None,
) -> None:
    """Random fader or encoder targets, success with a Wilson 95 % interval."""
    cfg = ml.load_config()
    pp = CCParams()
    if open_loop and task == "fader":
        push, pull = calibrate_fader_offsets(cfg, twin=not ideal)
        pp = CCParams(feedback=False, fader_push_offset_m=push, fader_pull_offset_m=pull)
    elif open_loop:
        pp = CCParams(feedback=False)
    results = run_cc_suite(cfg, task, trials, xy_mm, yaw_deg, seed, not ideal, pp)
    summary = summarize_cc(results)
    out = out or REPO / "runs" / "minilab_sim" / time.strftime(f"{task}-%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    meta = {"task": task, "trials": trials, "xy_mm": xy_mm, "yaw_deg": yaw_deg, "seed": seed}
    meta.update(twin=not ideal, open_loop=open_loop, params=asdict(pp))
    rows = [{k: v for k, v in asdict(r).items() if k != "events"} for r in results]
    (out / "summary.json").write_text(
        json.dumps({"args": meta, "config_measured": cfg["measured"], **summary}, indent=2)
    )
    (out / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"-> {out}")
