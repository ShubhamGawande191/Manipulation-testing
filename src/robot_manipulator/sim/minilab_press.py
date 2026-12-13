"""Scripted key press on the MiniLab twin, scored from sim MIDI (Phase 0 exit task, sim side).

    uv run minilab-sim build                    # config/minilab.yaml -> scene_minilab.xml
    uv run minilab-sim reach                    # which keyboard placements put the keys in reach
    uv run minilab-sim press --note 60          # one press, prints the MIDI events and score
    uv run minilab-sim suite --trials 4         # every key x trials, with keyboard-pose error

The press is classical: analytic IK to a hover point above the key, straight down past the
key's bottom-out, hold, back up. Joint targets are radians in CMD order and go through
`SimBackend` (actuator fit + play + encoder quantisation, i.e. the calibrated twin), so the
servo's sag and stop-short are part of the result. Scoring is `eval.scorer.PressKey` on the
events from `SimMidiEmitter`.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import typer

from robot_manipulator.eval.scorer import PressKey, score
from robot_manipulator.eval.stats import wilson
from robot_manipulator.io.midi import NOTE_ON, MidiEvent
from robot_manipulator.sim import minilab as ml

app = typer.Typer(add_completion=False, help=__doc__)
REPO = ml.REPO
TWIN_FIT = REPO / "config" / "actuator_fit_a075.yaml"
TWIN_PLAY_DEG = (0.3, 1.0, 1.0, 0.7, 0.0)
TWIN_QUANT_DEG = 0.088
PITCHES_DEG = (90.0, 75.0, 60.0, 45.0)  # tool pitch candidates, straight down first


@dataclass
class PressPlan:
    note: int
    pitch_deg: float
    ready: np.ndarray
    descent: np.ndarray  # (n, 6) joint path straight down from the hover point, 1 mm apart
    touch_index: int  # row of `descent` where the fingertip meets the key at rest
    bottom_index: int  # row where the key bottoms out

    @property
    def hover(self) -> np.ndarray:
        return self.descent[0]


@dataclass
class PressParams:
    hover_m: float = 0.015  # fingertip height above the key top before the press
    # Deepest commanded point below the key's bottom-out. The STS3215 loop has no integral term,
    # so the arm stops short under load; the command has to lead the fingertip by several mm.
    max_overpress_m: float = 0.012
    # Stop descending as soon as the target note sounds (MIDI is the contact sensor). Off = go
    # open loop to `overpress_m` below bottom-out.
    stop_on_note: bool = True
    overpress_m: float = 0.002
    descent_mps: float = 0.03  # fingertip speed on the down stroke
    hold_s: float = 0.3
    max_vel: float = 1.0  # rad/s joint speed cap for the free moves
    settle_s: float = 0.4
    margin: float = 0.05  # rad kept from the joint limits
    # The closed PincOpen fingertips touch down this far to the side of the IK tip point (m,
    # towards the low notes once the wrist roll is aligned), so the aim is shifted to centre them.
    finger_offset_m: float = 0.005
    align_roll: bool = True  # turn the wrist so the fingertip pair lies along the key
    hz: float = 50.0


def make_ik():
    from robot_manipulator.ik.analytic import AnalyticIK

    return AnalyticIK()


def ready_pose(
    ik, hover_point: np.ndarray, seed: np.ndarray, margin: float, roll: float = 0.0
) -> np.ndarray | None:
    """Start pose: the fingertip well above the key's hover point (as high as the arm can hold
    it there, at whatever tool pitch fits)."""
    for dz in (0.06, 0.04, 0.025):
        for pitch in PITCHES_DEG:
            p = hover_point + [0.0, 0.0, dz]
            q = ik.solve(p, np.radians(pitch), roll=roll, seed=seed, margin=margin)
            if q is not None:
                return q
    return None


def finger_heading(ik, q: np.ndarray) -> float:
    """Direction (rad, in the base xy plane, mod pi) of the line through the two fingertips."""
    ik.fk._pose(q)
    d = ik.fk.d.body("pinc_right_finger").xpos - ik.fk.d.body("pinc_left_finger").xpos
    return float(np.arctan2(d[1], d[0]))


def _wrap_pi(a: float) -> float:
    """Wrap to (-pi/2, pi/2]: headings are lines, not arrows."""
    return float((a + np.pi / 2) % np.pi - np.pi / 2)


def aligned_roll(ik, q: np.ndarray, heading: float) -> float | None:
    """Wrist roll that turns the fingertip pair to ``heading``. The two closed fingertips sit one
    behind the other, 32 mm long and 18 mm wide; unless that long side runs along the key, the
    fingers straddle its neighbours as soon as the arm pans."""
    err = _wrap_pi(heading - finger_heading(ik, q))
    for sign in (1.0, -1.0):
        trial = q.copy()
        trial[4] = q[4] + sign * err
        if abs(_wrap_pi(heading - finger_heading(ik, trial))) < np.radians(2.0):
            return float(trial[4])

    # Tilted tool: the heading seen from above is not linear in the roll angle, so search for it.
    def miss(roll: float) -> float:
        trial = q.copy()
        trial[4] = roll
        return abs(_wrap_pi(heading - finger_heading(ik, trial)))

    lo, hi = max(ik.lo[4], q[4] - np.pi / 2), min(ik.hi[4], q[4] + np.pi / 2)
    grid = np.linspace(lo, hi, 181)
    best = float(grid[int(np.argmin([miss(r) for r in grid]))])
    step = float(grid[1] - grid[0])
    for _ in range(12):  # shrink around the best grid point
        step /= 2
        best = min((best - step, best, best + step), key=miss)
    return float(best) if miss(best) < np.radians(2.0) else None


def plan_press(cfg: dict, key: ml.Key, ik=None, pp: PressParams | None = None) -> PressPlan | None:
    """Joint waypoints for one key, or None when no tool pitch reaches the whole stroke."""
    ik = ik or make_ik()
    pp = pp or PressParams()
    psi = np.radians(cfg["pose"]["yaw_deg"]) - np.pi  # direction of the keys' long axis
    side = np.array([-np.sin(psi), np.cos(psi), 0.0])
    top = ml.key_press_point(cfg, key, 0.0) - pp.finger_offset_m * side
    stroke = top[2] - ml.key_press_point(cfg, key, 1.0)[2]
    depths = np.arange(-pp.hover_m, stroke + pp.max_overpress_m + 1e-9, 0.001)
    for pitch in PITCHES_DEG:
        phi = np.radians(pitch)
        first = ik.solve(top - [0.0, 0.0, depths[0]], phi, margin=pp.margin)
        if first is None:
            continue
        roll = aligned_roll(ik, first, psi) if pp.align_roll else 0.0
        if roll is None:
            continue
        path, seed = [], None
        for depth in depths:
            seed = ik.solve(top - [0.0, 0.0, depth], phi, roll=roll, seed=seed, margin=pp.margin)
            if seed is None:
                break
            path.append(seed)
        if seed is None:
            continue
        ready = ready_pose(ik, top + [0.0, 0.0, pp.hover_m], path[0], pp.margin, roll)
        if ready is None:
            continue
        return PressPlan(
            key.note,
            pitch,
            ready,
            np.array(path),
            touch_index=int(np.searchsorted(depths, 0.0)),
            bottom_index=int(np.searchsorted(depths, stroke)),
        )
    return None


def reach_table(cfg: dict, xs, ys, yaw_deg: float = 180.0, ik=None) -> list[dict]:
    """Kinematic reach per keyboard placement: how many keys have a press plan. No collision or
    servo effects; `suite` checks the chosen placement in physics."""
    ik = ik or make_ik()
    rows = []
    for x in xs:
        for y in ys:
            c = {**cfg, "pose": {**cfg["pose"], "x": float(x), "y": float(y), "yaw_deg": yaw_deg}}
            plans = [plan_press(c, k, ik) for k in ml.keys(c)]
            ok = [p for p in plans if p is not None]
            rows.append(
                {
                    "x": float(x),
                    "y": float(y),
                    "keys": len(ok),
                    "straight_down": sum(p.pitch_deg == 90.0 for p in ok),
                    "missing": [k.note for k, p in zip(ml.keys(c), plans) if p is None],
                }
            )
    return rows


def make_backend(model, hz: float = 50.0, twin: bool = True):
    from robot_manipulator.harness.backend import SimBackend

    if not twin:
        return SimBackend(model, hz=hz)
    return SimBackend(
        model, hz=hz, actuator_fit=TWIN_FIT, play_deg=TWIN_PLAY_DEG, quant_deg=TWIN_QUANT_DEG
    )


def _move(backend, q_from: np.ndarray, q_to: np.ndarray, vel: float, hz: float) -> None:
    n = max(1, int(np.ceil(np.abs(q_to - q_from).max() / vel * hz)))
    for i in range(1, n + 1):
        backend.command(q_from + (q_to - q_from) * i / n)


def _hold(backend, q: np.ndarray, seconds: float, hz: float) -> None:
    for _ in range(int(round(seconds * hz))):
        backend.command(q)


@dataclass
class PressResult:
    note: int
    planned: bool
    success: bool = False
    clean: bool = False  # the target note and nothing else
    velocity: int | None = None
    f1: float | None = None
    time_to_success_s: float | None = None
    pitch_deg: float | None = None
    max_depth_frac: float = 0.0  # deepest the target key went, as a fraction of its travel
    commanded_past_bottom_mm: float = 0.0  # how far below bottom-out the command ended
    notes_on: list[int] = field(default_factory=list)
    events: list[MidiEvent] = field(default_factory=list)


def run_press(
    cfg: dict,
    note: int,
    true_cfg: dict | None = None,
    pp: PressParams | None = None,
    twin: bool = True,
    ik=None,
) -> PressResult:
    """One episode. The plan uses ``cfg`` (what the arm believes); physics uses ``true_cfg``
    (where the keyboard really is), which defaults to ``cfg``."""
    from robot_manipulator.sim.minilab_midi import SimMidiEmitter

    pp = pp or PressParams()
    true_cfg = true_cfg or cfg
    key = next(k for k in ml.keys(cfg) if k.note == note)
    plan = plan_press(cfg, key, ik, pp)
    if plan is None:
        return PressResult(note, planned=False)
    model = ml.load_scene(None if true_cfg is cfg and _is_default(cfg) else true_cfg)
    backend = make_backend(model, pp.hz, twin)
    emitter = SimMidiEmitter(model, true_cfg)
    adr = int(model.jnt_qposadr[model.joint(key.joint).id])
    depth = [0.0]

    def hook(_m, d) -> None:
        emitter.step(d)
        depth[0] = max(depth[0], float(d.qpos[adr]) / key.travel)

    backend.reset(plan.ready)
    backend.substep_hook = hook
    _hold(backend, plan.ready, pp.settle_s, pp.hz)
    _move(backend, plan.ready, plan.hover, pp.max_vel, pp.hz)
    _hold(backend, plan.hover, pp.settle_s, pp.hz)
    # down stroke along the 1 mm path, at a constant fingertip speed
    last = len(plan.descent) - 1
    if not pp.stop_on_note:
        last = min(last, plan.bottom_index + int(round(pp.overpress_m * 1000)))
    q_cmd, s_idx, commanded_depth_mm = plan.hover, 0.0, 0.0
    while s_idx < last:
        s_idx = min(s_idx + pp.descent_mps * 1000.0 / pp.hz, float(last))
        i = min(int(s_idx), last - 1)
        q_cmd = plan.descent[i] + (plan.descent[i + 1] - plan.descent[i]) * (s_idx - i)
        backend.command(q_cmd)
        commanded_depth_mm = s_idx - plan.bottom_index
        if pp.stop_on_note and note in emitter.state.active_notes():
            break
    _hold(backend, q_cmd, pp.hold_s, pp.hz)
    _move(backend, q_cmd, plan.hover, pp.max_vel, pp.hz)
    _hold(backend, plan.hover, pp.settle_s, pp.hz)
    events = emitter.log.events
    res = score(PressKey(note), events, t_end=float(backend.data.time))
    ons = [e for e in events if e.kind == NOTE_ON]
    hit = next((e for e in ons if e.number == note), None)
    backend.close()
    return PressResult(
        note=note,
        planned=True,
        success=res.success,
        clean=res.success and res.key_press_f1 == 1.0,
        velocity=hit.value if hit else None,
        f1=res.key_press_f1,
        time_to_success_s=res.time_to_success_s,
        pitch_deg=plan.pitch_deg,
        max_depth_frac=depth[0],
        commanded_past_bottom_mm=commanded_depth_mm,
        notes_on=[e.number for e in ons],
        events=list(events),
    )


def _is_default(cfg: dict) -> bool:
    return ml.OUT.exists() and ml.scene_xml(cfg) == ml.OUT.read_text()


def perturb_pose(cfg: dict, rng: np.random.Generator, xy_mm: float, yaw_deg: float) -> dict:
    """The keyboard somewhere slightly different from where the arm thinks it is."""
    po = dict(cfg["pose"])
    po["x"] += rng.normal(0.0, xy_mm / 1000.0)
    po["y"] += rng.normal(0.0, xy_mm / 1000.0)
    po["yaw_deg"] += rng.normal(0.0, yaw_deg)
    return {**cfg, "pose": po}


def run_suite(
    cfg: dict,
    trials: int = 1,
    xy_mm: float = 0.0,
    yaw_deg: float = 0.0,
    seed: int = 0,
    twin: bool = True,
    pp: PressParams | None = None,
) -> list[PressResult]:
    rng = np.random.default_rng(seed)
    ik = make_ik()
    out = []
    for _ in range(trials):
        for key in ml.keys(cfg):
            true = perturb_pose(cfg, rng, xy_mm, yaw_deg) if (xy_mm or yaw_deg) else cfg
            out.append(run_press(cfg, key.note, true, pp, twin, ik))
    return out


def summarize(results: list[PressResult]) -> dict:
    n = len(results)
    succ = sum(r.success for r in results)
    clean = sum(r.clean for r in results)
    vel = [r.velocity for r in results if r.velocity is not None]

    def rate(k: int) -> dict:
        lo, hi = wilson(k, n)
        return {"k": k, "n": n, "rate": k / n, "ci95": [lo, hi]}

    return {
        "success": rate(succ),
        "clean": rate(clean),
        "unplanned": sum(not r.planned for r in results),
        "velocity": {
            "n": len(vel),
            "median": float(np.median(vel)) if vel else None,
            "min": min(vel) if vel else None,
            "max": max(vel) if vel else None,
        },
        "commanded_past_bottom_mm_median": float(
            np.median([r.commanded_past_bottom_mm for r in results if r.planned] or [0.0])
        ),
        "failed_notes": sorted({r.note for r in results if not r.success}),
        "unclean_notes": sorted({r.note for r in results if r.success and not r.clean}),
    }


@app.command("build")
def build_cmd() -> None:
    """Write sim/assets/so101/scene_minilab.xml from config/minilab.yaml."""
    path = ml.build()
    m = ml.load_scene()
    typer.echo(f"-> {path}  (nq {m.nq}, ngeom {m.ngeom}, nu {m.nu})")


@app.command()
def reach(
    x_min: float = 0.17, x_max: float = 0.34, x_step: float = 0.01, y_max: float = 0.06
) -> None:
    """Count the keys with a press plan for each keyboard placement (kinematics only)."""
    cfg = ml.load_config()
    xs = np.arange(x_min, x_max + 1e-9, x_step)
    ys = np.arange(-y_max, y_max + 1e-9, 0.03)
    rows = reach_table(cfg, xs, ys)
    typer.echo("keys with a plan / of which straight down, per keyboard centre (x forward, y left)")
    typer.echo("  x\\y   " + "  ".join(f"{y:+.2f}" for y in ys))
    for x in xs:
        cells = [r for r in rows if abs(r["x"] - x) < 1e-9]
        typer.echo(
            f"  {x:.2f}  " + "  ".join(f"{r['keys']:2d}/{r['straight_down']:2d}" for r in cells)
        )


@app.command()
def press(
    note: int = 60, ideal: bool = typer.Option(False, help="nominal servos, no twin")
) -> None:
    """Press one key in sim and print the MIDI events and the score."""
    r = run_press(ml.load_config(), note, twin=not ideal)
    if not r.planned:
        typer.echo(f"note {note}: no press plan (out of reach at this keyboard pose)")
        raise typer.Exit(1)
    for e in r.events:
        typer.echo(f"  t={e.t:6.3f}  {e.kind:9s} note {e.number} vel {e.value}")
    typer.echo(
        f"note {note}: success={r.success} clean={r.clean} velocity={r.velocity} "
        f"pitch={r.pitch_deg:g} deg depth={r.max_depth_frac:.2f} of travel "
        f"command ended {r.commanded_past_bottom_mm:+.1f} mm from bottom-out"
    )


@app.command()
def suite(
    trials: int = 1,
    xy_mm: float = typer.Option(0.0, help="sd of the keyboard position error, mm"),
    yaw_deg: float = typer.Option(0.0, help="sd of the keyboard yaw error, deg"),
    seed: int = 0,
    ideal: bool = typer.Option(False, help="nominal servos, no twin"),
    open_loop: bool = typer.Option(False, help="fixed 2 mm overpress, no stop on note-on"),
    no_roll: bool = typer.Option(False, help="leave the wrist roll at 0 (no finger alignment)"),
    out: Path | None = None,
) -> None:
    """Press every key `trials` times and report success with a Wilson 95 % interval."""
    cfg = ml.load_config()
    pp = PressParams(stop_on_note=not open_loop, align_roll=not no_roll)
    results = run_suite(cfg, trials, xy_mm, yaw_deg, seed, twin=not ideal, pp=pp)
    summary = summarize(results)
    out = out or REPO / "runs" / "minilab_sim" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    meta = {"trials": trials, "xy_mm": xy_mm, "yaw_deg": yaw_deg, "seed": seed, "twin": not ideal}
    meta.update(open_loop=open_loop, align_roll=not no_roll)
    rows = [{k: v for k, v in asdict(r).items() if k != "events"} for r in results]
    (out / "summary.json").write_text(
        json.dumps({"args": meta, "config_measured": cfg["measured"], **summary}, indent=2)
    )
    (out / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"-> {out}")


if __name__ == "__main__":
    app()
