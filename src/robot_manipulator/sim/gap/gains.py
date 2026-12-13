"""Servo gain sweep: what P / D / acceleration on the STS3215 do to tracking (`uv run gap sweep`).

The hobby-servo version of "Tune to Learn" (Bronars, Park, Agrawal 2026): there the joint PD
gains of a Franka are swept; here the same knobs live inside each Feetech servo as registers:

- ``P_Coefficient`` / ``D_Coefficient`` / ``I_Coefficient`` (EEPROM; LeRobot rewrites them on
  every connect, so the next normal session restores our defaults from ``hw.follower``),
- ``Acceleration`` (RAM, units of 100 steps/s^2; LeRobot sets 254 = its fastest profile).

A plan (``config/gain_sweep.yaml``) lists named settings. For each one the sweep connects with
those registers (torque off while writing, the arm parked at rest), replays the same motions
(default: ``steps`` then ``sine_all``) through the same SafetyFilter, parks and releases. The last
setting is always the default one, so the arm ends where every other tool expects it.

On ``--backend sim`` each setting is a *surrogate* twin: the twin's position gain is scaled by
P / P_default and its damping by D / D_default, and the command is passed through the servo's
acceleration profile. That mapping is a hypothesis (static stiffness is ~proportional to P,
``gap.stiffness``); the real sweep is what tests it.

Metrics per joint (``step_metrics``): for every commanded step edge, the 10-90 % rise time, the
overshoot (% of the step), the settled error over the last 0.3 s of the hold, and the time to stay
within 0.02 rad. Summaries carry n and a bootstrap 95 % interval of the median.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from robot_manipulator.hw.follower import DEFAULT_PID, JOINT_PID
from robot_manipulator.sim.gap.replay import ReplayTrace

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
DEFAULT_ACCEL = 254  # LeRobot configure_motors()
STEP_MIN_RAD = 0.05  # a command jump at least this large is a step edge
SETTLE_TOL_RAD = 0.02
TAIL_S = 0.3
STEPS_PER_RAD = 4096 / (2 * np.pi)


@dataclass
class GainSetting:
    name: str
    pid: dict[str, tuple[int, int, int]] = field(default_factory=dict)  # joints not listed: default
    accel: int = DEFAULT_ACCEL

    def gains(self, joint: str) -> tuple[int, int, int]:
        return tuple(self.pid.get(joint, JOINT_PID.get(joint, DEFAULT_PID)))  # type: ignore[return-value]

    @property
    def is_default(self) -> bool:
        return self.accel == DEFAULT_ACCEL and all(
            self.gains(j) == JOINT_PID.get(j, DEFAULT_PID) for j in ARM
        )


def load_plan(path: str | Path) -> list[GainSetting]:
    """Settings from yaml. ``all`` sets every arm joint; per-joint keys override it. A default
    setting is appended if the plan does not end with one (restores the registers)."""
    cfg = yaml.safe_load(Path(path).read_text())
    out = []
    for s in cfg["settings"]:
        pid: dict[str, tuple[int, int, int]] = {}
        if "all" in s:
            pid = {j: tuple(s["all"]) for j in ARM}
        for j in ARM:
            if j in s:
                pid[j] = tuple(s[j])
        for j, g in pid.items():
            if len(g) != 3 or not all(0 <= int(v) <= 254 for v in g):
                raise ValueError(f"{s['name']}: {j} gains must be (P, I, D) in 0..254, got {g}")
        accel = int(s.get("accel", DEFAULT_ACCEL))
        if not 0 <= accel <= 254:
            raise ValueError(f"{s['name']}: accel must be 0..254")
        out.append(GainSetting(str(s["name"]), pid, accel))
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate setting names in {path}")
    if not out or not out[-1].is_default:
        out.append(GainSetting("default_restore"))
    return out


# ---------------------------------------------------------------------------------- sim surrogate


def accel_rad_s2(accel: int) -> float:
    """Servo acceleration register -> rad/s^2 (0 means no limit on the STS series)."""
    return float("inf") if accel == 0 else accel * 100 / STEPS_PER_RAD


class AccelLimiter:
    """Command shaping like the servo's acceleration profile: velocity of the internal goal
    changes by at most ``a_max * dt`` per tick, and it decelerates in time to stop on the goal."""

    def __init__(self, a_max: float, dt: float, q0: np.ndarray) -> None:
        self.a, self.dt = a_max, dt
        self.x = np.asarray(q0, dtype=np.float64).copy()
        self.v = np.zeros_like(self.x)

    def __call__(self, goal: np.ndarray) -> np.ndarray:
        if not np.isfinite(self.a):
            self.x = np.asarray(goal, dtype=np.float64).copy()
            return self.x.copy()
        err = goal - self.x
        v_stop = np.sign(err) * np.sqrt(2 * self.a * np.abs(err))  # fastest speed that can stop
        dv = np.clip(v_stop - self.v, -self.a * self.dt, self.a * self.dt)
        self.v = self.v + dv
        step = self.v * self.dt
        over = np.abs(step) > np.abs(err)  # don't pass the goal
        step[over] = err[over]
        self.v[over] = 0.0
        self.x = self.x + step
        return self.x.copy()


def surrogate_model(setting: GainSetting, actuator_fit: str | Path | None = None):
    """The twin for one setting: kp x P/P_default, damping x D/D_default per arm joint."""
    from robot_manipulator.sim.model import (
        JOINTS,
        actuator_ids,
        apply_actuator_fit,
        joint_dof_adr,
        load_model,
    )

    model = load_model()
    if actuator_fit is not None:
        apply_actuator_fit(model, actuator_fit)
    act, dof = actuator_ids(model, JOINTS), joint_dof_adr(model, JOINTS)
    for j, name in enumerate(JOINTS):
        if name not in ARM:
            continue
        p0, _, d0 = JOINT_PID.get(name, DEFAULT_PID)
        p, _, d = setting.gains(name)
        kp = p / p0
        model.actuator_gainprm[act[j], 0] *= kp
        model.actuator_biasprm[act[j], 1] *= kp
        model.dof_damping[dof[j]] *= max(d, 1) / max(d0, 1)
    return model


class AccelBackend:
    """Wraps a backend so every command goes through the servo acceleration profile (sim only)."""

    def __init__(self, inner: Any, accel: int, hz: float) -> None:
        self.inner, self.accel, self.hz = inner, accel, hz
        self.joint_names = inner.joint_names
        self._lim: AccelLimiter | None = None

    def reset(self, q0):
        self._lim = AccelLimiter(accel_rad_s2(self.accel), 1 / self.hz, np.asarray(q0))
        return self.inner.reset(q0)

    def read(self):
        return self.inner.read()

    def command(self, q):
        if self._lim is None:
            self._lim = AccelLimiter(
                accel_rad_s2(self.accel), 1 / self.hz, np.asarray(self.inner.read()["q"])
            )
        self.inner.command(self._lim(np.asarray(q, dtype=np.float64)))

    def close(self):
        self.inner.close()


# ---------------------------------------------------------------------------------------- metrics


def step_metrics(trace: ReplayTrace, hz: float) -> dict[str, list[dict]]:
    """Per arm joint, one dict per step edge in the *sent* command."""
    q, cmd = np.asarray(trace.q), np.asarray(trace.q_cmd)
    tail = max(1, int(round(TAIL_S * hz)))
    out: dict[str, list[dict]] = {}
    for j, name in enumerate(ARM):
        jumps = np.flatnonzero(np.abs(np.diff(cmd[:, j])) > 1e-9)
        # group consecutive changing ticks (a velocity-capped step ramps over several ticks)
        edges, start = [], None
        for k in jumps:
            if start is None:
                start, last = k, k
            elif k == last + 1:
                last = k
            else:
                edges.append((start, last))
                start, last = k, k
        if start is not None:
            edges.append((start, last))
        res = []
        for n, (a, b) in enumerate(edges):
            end = edges[n + 1][0] if n + 1 < len(edges) else len(cmd) - 1
            c0, c1 = cmd[a, j], cmd[b + 1, j]
            size = c1 - c0
            if abs(size) < STEP_MIN_RAD or end - b < 2 * tail:
                continue
            seg = q[a : end + 1, j]
            frac = (seg - q[a, j]) / (c1 - q[a, j]) if abs(c1 - q[a, j]) > 1e-6 else seg * 0
            t10 = np.argmax(frac >= 0.1) if np.any(frac >= 0.1) else None
            t90 = np.argmax(frac >= 0.9) if np.any(frac >= 0.9) else None
            err = np.abs(seg - c1)
            outside = np.flatnonzero(err > SETTLE_TOL_RAD)
            settled_at = (
                None
                if len(outside) and outside[-1] >= len(seg) - 1
                else ((outside[-1] + 1) if len(outside) else 0)
            )
            res.append(
                {
                    "size_rad": float(size),
                    "rise_s": None if t10 is None or t90 is None else float((t90 - t10) / hz),
                    "overshoot_pct": float(max(0.0, (frac.max() - 1.0) * 100)),
                    "settle_err_rad": float(np.mean(np.abs(q[end - tail + 1 : end + 1, j] - c1))),
                    "settle_s": None if settled_at is None else float(settled_at / hz),
                }
            )
        out[name] = res
    return out


def boot_median_ci(x: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    v = np.asarray([a for a in x if a is not None], dtype=np.float64)
    if len(v) == 0:
        return (float("nan"),) * 3  # type: ignore[return-value]
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(v, size=(n_boot, len(v)), replace=True), axis=1)
    return float(np.median(v)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def summarize(per_setting: dict[str, dict[str, list[dict]]]) -> dict:
    """{setting: {joint: {metric: {median, lo, hi, n}}}}"""
    out: dict = {}
    for s, joints in per_setting.items():
        out[s] = {}
        for j, edges in joints.items():
            out[s][j] = {}
            for m in ("rise_s", "overshoot_pct", "settle_err_rad", "settle_s"):
                vals = [e[m] for e in edges]
                med, lo, hi = boot_median_ci(vals)
                out[s][j][m] = {
                    "median": med,
                    "lo": lo,
                    "hi": hi,
                    "n": sum(v is not None for v in vals),
                    "n_edges": len(vals),
                }
    return out


def report_md(summary: dict, settings: list[GainSetting], meta: dict) -> str:
    lines = [
        f"# Gain sweep ({meta.get('backend')}{', live' if meta.get('live') else ''})",
        "",
        "Median per step edge, [bootstrap 95 % CI of the median], n edges. "
        f"Settle err = mean |q - cmd| over the last {TAIL_S} s of each hold. "
        f"Settle s = time to stay within {SETTLE_TOL_RAD} rad "
        "(n counts only edges that settled).",
        "",
    ]
    if meta.get("backend") == "sim":
        lines += [
            "**Sim surrogate**: twin kp x P/P_default, damping x D/D_default, command shaped "
            "by the acceleration register. A hypothesis until the real sweep confirms it.",
            "",
        ]
    for j in ARM:
        head = "| setting | P,I,D | accel | rise s | overshoot % | settle err mrad | settle s |"
        lines += [f"## {j}", "", head, "|---|---|---|---|---|---|---|"]
        for s in settings:
            if s.name not in summary:
                continue
            m = summary[s.name][j]

            def f(k: str, scale: float = 1.0, fmt: str = "{:.2f}") -> str:
                d = m[k]
                if not np.isfinite(d["median"]):
                    return f"- (0/{d['n_edges']})"
                return (
                    f"{fmt.format(d['median'] * scale)} [{fmt.format(d['lo'] * scale)}, "
                    f"{fmt.format(d['hi'] * scale)}] n={d['n']}"
                )

            cells = [
                s.name,
                ",".join(map(str, s.gains(j))),
                str(s.accel),
                f("rise_s"),
                f("overshoot_pct", fmt="{:.0f}"),
                f("settle_err_rad", 1000, "{:.1f}"),
                f("settle_s"),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def write_results(out: Path, settings: list[GainSetting], per_setting: dict, meta: dict) -> dict:
    summary = summarize(per_setting)
    (out / "metrics.json").write_text(json.dumps(per_setting, indent=1) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "summary.md").write_text(report_md(summary, settings, meta) + "\n")
    return summary
