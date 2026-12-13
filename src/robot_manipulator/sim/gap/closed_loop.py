"""Closed-loop twin check: score harness reach runs (sim or real) the same way.

An actuator fit can predict open-loop replay well and still be wrong closed-loop (2026-10-18:
v2 fit, held-out steps 6.6 mrad, but its policy hunted on the real arm). The test that matters
is whether a fixed policy behaves the same on the twin as on the arm. Run the same policies,
targets and flags (``harness reach --settle``) on both and compare:

- final accuracy: success within 2 cm, median and p90 final distance;
- hunting: the fraction of episodes in which the ``Oscillation`` guard would trip (replayed
  offline over the logged q/dq), and command direction reversals per second in the second half;
- smoothness: SPARC of the joint-speed norm and log dimensionless jerk of q, over the episode
  (``eval.smoothness``). On the real arm (n = 20 each) both separate the calm box policy from the
  hunting fit policy with non-overlapping bootstrap intervals (SPARC -1.77 vs -2.86, LDJ -14.5 vs
  -16.6); the reversal rate overlaps (box 24 [19-129]/s, bimodal).

    uv run gap closed-loop runs/harness/<real_run> runs/harness/<sim_run> ...
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from robot_manipulator.eval.smoothness import log_dimensionless_jerk, reversals_per_s, sparc
from robot_manipulator.eval.stats import bootstrap_ci

SETTLED_AFTER_S = 2.0  # reversals are counted after this, once the reach itself is over
MIN_STEP = 1e-4  # rad; smaller command changes don't count as a direction


def _episode(path: Path) -> dict:
    import pyarrow.parquet as pq

    from robot_manipulator.harness.skill import Oscillation

    t = pq.read_table(path).to_pandas()
    q = t[[f"q_{i}" for i in range(6)]].to_numpy()
    dq = t[[f"dq_{i}" for i in range(6)]].to_numpy()
    cmd = t[[f"q_safe_{i}" for i in range(5)]].to_numpy()
    time = t["t"].to_numpy() - t["t"].iloc[0]
    guard, tripped_at = Oscillation(), None
    for k in range(len(t)):
        if guard.check({"q": q[k], "dq": dq[k]}, SimpleNamespace(t=time[k])) == "failure":
            tripped_at = float(time[k])
            break
    late = time >= SETTLED_AFTER_S
    hz = (len(time) - 1) / max(float(time[-1]), 1e-9)
    return {
        "tripped_at_s": tripped_at,
        "cmd_flips_per_s": reversals_per_s(cmd[late], hz, MIN_STEP),
        "sparc": sparc(np.linalg.norm(dq[:, :5], axis=1), hz),
        "ldj": log_dimensionless_jerk(q[:, :5], hz),
    }


def _median(eps: list[dict], key: str) -> float | None:
    return float(np.median([e[key] for e in eps])) if eps else None


def score_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    eps = [_episode(p) for p in sorted((run_dir / "traj").glob("traj_reach_*.parquet"))]
    return {
        "run": run_dir.name,
        "backend": summary.get("backend"),
        "policy": Path(summary.get("policy", "")).parent.name,
        "actuator_fit": summary.get("actuator_fit"),
        "play_deg": summary.get("play_deg") or [0.0],
        "quant_deg": summary.get("quant_deg") or 0.0,
        "n": len(eps),
        "success_rate": summary.get("success_rate"),
        "median_cm": 100 * summary["median_final_dist_m"],
        "p90_cm": 100 * summary["p90_final_dist_m"],
        "guard_trips": int(sum(e["tripped_at_s"] is not None for e in eps)),
        "guard_trip_rate": float(np.mean([e["tripped_at_s"] is not None for e in eps]))
        if eps
        else None,
        "cmd_flips_per_s": _median(eps, "cmd_flips_per_s"),
        "sparc": _median(eps, "sparc"),
        "sparc_ci95": bootstrap_ci([e["sparc"] for e in eps]) if eps else None,
        "ldj": _median(eps, "ldj"),
    }
