"""What real SO-101 logs say about the twin: arm lag, resting error, jaw drift and lost grasps.

    uv run python tracks/command-pick-place/real_logs.py real   # needs data/armnetbench_v01_so101
    uv run python tracks/command-pick-place/real_logs.py twin   # the same measures on the cube twin

Real: ArmnetBench v0.1 single-arm (Apache 2.0, revision 1db69c8), 2,499 episodes at 20 Hz, joint
targets and measured joints in degrees. Other arms, stock gripper: lags and shapes compare, jaw
angles do not. Intervals are over episodes (bootstrap), not frames.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "armnetbench_v01_so101"
JOINTS = ("pan", "lift", "elbow", "wrist_flex", "wrist_roll")
FPS = 20
CLOSE_GAP = 4.0  # deg, jaw this far more open than commanded = stopped on something


def lag_ms(a: np.ndarray, q: np.ndarray) -> float:
    """Delay that best maps the target onto the measurement (constant offset removed)."""
    if len(a) < 60 or np.ptp(a) < 15:
        return np.nan
    t = np.arange(len(a), dtype=float)
    shifts = np.arange(0, 8.01, 0.25)
    keep = t >= 8
    err = [np.std((q - np.interp(t - s, t, a))[keep]) for s in shifts]
    return 1000 * shifts[int(np.argmin(err))] / FPS


def rest_error(a: np.ndarray, q: np.ndarray, hold: int = 10) -> np.ndarray:
    """Measured minus target wherever the target has been still for ``hold`` frames."""
    if len(a) <= hold:
        return np.empty(0)
    w = np.lib.stride_tricks.sliding_window_view(a, hold)
    still = np.ptp(w, axis=1) < 0.3
    return (q - a)[hold - 1 :][still]


def grasps(a: np.ndarray, q: np.ndarray, still: float = 1.0):
    """Stretches of at least 1 s with the jaw stopped on something: (drift, lost)."""
    on = (q - a) > CLOSE_GAP
    edge = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    out = []
    for i, j in zip(edge[::2], edge[1::2], strict=True):
        if j - i < FPS or np.std(q[i + 5 : j]) > 5:
            continue
        end = min(j + 5, len(q) - 1)
        # lost: the jaw closes further although the target did not open
        lost = (
            j < len(q) - 5 and q[end] < q[j - 5] - 3 and np.max(a[j - 5 : end + 1]) < q[j - 5] - 3
        )
        out.append((q[j - 5] - q[i + 5], lost))
    return out


def ci(per_episode: list, stat=np.median, seed: int = 0) -> str:
    x = np.array([v for v in per_episode if np.isfinite(v)])
    r = np.random.default_rng(seed)
    b = [stat(x[r.integers(len(x), size=len(x))]) for _ in range(500)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return f"{stat(x):6.2f} [{lo:.2f}, {hi:.2f}] (n={len(x)})"


def report(episodes) -> None:
    """``episodes``: iterable of (target deg, measured deg), each (T, 6)."""
    lag, rest = [[] for _ in JOINTS], [[] for _ in JOINTS]
    drift, held, lost = [], 0, 0
    for a, q in episodes:
        for k in range(5):
            lag[k].append(lag_ms(a[:, k], q[:, k]))
            e = rest_error(a[:, k], q[:, k])
            rest[k].append(np.median(np.abs(e)) if len(e) else np.nan)
        g = grasps(a[:, 5], q[:, 5])
        drift += [abs(d) for d, x in g if not x]
        held += bool(g)
        lost += any(x for _, x in g)
    for k, name in enumerate(JOINTS):
        r = ci(rest[k]) if np.isfinite(rest[k]).any() else "none"
        lo, hi = np.nanpercentile(lag[k], [5, 95])
        print(f"{name:11s} lag ms {ci(lag[k])}, 5-95 % {lo:.0f}-{hi:.0f}   error at rest deg {r}")
    if drift:
        print(f"jaw drift while holding, deg: {ci(drift)}, p95 {np.percentile(drift, 95):.1f}")
    print(f"episodes with a hold {held}, of these with a lost grip {lost}")


def real(task: str = "") -> None:
    import pyarrow.parquet as pq

    m = pq.read_table(DATA / "meta/episodes/chunk-000/file-000.parquet").to_pydict()
    z = np.load(DATA / "joints.npz")
    a, q = z["a"], z["q"]
    span = {
        e: (i, j)
        for e, i, j in zip(
            m["episode_index"], m["dataset_from_index"], m["dataset_to_index"], strict=True
        )
    }
    assert all((z["e"][i] == e) and (z["e"][j - 1] == e) for e, (i, j) in span.items())
    cols = (m["episode_index"], m["policy_type"], m["success_class"], m["tasks"])
    kind = {e: (p, c, str(t)) for e, p, c, t in zip(*cols, strict=True)}
    for name, want in (("teleoperated", True), ("policies", False)):
        ids = [e for e, v in kind.items() if (v[0] == "teleoperated") == want and task in v[2]]
        print(f"\n{name}, {len(ids)} episodes")
        report([(a[slice(*span[e])], q[slice(*span[e])]) for e in ids])
    print("\nlost grip by task and outcome (policies): episodes with a loss / with a hold")
    rows: dict = {}
    for e, (p, s, t) in kind.items():
        if p == "teleoperated":
            continue
        g = grasps(a[slice(*span[e]), 5], q[slice(*span[e]), 5])
        r = rows.setdefault((t[2:44], s), [0, 0, 0])
        r[0] += any(x for _, x in g)
        r[1] += bool(g)
        r[2] += 1
    for k, r in sorted(rows.items()):
        print(f"  {k[0]:44s} {k[1]:11s} {r[0]:4d} / {r[1]:4d}  of {r[2]}")


def twin(n: int = 40) -> None:
    """The cube twin at the same 20 Hz, target logged after the measurement as in LeRobot."""
    from robot_manipulator.rig.arm import HZ, rate_limit
    from robot_manipulator.sim.envs import cube_place as cp
    from robot_manipulator.sim.train_cube import make_env

    every = int(HZ / FPS)
    for name in ("train", "fleet_lag", "shifted"):
        env, eps = make_env(name), []
        for s in range(n):
            obs, _ = env.reset(seed=60_000 + s)
            act, log = cp.Scripted(), []
            for _ in range(cp.EP_STEPS):
                a = act(obs)
                env.tip_cmd, env.d_roll, env.grip_cmd, q_t = cp.advance(
                    env.ik, env.tip_cmd, env.d_roll, env.grip_cmd, a, env.cmd
                )
                for i in range(cp.TICKS):
                    env.cmd = rate_limit(env.cmd, q_t, env.lo, env.hi, cp.MAX_VEL / HZ)
                    if i % every == 0:
                        log.append((np.degrees(env.cmd), np.degrees(env.q_meas())))
                    env.be.command(env.cmd)
                env.last_a = a
                obs = env._obs()
            eps.append(tuple(np.array(x) for x in zip(*log, strict=True)))
        print(f"\ntwin {name}, {n} episodes")
        # the PincOpen closes towards 0 from negative angles: flip it so that open is positive
        report([(a * [1, 1, 1, 1, 1, -1], q * [1, 1, 1, 1, 1, -1]) for a, q in eps])


if __name__ == "__main__":
    real(*sys.argv[2:]) if sys.argv[1:2] == ["real"] else twin()
