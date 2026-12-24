"""Learn where to aim after a failed try (`rig/retry.py`), by batch Q-learning in the twin.

    sim-retry collect --out d0.npz --start 1000000 --seconds 900     # one core, run several
    sim-retry fit --data 'd*.npz' --out retry.pt
    sim-retry eval --arm rl --model retry.pt --twin far --start 60000 --n 200 --out rl_far.json

The state is only what the real arm knows after a try: the outcome, the new photo and the encoders,
turned into the jaw frame (x across the fingers, y along them). The action is a shift of the last
aim in that frame. Reward: 1 for a placed cube, discounted by GAMMA per extra try.
"""

from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import numpy as np
import typer

from robot_manipulator.rig import retry as rt

app = typer.Typer(add_completion=False, help=__doc__)
GAMMA, REACH, TRIES = 0.85, 0.034, 3
OUTCOMES = (rt.EMPTY, rt.DROPPED, rt.PLACED, rt.BLOCKED)
ONE = 14  # features per try
S_DIM = 2 * ONE + 3


def frame(jaw: float) -> np.ndarray:
    """Rows: across the fingers, along them."""
    c, s = np.cos(jaw), np.sin(jaw)
    return np.array([[c, s], [-s, c]])


def _one(t: rt.Try, R: np.ndarray, aim: np.ndarray) -> np.ndarray:
    seen = t.after is not None
    miss = R @ t.miss if seen and t.outcome == rt.PLACED else np.zeros(2)
    moved = R @ (t.after - t.cube) if seen and t.outcome != rt.PLACED else np.zeros(2)
    cm = np.r_[miss, moved, R @ (t.aim.cube - aim), R @ t.lag[:2], t.lag[2]] / 0.01
    return np.r_[[t.outcome == o for o in OUTCOMES], np.clip(cm, -6, 6), 1.0]


def features(tries: list[rt.Try]) -> np.ndarray:
    t = tries[-1]
    R = frame(t.jaw)
    prev = _one(tries[-2], R, t.aim.cube) if len(tries) > 1 else np.zeros(ONE)
    where = t.after if t.after is not None else t.cube
    return np.r_[_one(t, R, np.zeros(2)), prev, (where[0] - 0.2) / 0.05, where[1] / 0.1, t.jaw]


def shifted(tries: list[rt.Try], a: np.ndarray) -> rt.Aim:
    t = tries[-1]
    d = frame(t.jaw).T @ np.asarray(a, float)
    return rt.Aim(t.aim.cube + d, t.aim.place + d, t.aim.turn).clipped()


def action_of(tries: list[rt.Try], aim: rt.Aim) -> np.ndarray:
    t = tries[-1]
    return frame(t.jaw) @ (aim.cube - t.aim.cube)


# ---------------------------------------------------------------- data
@app.command()
def collect(
    out: Path,
    start: int = 1_000_000,
    seconds: float = 900,
    model: Path | None = typer.Option(None, help="explore around this policy instead of the rule"),
    twin: str = "ring",
) -> None:
    """Commands with explored corrections: 60 % near the rule or policy, 40 % anywhere."""
    from robot_manipulator.sim.envs.cube_retry import CubeRetry

    env, rng, t0, seed = CubeRetry(twin, TRIES), np.random.default_rng(start), time.time(), start
    best = load_policy(model) if model else rt.searching
    rows = {k: [] for k in ("s", "a", "ok", "s2", "more", "true", "k")}
    while time.time() - t0 < seconds:
        tries, done = env.step(rt.Aim()) if env.reset(seed) == [] else ([], True)
        seed += 1
        while not done:
            s, t = features(tries), tries[-1]
            true = frame(t.jaw) @ -(env.bias + t.aim.cube)  # the shift that would be exact
            if rng.random() < 0.6:
                a = action_of(tries, best(tries)) + rng.normal(0, 0.004, 2)
            else:
                th, r = rng.uniform(0, 2 * np.pi), REACH * np.sqrt(rng.random())
                a = r * np.array([np.cos(th), np.sin(th)])
            aim = shifted(tries, a)
            a, k = action_of(tries, aim), len(tries)
            tries, done = env.step(aim)
            row = (s, a, env.success, features(tries), not done, true, k)
            for key, v in zip(rows, row, strict=True):
                rows[key].append(v)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.array(v, np.float32) for k, v in rows.items()})
    typer.echo(f"{seed - start} commands, {len(rows['ok'])} corrections -> {out}")


# ---------------------------------------------------------------- learning
def _nets(n_in: int, n_out: int, k: int):
    from torch import nn

    return nn.ModuleList(
        nn.Sequential(
            nn.Linear(n_in, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, n_out)
        )
        for _ in range(k)
    )


def _sa(s, a):
    import torch

    return torch.cat([s, a / 0.01, (a / 0.01) ** 2], -1)


def _train(nets, x, y, loss, epochs: int, seed: int) -> list[float]:
    """Each net leaves out its own fifth of the rows; returns the best held-out losses."""
    import copy

    import torch

    held = []
    for i, net in enumerate(nets):
        g = torch.Generator().manual_seed(seed + i)
        fold = torch.randperm(len(x), generator=g)
        va, tr = fold[: len(x) // 5], fold[len(x) // 5 :]
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best, keep = np.inf, None
        for _ in range(epochs):
            for b in tr[torch.randperm(len(tr), generator=g)].split(256):
                opt.zero_grad()
                loss(net(x[b]), y[b]).backward()
                opt.step()
            sched.step()
            with torch.no_grad():
                v = float(loss(net(x[va]), y[va]))
            if v < best:
                best, keep = v, copy.deepcopy(net.state_dict())
        net.load_state_dict(keep)
        held.append(best)
    return held


def _candidates() -> np.ndarray:
    g = np.arange(-REACH, REACH + 1e-9, 0.002)
    c = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    return c[np.linalg.norm(c, axis=1) <= REACH]


def _score(nets, s, cand):
    """Mean over the ensemble minus its spread, for every candidate: [states, candidates]."""
    import torch

    n, m = len(s), len(cand)
    x = _sa(
        s[:, None].expand(n, m, -1).reshape(n * m, -1), cand[None].expand(n, m, 2).reshape(-1, 2)
    )
    p = torch.stack([torch.sigmoid(net(x)).reshape(n, m) for net in nets])
    return p.mean(0) - 0.5 * p.std(0)


@app.command()
def fit(data: str, out: Path, epochs: int = 40, seed: int = 0, nets: int = 5) -> None:
    """Backward induction: the last try is worth P(success); the one before also its next chance."""
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    d = [np.load(f) for f in sorted(glob.glob(data))]
    col = {k: torch.tensor(np.concatenate([x[k] for x in d])) for k in d[0].files}
    s, a, ok, k = col["s"], col["a"], col["ok"], col["k"]
    last, first, reg = _nets(S_DIM + 4, 1, nets), _nets(S_DIM + 4, 1, nets), _nets(S_DIM, 2, nets)
    bce = lambda p, y: F.binary_cross_entropy_with_logits(p[:, 0], y)  # noqa: E731
    h_last = _train(last, _sa(s, a), ok, bce, epochs, seed)
    cand = torch.tensor(_candidates(), dtype=torch.float32)
    i = k == 1
    with torch.no_grad():
        nxt = torch.cat([_score(last, b, cand).max(1).values for b in col["s2"][i].split(256)])
    y = ok[i] + (1 - ok[i]) * col["more"][i] * GAMMA * nxt.clamp(0, 1)
    h_first = _train(first, _sa(s[i], a[i]), y, bce, epochs, seed)
    mse = lambda p, y: F.mse_loss(p, y)  # noqa: E731
    h_reg = _train(reg, s, col["true"] / 0.01, mse, epochs, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {n: m.state_dict() for n, m in (("last", last), ("first", first), ("reg", reg))}, out
    )
    base = float(ok.mean())
    ent = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    typer.echo(
        f"{len(s)} corrections, {base:.0%} succeed; held-out log loss {np.mean(h_last):.3f} "
        f"(constant guess {ent:.3f}), first {np.mean(h_first):.3f}, "
        f"offset error {10 * np.sqrt(np.mean(h_reg)):.1f} mm rms per axis -> {out}"
    )


def load_policy(path: Path, kind: str = "rl"):
    """A rule like those in `rig/retry.py`, from a fitted file. kind: rl or regression."""
    import torch

    w = torch.load(path, map_location="cpu", weights_only=True)
    k = len({n.split(".")[0] for n in w["last"]})
    last, first, reg = _nets(S_DIM + 4, 1, k), _nets(S_DIM + 4, 1, k), _nets(S_DIM, 2, k)
    for name, net in (("last", last), ("first", first), ("reg", reg)):
        net.load_state_dict(w[name])
    cand = torch.tensor(_candidates(), dtype=torch.float32)

    @torch.no_grad()
    def choose(tries: list[rt.Try]) -> rt.Aim:
        if not tries:
            return rt.Aim()
        s = torch.tensor(features(tries), dtype=torch.float32)[None]
        if kind == "regression":
            a = torch.stack([n(s)[0] for n in reg]).mean(0).numpy() * 0.01
        else:
            nets = first if len(tries) < TRIES - 1 else last
            a = cand[_score(nets, s, cand)[0].argmax()].numpy()
        return shifted(tries, a)

    return choose


# ---------------------------------------------------------------- evaluation
@app.command()
def eval(
    arm: str,
    out: Path,
    twin: str = "wide",
    start: int = 44000,
    n: int = 50,
    model: Path | None = None,
) -> None:
    """arm: a rule's name, `rl` or `regression`. Only failed first tries differ between arms."""
    from robot_manipulator.sim.envs.cube_retry import CubeRetry

    rule = rt.RULES[arm] if arm in rt.RULES else load_policy(model, arm)
    env, rows = CubeRetry(twin, TRIES), []
    for seed in range(start, start + n):
        tries, done = env.reset(seed), False
        while not done and (aim := rule(tries)) is not None:
            tries, done = env.step(aim)
        rows.append(
            {
                "seed": seed,
                "tries": len(tries),
                "ok": env.success,
                "off": env.off,
                "seconds": round(env.seconds, 1),
                "saw": [t.outcome for t in tries],
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"arm": arm, "twin": twin, "rows": rows}))
    typer.echo(f"{arm} {twin}: {sum(r['ok'] for r in rows)}/{n}")


@app.command()
def compare(files: list[Path], base: str = "searching") -> None:
    """Paired table from `eval` files: second try after a failed first, and overall."""
    from collections import defaultdict

    from scipy.stats import binomtest

    got = defaultdict(dict)
    for f in files:
        d = json.loads(f.read_text())
        got[d["arm"]].update({(d["twin"], r["seed"]): r for r in d["rows"]})
    twins = sorted({k[0] for k in got[base]})

    def ci(k, n):
        c = binomtest(k, n).proportion_ci(method="wilson")
        return f"{k}/{n} = {k / n:.0%} [{c.low:.0%}-{c.high:.0%}]"

    for arm, rows in got.items():
        if rows.keys() != got[base].keys():
            typer.echo(f"{arm}: other seeds than {base}, not paired")
            continue
        for tw in [*twins, "pooled"]:
            keys = [k for k in rows if tw in (k[0], "pooled")]
            hard = [k for k in keys if not (got[base][k]["ok"] and got[base][k]["tries"] == 1)]
            hard = [k for k in hard if not (got[base][k]["off"] and got[base][k]["tries"] == 1)]
            second = {k: rows[k]["ok"] and rows[k]["tries"] == 2 for k in hard}
            ref = {k: got[base][k]["ok"] and got[base][k]["tries"] == 2 for k in hard}
            up = sum(second[k] and not ref[k] for k in hard)
            down = sum(ref[k] and not second[k] for k in hard)
            p = binomtest(up, up + down).pvalue if up + down else 1.0
            sec = np.mean([rows[k]["seconds"] for k in keys])
            typer.echo(
                f"{arm:11s} {tw:6s} second try {ci(sum(second.values()), len(hard))}, "
                f"vs {base} +{up} -{down} p={p:.3g}; within {TRIES}: "
                f"{ci(sum(rows[k]['ok'] for k in keys), len(keys))}; {sec:.1f} s"
            )
        for what in OUTCOMES:
            hard = [k for k in rows if rows[k]["saw"][0] == what and len(rows[k]["saw"]) > 1]
            if hard:
                win = sum(rows[k]["ok"] and rows[k]["tries"] == 2 for k in hard)
                typer.echo(f"{'':11s} first try {what:8s} -> second ok {win}/{len(hard)}")


if __name__ == "__main__":
    app()
