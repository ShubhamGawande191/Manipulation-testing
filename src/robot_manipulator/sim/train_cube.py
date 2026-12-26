"""Cube pick and place (`sim/envs/cube_place.py`): demos, imitation, imitation + RL, paired eval.

    uv run sim-cube demos --out runs/cube/demos.npz --steps 40000
    uv run sim-cube dagger --demos runs/cube/demos.npz --out runs/cube/il
    uv run sim-cube ppo   --init runs/cube/il --out runs/cube/il_rl --total-steps 600000
    uv run sim-cube eval  scripted runs/cube/il runs/cube/il_rl --n 200

Imitation and RL share one network and file (`policy.pt`: observation statistics + actor), so the
runner does not care how a policy was trained. CPU only.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False, help=__doc__)
EVAL_SEED = 50_000  # training and demos use other ranges
TWINS = ("train", "shifted", "clean")


def make_env(twin: str = "train", seed: int = 0, reward: str = "dense", thing=None):
    import dataclasses

    from robot_manipulator.sim.envs import cube_place as cp

    dr = {
        "train": cp.CubeDR(),
        "shifted": cp.SHIFTED,
        "clean": cp.CubeDR(enabled=False),
        # training twin with the lag of public SO-101 logs (tracks/command-pick-place/real_logs.py)
        "fleet_lag": dataclasses.replace(cp.CubeDR(), delay_steps=(4, 5)),
        "exact": cp.EXACT,  # training twin with a perfect camera
        "shifted_exact": dataclasses.replace(
            cp.SHIFTED, bias_xy=(0.0, 0.0), det_std=0.0, yaw_std_deg=0.0
        ),
    }[twin]
    return cp.CubePlaceEnv(dr, seed=seed, reward=reward, thing=thing)


class Policy:
    """Actor saved by `bc` and `ppo`: tanh MLP on normalised observations, clipped to [-1, 1]."""

    def __init__(self, run: str | Path) -> None:
        import torch

        d = torch.load(Path(run) / "policy.pt", weights_only=True)
        self.mean, self.std = d["mean"].numpy(), d["std"].numpy()
        self.w = [(w.numpy(), b.numpy()) for w, b in d["layers"]]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip((obs - self.mean) / self.std, -10, 10)
        for i, (w, b) in enumerate(self.w):
            x = w @ x + b
            if i < len(self.w) - 1:
                x = np.tanh(x)
        return np.clip(x, -1, 1)


def save_actor(out: Path, mean, std, linears) -> None:
    import torch

    out.mkdir(parents=True, exist_ok=True)
    layers = [(m.weight.detach().clone(), m.bias.detach().clone()) for m in linears]
    f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
    torch.save({"mean": f(mean), "std": f(std), "layers": layers}, out / "policy.pt")


def _demo_job(a):
    seed, steps, noise = a
    from robot_manipulator.sim.envs.cube_place import Scripted

    env, X, Y, n, tries, wins = make_env(seed=seed), [], [], 0, 0, 0
    while n < steps:
        s = seed + tries
        obs, _ = env.reset(seed=s)
        # half the episodes with pushes on the arm, so recoveries are in the data; labels stay clean
        ex, done, x, y = Scripted(noise if tries % 2 else 0.0, seed=s), False, [], []
        while not done:
            act = ex(obs)
            x.append(obs)
            y.append(ex.clean)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        n, tries = n + len(x), tries + 1  # failed tries cost interaction too
        if info["success"]:
            X, Y, wins = X + x, Y + y, wins + 1
    return np.array(X), np.array(Y, np.float32), n, tries, wins


@app.command()
def demos(out: Path, steps: int = 100_000, noise: float = 0.25, seed: int = 0, workers: int = 4):
    """Successful scripted episodes from the training twin; ``steps`` counts every step taken."""
    t, chunks = time.time(), workers * 4
    jobs = [(1_000_000 * (seed + 1) + 10_000 * i, steps // chunks, noise) for i in range(chunks)]
    with ProcessPoolExecutor(workers) as ex:
        r = list(ex.map(_demo_job, jobs))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, obs=np.vstack([x[0] for x in r]), act=np.vstack([x[1] for x in r]))
    n, tries, wins = (sum(x[i] for x in r) for i in (2, 3, 4))
    typer.echo(f"{wins}/{tries} episodes kept, {n} env steps, {time.time() - t:.0f} s -> {out}")


def fit(X, Y, out: Path, updates: int, seed: int, net=None, norm=None, batch: int = 1024):
    """Regress the teacher's action from the observation; returns (network, (mean, std))."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    mean, std = norm or (X.mean(0), X.std(0) + 1e-3)
    x = torch.tensor(((X - mean) / std).clip(-10, 10)).float()
    y = torch.tensor(np.asarray(Y, np.float32))
    net = net or nn.Sequential(
        nn.Linear(X.shape[1], 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 5)
    )
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, 1e-5)
    tot = 0.0
    for _ in range(updates):
        j = torch.randint(len(x), (batch,))
        loss = nn.functional.smooth_l1_loss(net(x[j]), y[j], beta=0.2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        tot += loss.item()
    save_actor(out, mean, std, [net[0], net[2], net[4]])
    return net, (mean, std), tot / updates


@app.command()
def bc(
    demos: list[Path] = typer.Option(...),
    out: Path = typer.Option(...),
    updates: int = 12_000,
    seed: int = 0,
    threads: int = 4,
):
    """Plain imitation of the demos. Fails here (0/100): the student copies its own last action."""
    import torch

    torch.set_num_threads(threads)
    d = [np.load(p) for p in demos]
    X, Y = np.vstack([x["obs"] for x in d]), np.vstack([x["act"] for x in d])
    *_, loss = fit(X, Y, out, updates, seed)
    typer.echo(f"{len(X)} samples, mean loss {loss:.4f}")
    cfg = dict(kind="bc", demos=[str(p) for p in demos], samples=len(X), seed=seed)
    (out / "config.json").write_text(json.dumps(cfg))


def _dagger_job(a):
    """The student drives; the teacher only says what it would have done."""
    run, seed, steps, noise = a
    import torch

    from robot_manipulator.sim.envs.cube_place import Scripted

    torch.set_num_threads(1)
    env, pol, X, Y, tries, wins = make_env(seed=seed), Policy(run), [], [], 0, 0
    rng = np.random.default_rng(seed)
    while len(X) < steps:
        obs, _ = env.reset(seed=seed + tries)
        teacher, done, tries = Scripted(), False, tries + 1
        while not done:
            X.append(obs)
            Y.append(teacher(obs))
            obs, _, term, trunc, info = env.step(pol(obs) + noise * rng.normal(size=5))
            done = term or trunc
        wins += info["success"]
    return np.array(X), np.array(Y, np.float32), len(X), tries, wins


@app.command()
def dagger(
    demos: Path = typer.Option(..., help="starting demos (`sim-cube demos`)"),
    out: Path = typer.Option(...),
    steps: int = typer.Option(60_000, help="env steps in all rounds together"),
    rounds: int = 6,
    updates: int = 3000,
    final_updates: int = 12_000,
    init: Path = typer.Option(None, help="continue from this dagger run (its data and network)"),
    noise: float = 0.05,
    seed: int = 0,
    workers: int = 4,
):
    """Imitation with corrections: run the student, label its states with the teacher, retrain."""
    import torch

    torch.set_num_threads(workers)
    t, used = time.time(), 0
    d = np.load(init / "data.npz" if init else demos)
    X, Y = d["obs"], d["act"]
    net, norm, loss = fit(X, Y, out, updates, seed)
    base = 20_000_000 * (seed + 1) + (10_000_000 if init else 0)
    for r in range(rounds):
        n = steps // rounds // (2 * workers)
        jobs = [(out, base + 100_000 * r + 5000 * i, n, noise) for i in range(2 * workers)]
        with ProcessPoolExecutor(workers) as ex:
            got = list(ex.map(_dagger_job, jobs))
        X = np.vstack([X] + [g[0] for g in got])
        Y = np.vstack([Y] + [g[1] for g in got])
        k, tries, wins = (sum(g[i] for g in got) for i in (2, 3, 4))
        used += k
        net, norm, loss = fit(
            X, Y, out, updates if r < rounds - 1 else final_updates, seed + r + 1,
            net if r < rounds - 1 else None, norm if r < rounds - 1 else None,
        )  # fmt: skip
        typer.echo(
            f"round {r + 1}: student {wins}/{tries}, +{k} steps, {len(X)} samples, "
            f"loss {loss:.4f}, {time.time() - t:.0f} s"
        )
    np.savez_compressed(out / "data.npz", obs=X, act=Y)
    cfg = dict(
        kind="dagger", demos=str(demos), init=str(init), extra_steps=used, samples=len(X), seed=seed
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=1))


@app.command()
def ppo(
    out: Path = typer.Option(...),
    init: Path = typer.Option(None, help="imitation policy to start from; none = from scratch"),
    total_steps: int = 600_000,
    seed: int = 0,
    n_envs: int = 4,
    warmup: int = 5,
    lr: float = 1e-4,
    time_cost: float = 0.02,
):
    """PPO. From an imitation policy: small noise, and only the critic learns for ``warmup`` updates
    (an untrained critic would otherwise push the good actor in random directions)."""
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    class Norm(gym.Wrapper):
        def __init__(self, env, mean, std):
            super().__init__(env)
            self.m, self.s = mean, std

        def f(self, o):
            return np.clip((o - self.m) / self.s, -10, 10).astype(np.float32)

        def reset(self, **k):
            o, i = self.env.reset(**k)
            return self.f(o), i

        def step(self, a):
            o, r, t, u, i = self.env.step(a)
            return self.f(o), 0.2 * (r - time_cost), t, u, i

    if init is not None:
        p = Policy(init)
        mean, std = p.mean, p.std
    else:  # observation scale from random resets and actions
        e, r = make_env(seed=1), np.random.default_rng(0)
        X = []
        for s in range(20):
            X.append(e.reset(seed=s)[0])
            X += [e.step(r.uniform(-1, 1, 5))[0] for _ in range(20)]
        mean, std = np.mean(X, 0), np.std(X, 0) + 1e-2
    out.mkdir(parents=True, exist_ok=True)
    fns = [
        lambda i=i: Norm(make_env(seed=7_000_000 + 1000 * seed + i), mean, std)
        for i in range(n_envs)
    ]
    venv = VecMonitor(SubprocVecEnv(fns), str(out / "monitor"), info_keywords=("success",))
    torch.set_num_threads(2)
    model = PPO(
        "MlpPolicy", venv, n_steps=8192 // n_envs, batch_size=1024, n_epochs=8, gamma=0.99,
        gae_lambda=0.95, learning_rate=lr if init else 3e-4, target_kl=0.02 if init else None,
        clip_range=0.2, seed=seed, device="cpu",
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-1.6 if init else -0.5
        ),
    )  # fmt: skip
    pol = model.policy
    linears = [pol.mlp_extractor.policy_net[0], pol.mlp_extractor.policy_net[2], pol.action_net]
    actor = [q for m in linears for q in m.parameters()] + [pol.log_std]
    if init is not None:
        with torch.no_grad():
            for m, (w, b) in zip(linears, p.w, strict=True):
                m.weight.copy_(torch.as_tensor(w))
                m.bias.copy_(torch.as_tensor(b))

    class Save(BaseCallback):
        n = 0

        def _on_step(self):
            return True

        def _on_rollout_start(self):
            for q in actor:
                q.requires_grad_(init is None or self.n >= warmup)
            if self.n and self.n % 12 == 0:
                save_actor(out / "ckpt" / f"{self.num_timesteps:07d}", mean, std, linears)
            self.n += 1
            ep = list(self.model.ep_info_buffer)
            if ep:
                ok = np.mean([x["success"] for x in ep])
                typer.echo(
                    f"{self.num_timesteps} train success {ok:.2f} steps "
                    f"{np.mean([x['l'] for x in ep]):.0f} std {pol.log_std.exp().mean():.2f}"
                )

    t = time.time()
    model.learn(total_steps, callback=Save())
    save_actor(out, mean, std, linears)
    cfg = dict(
        kind="ppo", init=str(init) if init else None, total_steps=total_steps, seed=seed, lr=lr,
        warmup=warmup, time_cost=time_cost, minutes=round((time.time() - t) / 60, 1),
    )  # fmt: skip
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    venv.close()


def _eval_job(a):
    who, twin, seeds = a
    import torch

    from robot_manipulator.sim.envs.cube_place import Scripted

    torch.set_num_threads(1)
    env, rows = make_env(twin), []
    pol = None if who == "scripted" else Policy(who)
    for s in seeds:
        obs, _ = env.reset(seed=s)
        act, done = pol or Scripted(), False
        while not done:
            obs, _, term, trunc, info = env.step(act(obs))
            done = term or trunc
        rows.append({"seed": s, **info})
    return who, twin, rows


@app.command("eval")
def evaluate(
    policies: list[str],
    n: int = 200,
    twins: str = "train,shifted",
    out: Path = typer.Option(None),
    seed: int = EVAL_SEED,
    workers: int = 4,
):
    """Same seeds for every policy: success, seconds per success, placement error."""
    from robot_manipulator.eval.stats import fmt_rate, mcnemar_p

    jobs = [
        (p, tw, list(range(seed + i, seed + min(i + 25, n))))
        for tw in twins.split(",") for p in policies for i in range(0, n, 25)
    ]  # fmt: skip
    res: dict = {}
    with ProcessPoolExecutor(workers) as ex:
        for who, tw, rows in ex.map(_eval_job, jobs):
            res.setdefault(tw, {}).setdefault(who, []).extend(rows)
    for tw, r in res.items():
        ok = {p: np.array([x["success"] for x in v]) for p, v in r.items()}
        for p, v in r.items():
            w = [x for x in v if x["success"]]
            sec = np.median([x["steps"] for x in w]) / 10 if w else float("nan")
            err = 1000 * np.median([x["err"] for x in w]) if w else float("nan")
            lost = sum(x["lifted"] and not x["success"] for x in v)
            typer.echo(
                f"{tw:13s} {p:28s} {fmt_rate(int(ok[p].sum()), len(v))}  {sec:.1f} s  "
                f"{err:.1f} mm  never lifted {sum(not x['lifted'] for x in v)}, lost {lost}, "
                f"unstable {sum(x['unstable'] for x in v)}"
            )
        ps = list(r)
        for i, a in enumerate(ps):
            for b in ps[i + 1 :]:
                x, y = int((ok[a] & ~ok[b]).sum()), int((~ok[a] & ok[b]).sum())
                both = [
                    (p["steps"], q["steps"])
                    for p, q in zip(r[a], r[b], strict=True) if p["success"] and q["success"]
                ]  # fmt: skip
                ratio = np.median([q / p for p, q in both]) if both else float("nan")
                typer.echo(
                    f"   {b} vs {a}: only it {y}, only other {x}, p = {mcnemar_p(x, y):.2g}; "
                    f"time x{ratio:.2f}"
                )
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res))


@app.command()
def dr():
    """Print the randomisation ranges of the training and shifted twins."""
    from robot_manipulator.sim.envs.cube_place import SHIFTED, CubeDR

    typer.echo(json.dumps({"train": asdict(CubeDR()), "shifted": asdict(SHIFTED)}, indent=1))


if __name__ == "__main__":
    app()
