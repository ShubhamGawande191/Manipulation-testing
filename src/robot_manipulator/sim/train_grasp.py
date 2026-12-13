"""PPO for the rig grasp (`sim/envs/rig_grasp.py`) on CPU, with the scripted grasp as baseline.

    uv run sim-train-grasp --out runs/rig_grasp/<ts> --total-steps 1000000
    uv run sim-train-grasp eval --run runs/rig_grasp/<ts> --n 200     # paired vs scripted

Evaluation is paired: the learned and the scripted policy see the same seeds (same scatter, DR
draw and detection noise), so the comparison is an exact McNemar test on the discordant pairs.
"""

from __future__ import annotations

import dataclasses
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False, help=__doc__)
REPO = Path(__file__).resolve().parents[3]


def scripted_action(env) -> np.ndarray:
    """The scripted grasp in the env's action space: down to the grasp height, close, lift."""
    a = np.zeros(5)
    if env.grip_cmd > -0.3 and env.k > 5:  # closed: lift
        a[2], a[4] = 1.0, 1.0
    elif env.tip_cmd[2] > env.target[2] + 1e-4:
        a[2] = -1.0
    else:
        a[4] = 1.0
    return a


def _make(
    seed: int,
    dr: bool,
    train_starts: bool = False,
    actuator_fit: str | None = None,
    timestep: float | None = None,
    fake_real: bool = False,
    pitch_cap: tuple[float, float] | None = None,
):
    def f():
        from robot_manipulator.sim.envs.rig_grasp import GraspDR, RigGraspEnv

        g, fit = GraspDR(enabled=dr), actuator_fit
        if fake_real:  # the shifted twin of the post-training study (dense reward here)
            from robot_manipulator.sim.post_train import FAKE_REAL_FIT, fake_real_dr

            g, fit = fake_real_dr(), str(FAKE_REAL_FIT)
        if pitch_cap is not None:
            g = dataclasses.replace(g, pitch_cap_deg=pitch_cap)
        return RigGraspEnv(
            dr=g, seed=seed, train_starts=train_starts, actuator_fit=fit, timestep=timestep
        )

    return f


@app.callback(invoke_without_command=True)
def train(
    ctx: typer.Context,
    out: Path = typer.Option(None),
    total_steps: int = 1_000_000,
    n_envs: int = 14,
    seed: int = 0,
    dr: bool = typer.Option(True, "--dr/--no-dr"),
    actuator_fit: str = typer.Option(
        None, help="sim.gap.fit yaml, e.g. config/actuator_fit_a075.yaml"
    ),
    timestep: float = typer.Option(None, help="physics step (s); default the twin's 2 ms"),
    init: Path = typer.Option(None, help="continue from this run (model + obs normaliser)"),
    fake_real: bool = typer.Option(
        False, help="train on the fake-real twin (headroom oracle for sim/post_train.py)"
    ),
    pitch_cap: str = typer.Option(
        None, help="'lo,hi' deg: per-episode cap on the planned grasp pitch (tilted approaches)"
    ),
) -> None:
    if ctx.invoked_subcommand is not None:
        return
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

    cap = None if pitch_cap is None else tuple(float(v) for v in pitch_cap.split(","))
    out = out or REPO / "runs" / "rig_grasp" / f"{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    venv = VecMonitor(
        SubprocVecEnv(
            [
                _make(seed * 1000 + i, dr, True, actuator_fit, timestep, fake_real, cap)
                for i in range(n_envs)
            ]
        ),
        info_keywords=("success", "unstable"),
        filename=str(out / "monitor"),
    )
    if init is not None:
        venv = VecNormalize.load(str(init / "vecnormalize.pkl"), venv)
        model = PPO.load(init / "model", env=venv, device="cpu", seed=seed)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.98)
        model = None
    model = model or PPO(
        "MlpPolicy",
        venv,
        n_steps=256,
        batch_size=1792,
        n_epochs=10,
        gamma=0.98,
        gae_lambda=0.95,
        learning_rate=3e-4,
        ent_coef=0.0,
        clip_range=0.2,
        seed=seed,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        verbose=1,
    )
    (out / "config.json").write_text(
        json.dumps(
            {
                "total_steps": total_steps,
                "n_envs": n_envs,
                "seed": seed,
                "dr": dr,
                "actuator_fit": actuator_fit,
                "timestep": timestep,
                "init": None if init is None else str(init),
                "fake_real": fake_real,
                "pitch_cap": cap,
            },
            indent=1,
        )
    )
    t = time.time()
    model.learn(
        total_steps,
        # save_freq counts vec-env calls: every 200k env steps
        callback=CheckpointCallback(
            max(200_000 // n_envs, 1), str(out / "ckpt"), save_vecnormalize=True
        ),
    )
    model.save(out / "model")
    venv.save(str(out / "vecnormalize.pkl"))
    typer.echo(f"done in {time.time() - t:.0f} s -> {out}")


def load_policy(run: Path):
    """(SB3 PPO model, obs normaliser) of a training run."""
    import pickle

    from stable_baselines3 import PPO

    model = PPO.load(run / "model", device="cpu")
    vn = pickle.loads((run / "vecnormalize.pkl").read_bytes())

    def norm(o):
        z = (o - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon)
        return np.clip(z, -vn.clip_obs, vn.clip_obs)

    return model, norm


@app.command("eval")
def evaluate(
    run: Path,
    n: int = 200,
    seed: int = 10_000,
    dr: bool = True,
    fake_real: bool = typer.Option(False, help="evaluate on the shifted twin (sim/post_train.py)"),
) -> None:
    from robot_manipulator.eval.stats import fmt_rate, mcnemar_p

    model, norm = load_policy(run)
    if fake_real:
        from robot_manipulator.sim.post_train import make_fake_real

        env = make_fake_real(seed)
    else:
        cfg = json.loads((run / "config.json").read_text())
        env = _make(
            seed,
            dr,
            actuator_fit=cfg.get("actuator_fit"),
            timestep=cfg.get("timestep"),
            fake_real=cfg.get("fake_real", False),
        )()
    res = {"learned": [], "scripted": []}
    unstable = {"learned": 0, "scripted": 0}
    targets = []
    for i in range(n):
        for name in res:
            obs, info = env.reset(seed=seed + i)
            done = False
            while not done:
                if name == "learned":
                    a, _ = model.predict(norm(obs), deterministic=True)
                else:
                    a = scripted_action(env)
                obs, r, term, trunc, inf = env.step(a)
                done = term or trunc
            res[name].append(bool(inf["success"]))
            unstable[name] += bool(inf["unstable"])
        targets.append(info["target"])
    L, S = np.array(res["learned"]), np.array(res["scripted"])
    b, c = int(np.sum(L & ~S)), int(np.sum(~L & S))
    per = {
        t: f"{int(L[np.array(targets) == t].sum())}/{int(S[np.array(targets) == t].sum())}"
        f"/{int((np.array(targets) == t).sum())}"
        for t in sorted(set(targets))
    }
    rep = {
        "n": n,
        "learned": fmt_rate(int(L.sum()), n),
        "scripted": fmt_rate(int(S.sum()), n),
        "discordant_learned_only": b,
        "discordant_scripted_only": c,
        "mcnemar_p": mcnemar_p(b, c),
        "per_object_learned/scripted/n": per,
        "dr": dr,
        "fake_real": fake_real,
    }
    tag = "fake_real" if fake_real else f"dr{int(dr)}"
    (run / f"eval_n{n}_{tag}.json").write_text(json.dumps(rep, indent=1))
    typer.echo(json.dumps(rep, indent=1))


if __name__ == "__main__":
    app()
