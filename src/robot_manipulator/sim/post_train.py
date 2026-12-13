"""Post-training a sim-trained grasp policy on a "fake real" twin, with a real-world-sized budget.

The fake real arm is the rig twin with the closed-loop-matching actuator model
(`config/actuator_fit_a075.yaml`, ~8x softer than nominal), encoder quantisation, twice the
measured play, slippery objects and a fixed 1 cm camera bias. The base policy never saw these
values. Only signals the real rig can measure are used for learning: the sparse reward is
+10 for a held lift (aperture + overhead camera) and -5 for a disturbed tray (`rig_changed`).

Method (residual RL, RLPD-style data mixing):
- the PPO policy is frozen; SAC learns a residual a = clip(a_base + RESIDUAL_SCALE * d, -1, 1)
  on [normalised obs, a_base], with the actor's mean initialised to zero (starts as the base);
- updates only between episodes (utd x T gradient steps after a T-step episode), as on the rig;
- ``--prior``: half of every batch comes from base-policy rollouts in the training twin
  (symmetric sampling, as RLPD does with demos), relabelled with the same sparse reward.

    uv run sim-post-train --base runs/rig_grasp/<run> --episodes 300 --prior --seed 0

Evaluation uses the same seeds as ``sim-train-grasp eval --fake-real``, so the zero-shot base
and every checkpoint are paired.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import typer
from stable_baselines3.common.buffers import NStepReplayBuffer

app = typer.Typer(add_completion=False, help=__doc__)
REPO = Path(__file__).resolve().parents[3]
FAKE_REAL_FIT = REPO / "config" / "actuator_fit_a075.yaml"
RESIDUAL_SCALE = 0.5
EVAL_SEED = 10_000


def fake_real_dr():
    from robot_manipulator.sim.envs.rig_grasp import GraspDR

    return GraspDR(
        friction=(0.4, 0.5),  # training range 0.6-1.4
        obj_mass=(1.0, 1.5),
        det_noise=0.006,
        bias_xy=(0.008, -0.006),  # 1 cm, fixed (training: 4 mm random per episode)
        play_scale=(1.8, 2.2),  # training 0.5-1.5
        quant_deg=0.088,
    )


def make_fake_real(seed: int):
    from robot_manipulator.sim.envs.rig_grasp import RigGraspEnv

    return RigGraspEnv(dr=fake_real_dr(), seed=seed, actuator_fit=str(FAKE_REAL_FIT))


def sparse_reward(info: dict) -> float:
    """What the real rig can score: held lift +10, disturbed tray -5."""
    return 10.0 * bool(info["success"]) - 5.0 * (info["tray_moved"] > 0.01)


class ResidualEnv(gym.Wrapper):
    """Frozen base policy + learned residual; observation = [normalised obs, base action]."""

    def __init__(self, env, model, norm, scale: float = RESIDUAL_SCALE) -> None:
        super().__init__(env)
        self.model, self.norm, self.scale = model, norm, scale
        n = env.observation_space.shape[0] + 5
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (5,), np.float32)

    def _wrap(self, obs):
        z = self.norm(obs)
        self._base, _ = self.model.predict(z, deterministic=True)
        return np.r_[z, self._base].astype(np.float32)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        return self._wrap(obs), info

    def step(self, d):
        a = np.clip(self._base + self.scale * np.asarray(d, float), -1, 1)
        obs, _, term, trunc, info = self.env.step(a)
        r = 0.0 if info["unstable"] else sparse_reward(info)
        return self._wrap(obs), r, term, trunc, info


class MixedReplayBuffer(NStepReplayBuffer):
    """Batches half online, half ``prior`` (RLPD symmetric sampling); plain when prior is None.
    n-step returns (``n_steps``, default 1 = ordinary TD) need every episode end in the buffer
    marked done, with ``TimeLimit.truncated`` for time limits (see ``add_episode``).
    Module level so SB3 can pickle it (``save_replay_buffer``) for resumable real-rig runs."""

    def __init__(self, *args, prior=None, n_steps: int = 1, gamma: float = 0.98, **kw) -> None:
        super().__init__(*args, n_steps=n_steps, gamma=gamma, **kw)
        self.prior = prior

    def sample(self, batch_size, env=None):
        import torch as th

        if self.prior is None or self.size() == 0:
            return super().sample(batch_size, env)
        on = super().sample(batch_size - batch_size // 2, env)
        off = self.prior.sample(batch_size // 2, env)
        return type(on)(
            *[None if a is None else th.cat([a, b]) for a, b in zip(on, off, strict=True)]
        )


def collect_prior(
    base: Path, episodes: int, seed: int, noise: float = 0.3, n_steps: int = 1, gamma: float = 0.98
):
    """Base-policy rollouts in the training twin (residual ~ N(0, noise)), sparse reward."""
    from robot_manipulator.sim.train_grasp import _make, load_policy

    model, norm = load_policy(base)
    cfg = json.loads((base / "config.json").read_text())
    env = ResidualEnv(_make(seed, True, actuator_fit=cfg.get("actuator_fit"))(), model, norm)
    buf = NStepReplayBuffer(
        episodes * 60,
        env.observation_space,
        env.action_space,
        device="cpu",
        n_steps=n_steps,
        gamma=gamma,
    )
    rng = np.random.default_rng(seed)
    succ = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            d = np.clip(rng.normal(0, noise, 5), -1, 1).astype(np.float32)
            nxt, r, term, trunc, info = env.step(d)
            end = term or trunc  # every episode end marked, time limits as truncations
            tl = {"TimeLimit.truncated": bool(trunc and not term)}
            buf.add(obs[None], nxt[None], d[None], np.array([r]), np.array([end]), [tl])
            obs, done = nxt, term or trunc
        succ += bool(info["success"])
    return buf, succ / episodes


def evaluate(policy, base_model, norm, n: int, correction=None) -> dict:
    """Success of base + residual on the paired fake-real seeds (``policy=None``: base only);
    ``correction``: camera-bias estimate subtracted from the detections."""
    from robot_manipulator.eval.stats import fmt_rate

    env = ResidualEnv(make_fake_real(EVAL_SEED), base_model, norm)
    if correction is not None:
        env.env.det_correction = np.asarray(correction, float)
    ok, unstable = [], 0
    for i in range(n):
        obs, _ = env.reset(seed=EVAL_SEED + i)
        done = False
        while not done:
            d = np.zeros(5) if policy is None else policy.predict(obs, deterministic=True)[0]
            obs, r, term, trunc, info = env.step(d)
            done = term or trunc
        ok.append(bool(info["success"]))
        unstable += bool(info["unstable"])
    return {"rate": fmt_rate(sum(ok), n), "k": sum(ok), "n": n, "unstable": unstable, "ok": ok}


class _Spaces(gym.Env):
    """Spaces only: SB3 needs an env to build SAC; transitions are added by hand."""

    def __init__(self, obs_dim: int) -> None:
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (5,), np.float32)

    def reset(self, *, seed=None, options=None):
        raise RuntimeError("_Spaces is not steppable")

    def step(self, action):
        raise RuntimeError("_Spaces is not steppable")


class ResidualLearner:
    """Residual SAC updated between episodes, never during one: the real arm cannot pause for
    gradient steps mid-grasp, so the sim study follows the same protocol. After an episode of T
    steps it does ``utd * T`` gradient steps (on the rig: while the object rolls back)."""

    def __init__(
        self,
        obs_dim: int,
        prior=None,
        utd: int = 4,
        seed: int = 0,
        buffer_size: int = 100_000,
        learning_starts: int = 300,
        critic_warmup: int = 0,
        target_entropy: float | str = "auto",
        n_steps: int = 1,
    ) -> None:
        """``critic_warmup``: for the first N episodes only the critic learns (the actor and the
        entropy coefficient are restored after every update), so the policy stays the base while
        Q is still noise. Without it, residual SAC first made the base worse (study1)."""
        import torch as th
        from stable_baselines3 import SAC
        from stable_baselines3.common.logger import configure

        self.utd, self.learning_starts = utd, learning_starts
        self.critic_warmup, self.n_episodes = critic_warmup, 0
        self.sac = SAC(
            "MlpPolicy",
            _Spaces(obs_dim),
            learning_rate=3e-4,
            buffer_size=buffer_size,
            batch_size=256,
            gamma=0.98,
            replay_buffer_class=MixedReplayBuffer,
            replay_buffer_kwargs=dict(prior=prior, n_steps=n_steps, gamma=0.98),
            policy_kwargs=dict(net_arch=[256, 256]),
            target_entropy=target_entropy,
            seed=seed,
            device="cpu",
        )
        self.sac.set_logger(configure(None, []))
        with th.no_grad():  # start as the base policy: zero residual mean, small noise
            self.sac.actor.mu.weight.zero_()
            self.sac.actor.mu.bias.zero_()
            self.sac.actor.log_std.weight.zero_()
            self.sac.actor.log_std.bias.fill_(-2.0)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        return self.sac.predict(np.asarray(obs, np.float32), deterministic=deterministic)[0]

    def predict(self, obs, deterministic: bool = True):  # SB3-style, for evaluate()
        return self.act(obs, deterministic), None

    def add_episode(self, obs, actions, rewards, final_obs, terminated: bool) -> None:
        """One episode: obs[t], actions[t], rewards[t] for t < T and the observation after the
        last action. ``terminated``: a true end (success, failure event), else a time limit."""
        buf = self.sac.replay_buffer
        self.n_episodes += 1
        T = len(actions)
        nxt = list(obs[1:]) + [final_obs]
        for t in range(T):
            last = t == T - 1  # every episode end is marked done (n-step must not cross it);
            tl = {"TimeLimit.truncated": last and not terminated}  # a time limit still bootstraps
            buf.add(
                np.asarray(obs[t], np.float32)[None],
                np.asarray(nxt[t], np.float32)[None],
                np.asarray(actions[t], np.float32)[None],
                np.array([rewards[t]], np.float32),
                np.array([last]),
                [tl],
            )

    def update(self, n_steps: int) -> int:
        """utd x n_steps gradient steps once the online buffer has learning_starts transitions."""
        if self.sac.replay_buffer.size() < self.learning_starts:
            return 0
        import copy

        import torch as th

        g = self.utd * n_steps
        frozen = self.n_episodes <= self.critic_warmup
        if frozen:
            keep = copy.deepcopy(
                (self.sac.actor.state_dict(), self.sac.actor.optimizer.state_dict())
            )
            ent = None if self.sac.log_ent_coef is None else self.sac.log_ent_coef.detach().clone()
        self.sac.train(gradient_steps=g, batch_size=self.sac.batch_size)
        if frozen:
            self.sac.actor.load_state_dict(keep[0])
            self.sac.actor.optimizer.load_state_dict(keep[1])
            if ent is not None:
                with th.no_grad():
                    self.sac.log_ent_coef.copy_(ent)
        return g

    def save(self, path) -> None:
        """Weights to ``path`` (.zip) and the online buffer next to it (``*_buffer.pkl``)."""
        path = Path(path)
        self.sac.save(path)
        self.sac.save_replay_buffer(path.with_name(path.stem.removesuffix(".zip") + "_buffer.pkl"))

    @classmethod
    def load(cls, path, obs_dim: int, **kw) -> ResidualLearner:
        """Weights (+ optimiser state) from ``path``, and its online buffer when saved."""
        from stable_baselines3 import SAC

        path = Path(path)
        lr = cls(obs_dim, **kw)
        lr.sac.set_parameters(SAC.load(path, device="cpu").get_parameters())
        buf = path.with_name(path.name.removesuffix(".zip") + "_buffer.pkl")
        if buf.exists():
            prior = lr.sac.replay_buffer.prior
            lr.sac.load_replay_buffer(buf)
            lr.sac.replay_buffer.prior = prior
        return lr


class AWRResidualLearner:
    """Residual by advantage-weighted regression (AWR, Peng et al. 2019) on Monte-Carlo returns.

    Conservative by construction: the residual mean only moves toward residuals that were
    executed and did better than V(s) expected; there is no Q-function to extrapolate. Returns
    come from the sparse outcome alone: G_t = gamma^(T-1-t) * R_T (a time limit counts as 0).
    Same interface as `ResidualLearner` (updates between episodes)."""

    def __init__(
        self,
        obs_dim: int,
        sigma: float = 0.3,
        beta: float = 1.0,
        max_weight: float = 20.0,
        utd: int = 4,
        batch_size: int = 256,
        gamma: float = 0.98,
        learning_starts: int = 300,
        lr: float = 3e-4,
        seed: int = 0,
    ) -> None:
        import torch as th
        from torch import nn

        th.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.sigma, self.beta, self.max_weight = sigma, beta, max_weight
        self.utd, self.batch_size, self.gamma = utd, batch_size, gamma
        self.learning_starts = learning_starts

        def mlp(out):
            return nn.Sequential(
                nn.Linear(obs_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Linear(256, out),
            )

        self.pi, self.v = mlp(5), mlp(1)
        with th.no_grad():  # start as the base policy
            self.pi[-1].weight.zero_()
            self.pi[-1].bias.zero_()
        self.opt_pi = th.optim.Adam(self.pi.parameters(), lr=lr)
        self.opt_v = th.optim.Adam(self.v.parameters(), lr=lr)
        self.obs, self.act_, self.ret = [], [], []
        self.n_episodes = 0

    def _mean(self, obs):
        import torch as th

        with th.no_grad():
            return th.tanh(self.pi(th.as_tensor(np.asarray(obs, np.float32)))).numpy()

    def act(self, obs, deterministic: bool = False) -> np.ndarray:
        mu = self._mean(obs)
        if deterministic:
            return mu
        return np.clip(mu + self.rng.normal(0, self.sigma, mu.shape), -1, 1).astype(np.float32)

    def predict(self, obs, deterministic: bool = True):
        return self.act(obs, deterministic), None

    def add_episode(self, obs, actions, rewards, final_obs, terminated: bool) -> None:
        T = len(actions)
        R = float(rewards[-1]) if terminated else 0.0  # sparse: only the outcome counts
        self.n_episodes += 1
        for t in range(T):
            self.obs.append(np.asarray(obs[t], np.float32))
            self.act_.append(np.asarray(actions[t], np.float32))
            self.ret.append(self.gamma ** (T - 1 - t) * R)

    def update(self, n_steps: int) -> int:
        import torch as th

        if len(self.ret) < self.learning_starts:
            return 0
        obs_t, act_t, ret_t = (
            th.as_tensor(np.asarray(x, np.float32)) for x in (self.obs, self.act_, self.ret)
        )
        g = self.utd * n_steps
        for _ in range(g):
            idx = th.as_tensor(self.rng.integers(len(ret_t), size=self.batch_size))
            o, a, ret = obs_t[idx], act_t[idx], ret_t[idx]
            v = self.v(o).squeeze(-1)
            loss_v = ((v - ret) ** 2).mean()
            self.opt_v.zero_grad()
            loss_v.backward()
            self.opt_v.step()
            adv = ret - v.detach()
            w = th.clamp(th.exp(adv / self.beta), max=self.max_weight)
            mu = th.tanh(self.pi(o))
            # Gaussian log-likelihood with fixed sigma, up to constants
            logp = -(((a - mu) / self.sigma) ** 2).sum(-1) / 2
            loss_pi = -(w * logp).mean()
            self.opt_pi.zero_grad()
            loss_pi.backward()
            self.opt_pi.step()
        return g

    def save(self, path) -> None:
        import pickle

        import torch as th

        path = Path(path).with_suffix(".pt")
        th.save({"pi": self.pi.state_dict(), "v": self.v.state_dict()}, path)
        path.with_name(path.stem + "_buffer.pkl").write_bytes(
            pickle.dumps((self.obs, self.act_, self.ret))
        )


def rollout(env, policy, seed: int | None = None, deterministic: bool = False):
    """One ResidualEnv episode with ``policy.act``: (obs, actions, rewards, final_obs, info)."""
    obs, _ = env.reset(seed=seed)
    obs_l, act_l, rew_l = [], [], []
    done = False
    while not done:
        d = np.asarray(policy.act(obs, deterministic), np.float32)
        nxt, r, term, trunc, info = env.step(d)
        obs_l.append(obs)
        act_l.append(d)
        rew_l.append(r)
        obs, done = nxt, term or trunc
    return obs_l, act_l, rew_l, obs, term, info


@app.callback(invoke_without_command=True)
def run(
    ctx: typer.Context = None,
    base: Path = typer.Option(None, help="sim-train-grasp run directory"),
    episodes: int = 300,
    eval_every: int = 100,
    eval_n: int = 200,
    prior: bool = typer.Option(False, "--prior/--no-prior"),
    prior_episodes: int = 500,
    utd: int = 4,
    learning_starts: int = 300,
    critic_warmup: int = typer.Option(0, help="episodes of critic-only updates"),
    target_entropy: float = typer.Option(None, help="SAC target entropy (default -5)"),
    n_step: int = typer.Option(1, help="n-step TD returns"),
    algo: str = typer.Option("sac", help="sac | awr"),
    awr_beta: float = 1.0,
    awr_sigma: float = 0.3,
    seed: int = 0,
    out: Path = typer.Option(None),
) -> None:
    if ctx is not None and ctx.invoked_subcommand is not None:
        return
    if base is None:
        raise typer.BadParameter("--base is required")
    import torch as th

    from robot_manipulator.sim.train_grasp import load_policy

    out = out or REPO / "runs" / "post_train" / f"{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    th.set_num_threads(1)
    base_model, norm = load_policy(base)
    rep: dict = {
        "base": str(base),
        "episodes": episodes,
        "prior": prior,
        "utd": utd,
        "seed": seed,
        "residual_scale": RESIDUAL_SCALE,
        "critic_warmup": critic_warmup,
        "target_entropy": target_entropy,
        "n_step": n_step,
        "algo": algo,
        "awr_beta": awr_beta,
        "awr_sigma": awr_sigma,
        "evals": [],
        "train": [],
    }
    t0 = time.time()
    pbuf = None
    if prior:
        pbuf, ps = collect_prior(base, prior_episodes, 70_000 + seed * 1000, n_steps=n_step)
        rep["prior_success"] = ps
        typer.echo(f"prior: {prior_episodes} episodes, base success {ps:.2f} in the training twin")
    env = ResidualEnv(make_fake_real(50_000 + seed * 1000), base_model, norm)
    if algo == "awr":
        learner = AWRResidualLearner(
            env.observation_space.shape[0],
            sigma=awr_sigma,
            beta=awr_beta,
            utd=utd,
            learning_starts=learning_starts,
            seed=seed,
        )
    else:
        learner = ResidualLearner(
            env.observation_space.shape[0],
            prior=pbuf,
            utd=utd,
            seed=seed,
            buffer_size=episodes * 60 + 1,
            learning_starts=learning_starts,
            critic_warmup=critic_warmup,
            target_entropy="auto" if target_entropy is None else target_entropy,
            n_steps=n_step,
        )

    def log_eval(done_eps, policy):
        ev = evaluate(policy, base_model, norm, eval_n)
        rep["evals"].append({"episodes": done_eps, **ev, "wall_s": round(time.time() - t0)})
        typer.echo(f"{done_eps:4d} episodes: {ev['rate']}  unstable {ev['unstable']}")
        (out / "report.json").write_text(json.dumps(rep, indent=1))

    log_eval(0, None)
    for ep in range(1, episodes + 1):
        obs_l, act_l, rew_l, final, term, info = rollout(env, learner)
        rep["train"].append(int(bool(info["success"])) if not info["unstable"] else -1)
        if not info["unstable"]:  # a sim artefact, not data the real arm would produce
            learner.add_episode(obs_l, act_l, rew_l, final, term)
            learner.update(len(act_l))
        if ep % eval_every == 0 or ep == episodes:
            log_eval(ep, learner)
    learner.save(out / "residual_sac")
    typer.echo(f"done in {time.time() - t0:.0f} s -> {out}")


def bias_measurement(det_xy, tip_xy) -> np.ndarray:
    """One camera-bias sample from a successful grasp: the object sat between the closed
    fingers, so the encoder fingertip is where it really was; detection - tip = bias + noise.
    Works the same on the real rig (`rig pick` logs the plan target and ``grasp_tip``)."""
    return np.asarray(det_xy, float)[:2] - np.asarray(tip_xy, float)[:2]


def reference_offsets(base: Path, n: int = 150, seed: int = 40_000) -> dict[str, list[float]]:
    """Median (detection - fingertip) per object over successful grasps in the *training* twin,
    no camera bias: the offset the policy already lives with. It is not zero: the detector is
    exact at reset (0.0 mm), but the closing/lifting fingers drag the object ~12 mm toward the
    robot (median over 51 successes), 4 mm (ball) to 16 mm (T). Cached in the base run dir."""
    import dataclasses

    from robot_manipulator.sim.envs.rig_grasp import GraspDR, RigGraspEnv
    from robot_manipulator.sim.train_grasp import load_policy

    cache = base / f"ref_offsets_n{n}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    cfg = json.loads((base / "config.json").read_text())
    env = RigGraspEnv(
        dr=dataclasses.replace(GraspDR(), det_bias=0.0),
        seed=seed,
        actuator_fit=cfg.get("actuator_fit"),
    )
    model, norm = load_policy(base)
    per: dict[str, list] = {}
    for i in range(n):
        obs, _ = env.reset(seed=seed + i)
        done = False
        while not done:
            a, _ = model.predict(norm(obs), deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        if info["success"]:
            per.setdefault(env.target_name, []).append(bias_measurement(env.target, info["tip"]))
    ref = {k: np.median(v, axis=0).tolist() for k, v in per.items()}
    allv = np.concatenate([np.asarray(v) for v in per.values()])
    ref["_all"] = np.median(allv, axis=0).tolist()
    cache.write_text(json.dumps(ref, indent=1))
    return ref


@app.command("calibrate")
def calibrate(
    base: Path = typer.Option(..., help="sim-train-grasp run directory"),
    episodes: int = 300,
    eval_every: int = 100,
    eval_n: int = 200,
    min_samples: int = 5,
    seed: int = 0,
    out: Path = typer.Option(None),
) -> None:
    """Online camera-bias calibration on the fake-real twin: the frozen base policy acts
    (deterministic, no exploration); every successful grasp adds a sample (detection - fingertip
    - the training twin's reference offset for that object); the running median is subtracted
    from later detections."""
    from robot_manipulator.sim.train_grasp import load_policy

    out = out or REPO / "runs" / "post_train" / f"calib_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    model, norm = load_policy(base)
    ref = reference_offsets(base)
    env = make_fake_real(50_000 + seed * 1000)
    true_bias = np.asarray(fake_real_dr().bias_xy)  # diagnostics only, never used
    rep: dict = {
        "base": str(base),
        "seed": seed,
        "true_bias": true_bias.tolist(),
        "reference_offsets": ref,
        "evals": [],
    }
    samples: list[np.ndarray] = []
    t0 = time.time()

    def log_eval(k):
        c = env.det_correction.copy()
        ev = evaluate(None, model, norm, eval_n, correction=c)
        err = float(np.linalg.norm(c - true_bias))
        rep["evals"].append(
            {
                "episodes": k,
                **ev,
                "correction": c.tolist(),
                "bias_err_m": err,
                "samples": len(samples),
            }
        )
        typer.echo(
            f"{k:4d} episodes: {ev['rate']}  correction {np.round(c * 1000, 1)} mm  "
            f"error {err * 1000:.1f} mm  ({len(samples)} samples)"
        )
        (out / "report.json").write_text(json.dumps(rep, indent=1))

    log_eval(0)
    train = []
    for k in range(1, episodes + 1):
        obs, _ = env.reset()
        done = False
        while not done:
            a, _ = model.predict(norm(obs), deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        train.append(int(bool(info["success"])))
        if info["success"]:
            raw = env.target[:2] + env.det_correction  # the detection before the correction
            r0 = np.asarray(ref.get(env.target_name, ref["_all"]))
            samples.append(bias_measurement(raw, info["tip"]) - r0)
            if len(samples) >= min_samples:
                env.det_correction = np.median(samples, axis=0)
        if k % eval_every == 0 or k == episodes:
            rep["train"] = train
            log_eval(k)
    typer.echo(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    app()
