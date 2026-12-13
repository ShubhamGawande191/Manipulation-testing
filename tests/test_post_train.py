"""Post-training on the fake-real twin: the residual wrapper starts as the base policy, the mixed
buffer samples half from the prior, and a tiny end-to-end run writes its report."""

import json

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("stable_baselines3")

from robot_manipulator.sim import post_train as pt  # noqa: E402


@pytest.fixture(scope="module")
def base_run(tmp_path_factory):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from robot_manipulator.sim.envs.rig_grasp import RigGraspEnv

    d = tmp_path_factory.mktemp("base")
    venv = VecNormalize(DummyVecEnv([lambda: RigGraspEnv(seed=0)]))
    PPO("MlpPolicy", venv, n_steps=64, seed=0, device="cpu").save(d / "model")
    venv.save(str(d / "vecnormalize.pkl"))
    (d / "config.json").write_text(json.dumps({"actuator_fit": None}))
    return d


def test_sparse_reward():
    assert pt.sparse_reward({"success": True, "tray_moved": 0.0}) == 10.0
    assert pt.sparse_reward({"success": False, "tray_moved": 0.02}) == -5.0


def test_zero_residual_is_the_base_policy(base_run):
    from robot_manipulator.sim.train_grasp import load_policy

    model, norm = load_policy(base_run)
    env = pt.ResidualEnv(pt.make_fake_real(1), model, norm)
    obs, _ = env.reset(seed=1)
    base_a = model.predict(norm(env.env._obs()), deterministic=True)[0]
    assert np.allclose(obs[-5:], base_a, atol=1e-4)  # _obs() re-reads the noisy sensors
    _, r, *_ = env.step(np.zeros(5))
    assert np.isfinite(r)


def test_mixed_buffer_half_prior():
    import gymnasium as gym
    from stable_baselines3.common.buffers import NStepReplayBuffer

    box = gym.spaces.Box(-1, 1, (3,), np.float32)
    prior = NStepReplayBuffer(10, box, box, device="cpu", n_steps=1, gamma=0.98)
    for _ in range(10):
        prior.add(np.ones((1, 3)), np.ones((1, 3)), np.ones((1, 3)), np.ones(1), np.zeros(1), [{}])
    online = pt.MixedReplayBuffer(10, box, box, device="cpu", prior=prior)
    for _ in range(10):
        online.add(
            -np.ones((1, 3)), -np.ones((1, 3)), np.zeros((1, 3)), np.zeros(1), np.zeros(1), [{}]
        )
    s = online.sample(8)
    assert s.observations.shape == (8, 3)
    assert int((s.observations[:, 0] > 0).sum()) == 4  # half from the prior


@pytest.mark.parametrize("algo", ["sac", "awr"])
def test_tiny_post_train_run(base_run, tmp_path, algo):
    pt.run(
        base=base_run,
        episodes=2,
        eval_every=2,
        eval_n=2,
        prior=algo == "sac",
        prior_episodes=2,
        utd=1,
        learning_starts=10,
        critic_warmup=1,
        target_entropy=None,
        n_step=3,
        algo=algo,
        awr_beta=1.0,
        awr_sigma=0.3,
        seed=0,
        out=tmp_path,
    )
    rep = json.loads((tmp_path / "report.json").read_text())
    assert [e["episodes"] for e in rep["evals"]] == [0, 2]


def test_real_runner_learns_between_attempts_on_the_twin(base_run, tmp_path):
    """The real-arm path (RigArm + grasp_drop + LearnedGrasp with --learn), on the twin backend."""
    from robot_manipulator.harness.backend import SimBackend
    from robot_manipulator.rig.arm import GRIP_CLOSED, RigArm
    from robot_manipulator.rig.grasp_policy import LearnedGrasp
    from robot_manipulator.rig.scripted import grasp_drop, plan
    from robot_manipulator.sim.rig import RigSim, detect

    sim = RigSim(seed=2)
    be = SimBackend(model=sim.model, seed=2)
    sim.data = be.data
    sim.scatter()
    arm = RigArm(live=False, backend=be)
    arm.home()
    q_empty = arm.grip(GRIP_CLOSED, wait_s=1.0)
    pl = next(p for p in (plan(arm, o, sim.rig) for o in detect(sim)) if not isinstance(p, str))
    grasp = LearnedGrasp(base_run, learn=True)
    row = grasp_drop(arm, pl, sim.rig, q_empty, grasp=grasp)
    T = len(grasp.trace["residual"])
    # the drag abort breaks before counting its step
    assert T == len(grasp.trace["res_obs"]) == row["policy_steps"] + (row["lift"] == "drag")
    g = grasp.finish(10.0, True, tmp_path / "residual_sac")
    assert g == 4 * T and grasp.learner.sac.replay_buffer.size() == T
    assert (tmp_path / "residual_sac.zip").exists()
    # resume: weights and the online buffer come back
    from robot_manipulator.sim.post_train import ResidualLearner

    lr = ResidualLearner.load(tmp_path / "residual_sac.zip", grasp.mean.shape[0] + 5)
    assert lr.sac.replay_buffer.size() == T


def test_critic_warmup_keeps_the_actor_fixed():
    import torch as th

    lr = pt.ResidualLearner(10, learning_starts=0, critic_warmup=1, utd=1, seed=0)
    rng = np.random.default_rng(0)
    obs = [rng.normal(size=10).astype(np.float32) for _ in range(30)]
    act = [rng.uniform(-1, 1, 5).astype(np.float32) for _ in range(30)]

    def params():
        return (
            [p.detach().clone() for p in lr.sac.actor.parameters()],
            [p.detach().clone() for p in lr.sac.critic.parameters()],
        )

    a0, c0 = params()
    lr.add_episode(obs, act, [0.0] * 29 + [10.0], obs[0], True)
    lr.update(30)  # episode 1: inside the warm-up
    a1, c1 = params()
    assert all(th.equal(x, y) for x, y in zip(a0, a1, strict=True))
    assert not all(th.equal(x, y) for x, y in zip(c0, c1, strict=True))
    lr.add_episode(obs, act, [0.0] * 29 + [10.0], obs[0], True)
    lr.update(30)  # episode 2: the actor learns
    a2, _ = params()
    assert not all(th.equal(x, y) for x, y in zip(a1, a2, strict=True))


def test_n_step_returns_stop_at_episode_ends():
    """Two 5-step episodes, reward 1 at each last step: a 3-step return from step 3 of the first
    (a time limit) must not reach into the second episode."""
    lr = pt.ResidualLearner(4, learning_starts=0, n_steps=3, seed=0)
    obs = [np.full(4, t, np.float32) for t in range(5)]
    act = [np.zeros(5, np.float32)] * 5
    lr.add_episode(obs, act, [0, 0, 0, 0, 1.0], obs[0], terminated=False)  # time limit
    lr.add_episode(obs, act, [0, 0, 0, 0, 1.0], obs[0], terminated=True)
    buf = lr.sac.replay_buffer
    s = buf._get_samples(np.array([3, 4, 8]))
    g = 0.98
    assert np.allclose(s.rewards.numpy().ravel(), [g * 1.0, 1.0, g * 1.0])
    # time limit: bootstraps (done 0); true end: no bootstrap (done 1)
    assert s.dones.numpy().ravel().tolist() == [0.0, 0.0, 1.0]
    assert np.allclose(s.discounts.numpy().ravel(), [g**2, g, g**2])


def test_awr_moves_toward_residuals_that_succeeded():
    """Successful episodes used residual +0.5 on action 0, failed ones -0.5: the mean moves up."""
    lr = pt.AWRResidualLearner(4, learning_starts=0, utd=20, seed=0)
    obs = [np.zeros(4, np.float32)] * 10
    assert np.allclose(lr.act(obs[0], deterministic=True), 0.0)  # starts as the base
    for k in range(20):
        good = k % 2 == 0
        a = [np.r_[0.5 if good else -0.5, 0, 0, 0, 0].astype(np.float32)] * 10
        lr.add_episode(obs, a, [0.0] * 9 + [10.0 if good else 0.0], obs[0], terminated=True)
        lr.update(10)
    assert lr.act(obs[0], deterministic=True)[0] > 0.2
