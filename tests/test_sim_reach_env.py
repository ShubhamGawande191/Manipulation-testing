"""Unit tests: SO101Reach-v0 env, the shared obs/command helpers, and domain randomization."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
gym = pytest.importorskip("gymnasium")

from gymnasium.utils.env_checker import check_env  # noqa: E402

from robot_manipulator.sim.envs.reach import (  # noqa: E402
    ACTION_SCALE,
    ENV_ID,
    EP_STEPS,
    GRIPPER_HOLD,
    OBS_DIM,
    DRConfig,
    ReachEnv,
    build_obs,
    command_box,
    integrate_command,
)
from robot_manipulator.sim.kinematics import FK  # noqa: E402
from robot_manipulator.sim.model import joint_ranges, load_model  # noqa: E402


def ik_action(obs, fk, k=0.5):
    """Jacobian pseudo-inverse toward the target. Reads only the observation, like a policy."""
    q = obs[:5].astype(np.float64)
    ee = obs[15:18].astype(np.float64)
    target = obs[18:21].astype(np.float64)
    jac = fk.jacobian(np.r_[q, GRIPPER_HOLD])[:, :5]
    dq = np.linalg.pinv(jac, rcond=1e-3) @ (target - ee)
    return np.clip(k * dq / ACTION_SCALE, -1.0, 1.0)


def test_build_obs_layout_and_dtype():
    obs = build_obs(
        q=[1, 2, 3, 4, 5],
        dq=[6, 7, 8, 9, 10],
        last_action=[11, 12, 13, 14, 15],
        ee=[16, 17, 18],
        target=[19, 20, 21],
    )
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    np.testing.assert_array_equal(obs[:5], [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(obs[5:10], [6, 7, 8, 9, 10])
    np.testing.assert_array_equal(obs[10:15], [11, 12, 13, 14, 15])
    np.testing.assert_array_equal(obs[15:18], [16, 17, 18])
    np.testing.assert_array_equal(obs[18:21], [19, 20, 21])
    np.testing.assert_array_equal(obs[21:24], [3, 3, 3])  # target - ee


def test_build_obs_rejects_wrong_shape():
    with pytest.raises(ValueError, match="q"):
        build_obs(np.zeros(6), np.zeros(5), np.zeros(5), np.zeros(3), np.zeros(3))


def test_integrate_command_steps_and_clips():
    lo, hi = command_box(*joint_ranges(load_model()))
    q = np.zeros(5)
    np.testing.assert_allclose(
        integrate_command(q, np.full(5, 0.5), (lo, hi)), np.full(5, 0.5 * ACTION_SCALE)
    )
    # actions outside [-1, 1] are clipped before integrating
    np.testing.assert_allclose(
        integrate_command(q, np.full(5, 7.0), (lo, hi)), np.full(5, ACTION_SCALE)
    )
    # the command never leaves the margin-shrunk joint limits
    near_top = hi - 0.001
    assert np.all(integrate_command(near_top, np.ones(5), (lo, hi)) <= hi)


def test_check_env_passes():
    env = ReachEnv(dr=DRConfig(enabled=False))
    check_env(env, skip_render_check=True)


def test_registered_id_makes_env_with_options():
    env = gym.make(ENV_ID, dr=DRConfig(enabled=False))
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    assert info["action_delay"] == 0
    env.close()


def test_zero_action_holds_pose_without_dr():
    env = ReachEnv(dr=DRConfig(enabled=False))
    obs, _ = env.reset(seed=0)
    q0 = obs[:5].copy()
    for _ in range(50):
        obs, *_ = env.step(np.zeros(5, dtype=np.float32))
    assert np.max(np.abs(obs[:5] - q0)) < 0.01


def test_dr_off_is_deterministic_for_a_seed():
    rollouts = []
    for _ in range(2):
        env = ReachEnv(dr=DRConfig(enabled=False))
        obs, _ = env.reset(seed=3)
        acts = np.random.default_rng(7).uniform(-1, 1, size=(30, 5))
        trace = [np.r_[obs, 0.0]]
        for a in acts:
            obs, r, *_ = env.step(a)
            trace.append(np.r_[obs, r])
        rollouts.append(np.array(trace))
    np.testing.assert_array_equal(rollouts[0], rollouts[1])


def test_dr_changes_parameters_and_disabling_restores_nominal():
    env = ReachEnv(dr=DRConfig(enabled=True))
    nominal_gain = env.model.actuator_gainprm[:, 0].copy()
    nominal_mass = env.model.body_mass.copy()
    env.reset(seed=1)
    assert not np.allclose(env.model.actuator_gainprm[:, 0], nominal_gain)
    assert not np.allclose(env.model.body_mass, nominal_mass)

    env.dr = DRConfig(enabled=False)
    env.reset(seed=2)
    np.testing.assert_array_equal(env.model.actuator_gainprm[:, 0], nominal_gain)
    np.testing.assert_array_equal(env.model.body_mass, nominal_mass)


def test_dr_adds_gripper_payload_on_gripper_body():
    env = ReachEnv(dr=DRConfig(enabled=True, link_mass=(1.0, 1.0), gripper_payload_kg=(0.2, 0.2)))
    nominal = env.model.body_mass[env._gripper_body]
    env.reset(seed=0)
    assert env.model.body_mass[env._gripper_body] == pytest.approx(nominal + 0.2)


def test_dr_reset_does_not_drift_over_many_resets():
    env = ReachEnv(dr=DRConfig(enabled=True))
    nominal_damp = env._nominal.damping.copy()
    for seed in range(20):
        env.reset(seed=seed)
    env.dr = DRConfig(enabled=False)
    env.reset(seed=99)
    np.testing.assert_array_equal(env.model.dof_damping, nominal_damp)


def test_truncates_exactly_at_episode_length():
    env = ReachEnv(dr=DRConfig(enabled=False))
    env.reset(seed=0)
    flags = []
    for _ in range(EP_STEPS):
        _, _, term, trunc, _ = env.step(np.zeros(5))
        flags.append(trunc)
        assert term is False
    assert flags[-1] is True and not any(flags[:-1])


def test_ik_policy_reaches_most_targets_without_dr():
    """Acceptance: the targets are reachable and the action pathway works (≥ 80 % of 20)."""
    fk = FK()
    successes = 0
    for seed in range(20):
        env = ReachEnv(dr=DRConfig(enabled=False))
        obs, _ = env.reset(seed=seed)
        info = {}
        for _ in range(EP_STEPS):
            obs, _, _, truncated, info = env.step(ik_action(obs, fk))
            if truncated:
                break
        successes += bool(info["success"])
    assert successes >= 16, f"only {successes}/20 targets reached"


def test_targets_stay_in_table_workspace():
    from robot_manipulator.sim.envs.reach import TARGET_BOX

    env = ReachEnv(dr=DRConfig(enabled=False))
    targets = np.array([env.reset(seed=i)[1]["target"] for i in range(50)])
    assert (targets >= TARGET_BOX[0]).all() and (targets <= TARGET_BOX[1]).all()


def test_integrate_command_respects_velocity_cap():
    from robot_manipulator.sim.envs.reach import integrate_command

    box = (np.full(5, -3.0), np.full(5, 3.0))
    q = np.zeros(5)
    full = integrate_command(q, np.ones(5), box)
    capped = integrate_command(q, np.ones(5), box, max_step=0.01)
    assert np.allclose(full, ACTION_SCALE) and np.allclose(capped, 0.01)
    assert np.allclose(integrate_command(q, -np.ones(5), box, max_step=0.01), -0.01)


def test_dr_samples_a_speed_cap_and_no_dr_is_uncapped():
    from robot_manipulator.sim.envs.reach import HZ

    env = ReachEnv(dr=DRConfig(enabled=True))
    caps = []
    for i in range(20):
        env.reset(seed=i)
        caps.append(env._max_step * HZ)
    lo, hi = DRConfig().vel_cap_rad_s
    assert min(caps) >= lo - 1e-9 and max(caps) <= hi + 1e-9 and max(caps) - min(caps) > 0.1
    env2 = ReachEnv(dr=DRConfig(enabled=False))
    env2.reset(seed=0)
    assert env2._max_step is None


def test_actuator_fit_becomes_nominal_and_sets_delay(tmp_path):
    import yaml

    from robot_manipulator.sim.model import JOINTS, actuator_ids

    fit = {
        "hz": 50.0,
        "joints": {
            j: {
                "kp_scale": 0.5,
                "damping_scale": 2.0,
                "frictionloss_scale": 1.0,
                "armature_scale": 1.0,
                "delay_steps": 3,
                "rmse_rad": 0.01,
            }
            for j in JOINTS[:5]
        },
    }
    path = tmp_path / "fit.yaml"
    path.write_text(yaml.safe_dump(fit))
    base = ReachEnv(dr=DRConfig(enabled=False))
    fitted = ReachEnv(dr=DRConfig(enabled=False), actuator_fit=path)
    a = actuator_ids(base.model, JOINTS)[0]
    assert fitted.model.actuator_gainprm[a][0] == pytest.approx(
        0.5 * base.model.actuator_gainprm[a][0]
    )
    fitted.reset(seed=0)
    assert fitted._delay == 3
    fitted_dr = ReachEnv(dr=DRConfig(enabled=True), actuator_fit=path)
    delays = set()
    for i in range(30):
        fitted_dr.reset(seed=i)
        delays.add(fitted_dr._delay)
    assert delays <= {2, 3, 4} and len(delays) >= 2


def test_play_holds_the_actuator_until_the_command_passes_the_slack():
    """2 deg play: small command steps leave the actuator where it was; once the command has
    moved past the slack, the actuator trails it by exactly the play."""
    env = ReachEnv(dr=DRConfig(enabled=False, play_deg=(2.0,) * 5))
    env.reset(seed=0)
    ctrl0 = env.data.ctrl[env._act[:5]].copy()
    a = np.zeros(5, dtype=np.float32)
    a[1] = 1.0  # +ACTION_SCALE rad per tick on the lift
    env.step(a)  # 0.02 rad < 2 deg (0.035 rad): inside the slack
    assert env.data.ctrl[env._act[1]] == pytest.approx(ctrl0[1])
    for _ in range(4):
        env.step(a)
    lag = env._q_cmd[1] - env.data.ctrl[env._act[1]]
    assert lag == pytest.approx(np.radians(2.0))


def test_quantized_measurement_is_a_multiple_of_the_encoder_step():
    env = ReachEnv(dr=DRConfig(enabled=False, quant_deg=0.088))
    obs, _ = env.reset(seed=1)
    steps = obs[:5].astype(np.float64) / np.radians(0.088)
    assert np.allclose(steps, np.round(steps), atol=1e-3)


def test_dr_scales_play_per_episode():
    env = ReachEnv(dr=DRConfig(enabled=True, play_deg=(1.0,) * 5, play_scale=(0.5, 1.5)))
    plays = []
    for s in range(3):
        env.reset(seed=s)
        plays.append(np.degrees(env._play))
    plays = np.array(plays)
    assert np.all((plays >= 0.5) & (plays <= 1.5))
    assert np.ptp(plays) > 0.05
