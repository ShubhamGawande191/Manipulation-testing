"""Rig twin + learned-grasp env: API, the shared command update, and train/deploy parity of the
observation code path."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

from robot_manipulator.sim.envs import rig_grasp as rg  # noqa: E402


def test_integrate_clips_to_the_grasp_box():
    target = np.array([0.25, 0.0, -0.013])
    floor = -0.025
    p, roll, g = target.copy(), 0.0, -1.0
    for _ in range(100):
        p, roll, g = rg.integrate(p, roll, g, np.ones(5) * 5, target, floor)  # out-of-range a
    assert np.allclose(p[:2], target[:2] + rg.BOX_XY)
    assert p[2] == pytest.approx(floor + rg.Z_RANGE[1])
    assert roll == pytest.approx(rg.ROLL_RANGE)
    assert g == pytest.approx(0.0)  # GRIP_CLOSED


def test_runner_uses_the_env_definitions():
    from robot_manipulator.rig import grasp_policy

    assert grasp_policy.build_obs is rg.build_obs
    assert grasp_policy.integrate is rg.integrate
    assert grasp_policy.TICKS == rg.TICKS


def test_env_api_and_finite_rollout():
    from gymnasium.utils.env_checker import check_env

    env = rg.RigGraspEnv(seed=0)
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=3)
    assert obs.shape == (rg.OBS_DIM,) and info["target"]
    for _ in range(10):
        obs, r, term, trunc, inf = env.step(np.zeros(5))
        assert np.all(np.isfinite(obs)) and np.isfinite(r)
        if term or trunc:
            break
    # holding still at the hover moves nothing: the tray and the other objects stay put
    assert inf["tray_moved"] < 0.002


def test_twin_detector_matches_true_pose():
    from robot_manipulator.sim.rig import RigSim, detect

    sim = RigSim(seed=1, cylinder=False)
    sim.scatter()
    sim.settle(0.3)
    for d in detect(sim, noise_xy=0.0, noise_yaw_deg=0.0):
        true_xy = sim.obj_pos(d["name"])[:2]
        # silhouette centre vs body origin: equal for the symmetric objects, ~1.5 cm for the T
        assert np.linalg.norm(np.asarray(d["xy"]) - true_xy) < 0.02


def test_pitch_cap_limits_the_planned_pitch():
    """A fixed cap (deploy) and a per-episode random cap (training DR) both keep the planned
    grasp pitch at or below the cap."""
    env = rg.RigGraspEnv(dr=rg.GraspDR(enabled=True, pitch_cap_deg=(60.0, 70.0)), seed=3)
    for s in range(3):
        env.reset(seed=s)
        assert env.pl["pitch"] <= np.radians(70.0) + 1e-9
    env.max_pitch = float(np.radians(60.0))
    env.reset(seed=7)
    assert env.pl["pitch"] <= np.radians(60.0) + 1e-9
