"""Cube pick and place twin: the grip physics it depends on, and the runner the real arm uses."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from robot_manipulator.rig import cube as rc  # noqa: E402
from robot_manipulator.sim.envs import cube_place as cp  # noqa: E402


@pytest.fixture(scope="module")
def env():
    return cp.CubePlaceEnv(cp.CubeDR(enabled=False))


def grip_cube(env, friction=None):
    """Close on the cube with the script, then lift 30 mm and more."""
    obs, _ = env.reset(seed=0, options=dict(cube=[0.22, 0.0], place=[0.22, 0.1], yaw=0.0))
    if friction is not None:
        env.model.geom_friction[env._geom, 0] = friction
    act = cp.Scripted()
    while obs[13] < 0.5:
        obs, *_ = env.step(act(obs))
    for _ in range(5):
        obs, *_ = env.step([0, 0, 1, 0, 1])
    return obs


def test_held_cube_stops_the_jaws_and_does_not_creep_out(env):
    obs = grip_cube(env)
    assert -0.7 < obs[11] < -0.45  # 24 mm between the pads; read -0.05 when they sank in
    assert obs[13] == 1.0  # the policy can tell it is holding
    above = lambda: env.cube()[2] - env.ik.fk.tip(env.be.read()["q_true"])[2]  # noqa: E731
    z = above()
    for _ in range(40):
        env.step([0, 0, 0, 0, 1])
    assert abs(above() - z) < 0.001  # was 7 mm in 5 s


def test_cube_friction_reaches_the_grip(env):
    grip_cube(env, friction=0.02)
    assert env.cube()[2] - cp.TABLE_Z < 0.02  # slips out


def test_command_waits_for_the_joints(env):
    """A command ahead of the arm looks like sag to the policy; it may lead by one step, no more."""
    env.reset(seed=1)
    rng = np.random.default_rng(0)

    def lead():
        q = cp.joint_target(env.ik, env.tip_cmd, env.d_roll, env.grip_cmd, env.cmd)
        return np.max(np.abs(q[:5] - env.cmd[:5]))

    leads = []
    for _ in range(120):
        env.step(rng.choice([-1.0, 1.0], 5))
        leads.append(lead())
    assert max(leads) < cp.MAX_VEL / cp.POLICY_HZ + 0.01 and np.median(leads) < 0.005
    env.step(np.zeros(5))
    env.step(np.zeros(5))
    assert lead() < 0.001


def test_script_has_no_hidden_state(env):
    """Its action must follow from the observation alone, or a policy cannot learn it (0/200)."""
    act, (obs, _) = cp.Scripted(), env.reset(seed=2)
    seen = []
    for _ in range(90):
        seen.append((obs, act(obs)))
        obs, _, term, *_ = env.step(seen[-1][1])
        if term:
            break
    for obs, a in reversed(seen):  # fresh script, other order: same answers
        np.testing.assert_array_equal(cp.Scripted()(obs), a)


def test_script_places_the_cube_in_every_twin():
    from robot_manipulator.sim.train_cube import _eval_job

    for twin in ("train", "shifted"):
        _, _, rows = _eval_job(("scripted", twin, range(4)))
        assert sum(r["success"] for r in rows) >= 3


@pytest.mark.parametrize(
    ("cube", "place", "why"),
    [
        ([0.22, 0.0], [0.25, 0.08], None),
        ([0.22, 0.0], [0.40, 0.0], "destination_outside_area"),
        ([0.10, 0.0], [0.22, 0.0], "cube_outside_area"),
        ([0.22, 0.0], [0.24, 0.0], "too_close"),
        ([np.nan, 0.0], [0.24, 0.0], "cube_outside_area"),
    ],
)
def test_commands_outside_training_are_refused(cube, place, why):
    assert rc.refuse(np.array(cube), np.array(place)) == why


def test_real_runner_on_the_twin():
    """Photo, detection, motion and photo check: the code of `rig cube --live`."""
    try:
        a, true_mm = rc.twin_attempt(cp.Scripted(), seed=1, twin="clean")
    except (mujoco.FatalError, RuntimeError, AttributeError) as e:
        pytest.skip(f"no offscreen rendering: {e}")
    assert a.result == "success" and true_mm < 15
    assert abs(a.err_mm - true_mm) < 3  # the camera's verdict agrees with the simulator
    assert len(a.trace["obs"]) == len(a.trace["action"]) == len(a.trace["cmd"])


def test_no_cube_means_no_reach(env):
    """An empty table: the arm looks, reports, and never goes to the ready pose."""

    class Arm:
        step_max = 0.0
        calls: list = []

        def __getattr__(self, name):
            return lambda *a, **k: self.calls.append(name)

    arm = Arm()
    a = rc.attempt(arm, None, lambda: np.full((480, 640, 3), 230, np.uint8), [0.22, 0.05])
    assert a.result == "no_single_cube"
    assert arm.calls == ["home", "grip", "observe"]
