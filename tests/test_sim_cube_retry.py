"""Look again and retry: the rules, the learner's inputs, the twin and the real-arm runner."""

import mujoco
import numpy as np
import pytest

from robot_manipulator.rig import cube as rc
from robot_manipulator.rig import retry as rt
from robot_manipulator.sim import train_retry as tr
from robot_manipulator.sim.envs import cube_place as cp
from robot_manipulator.sim.envs.cube_retry import CubeRetry

CUBE, GOAL = np.array([0.20, 0.05]), np.array([0.25, -0.05])


def a_try(outcome, after=None, aim=None, jaw=0.3):
    return rt.Try(aim or rt.Aim(), outcome, CUBE, GOAL, after, jaw)


def test_measured_misplacement_is_subtracted():
    miss = np.array([0.012, -0.007])
    aim = rt.searching([a_try(rt.PLACED, GOAL + miss)])
    assert np.allclose(aim.cube, -miss) and np.allclose(aim.place, -miss)


@pytest.mark.parametrize(("outcome", "axis"), [(rt.EMPTY, 1), (rt.BLOCKED, 0)])
def test_search_goes_to_both_sides_of_the_first_aim(outcome, axis):
    one = a_try(outcome, CUBE)
    second = rt.searching([one])
    third = rt.searching([one, a_try(outcome, CUBE, second)])
    d2, d3 = (tr.frame(0.3) @ a.cube for a in (second, third))
    assert np.allclose(d2, -d3)
    assert abs(d2[axis]) == pytest.approx(rt.STEP) and abs(d2[1 - axis]) < 1e-9


@pytest.mark.parametrize("side", [1, -1])
def test_search_starts_where_the_cube_was_pushed(side):
    after = CUBE + tr.frame(0.3).T @ [0.001, side * 0.006]
    aim = rt.pushed([a_try(rt.EMPTY, after)])
    assert np.allclose(tr.frame(0.3) @ aim.cube, [0, side * rt.STEP])


def test_learner_sees_the_same_after_turning_the_scene():
    """Outcome, photo and encoders enter in the jaw frame; only the last three say where."""

    def turned(angle):
        R = tr.frame(-angle)
        t = rt.Try(rt.Aim(R @ [0.004, 0.001], np.zeros(2)), rt.EMPTY, R @ CUBE, R @ GOAL, None)
        t.after = R @ (CUBE + [0.003, -0.008])
        t.jaw, t.lag = 0.3 + angle, np.r_[R @ [0.002, 0.005], 0.01]
        return t

    a, b = tr.features([turned(0.0)] * 2), tr.features([turned(0.7)] * 2)
    assert np.allclose(a[:-3], b[:-3]) and len(a) == tr.S_DIM


def test_action_and_aim_are_inverse():
    tries = [a_try(rt.EMPTY, CUBE, rt.Aim(np.array([0.005, 0.0]), np.array([0.005, 0.0])))]
    assert np.allclose(tr.action_of(tries, tr.shifted(tries, [0.004, -0.012])), [0.004, -0.012])


def test_offset_stays_for_all_tries_of_a_command():
    env = CubeRetry("far")
    env.reset(43003)
    off = env.bias.copy()
    first, _ = env.step(rt.Aim())
    assert first[0].outcome == rt.EMPTY
    assert np.allclose(env.bias, off) and np.linalg.norm(off) == pytest.approx(0.018)
    assert np.linalg.norm(env.seen - env.env.cube()[:2] - off) < 0.01  # only detection noise


def test_runner_corrects_a_measured_miss_on_the_twin():
    """Camera 18 mm off: placed too far off, seen in the photo, right on the second try."""
    try:
        done, true_mm = rc.twin_attempts(
            cp.Scripted(), seed=1, twin="train", tries=3, bias=(0.0, 0.018)
        )
    except (mujoco.FatalError, RuntimeError, AttributeError) as e:
        pytest.skip(f"no offscreen rendering: {e}")
    assert [a.result for a in done][0] != "success"
    assert done[-1].result == "success" and true_mm < 15 and len(done) <= 3
