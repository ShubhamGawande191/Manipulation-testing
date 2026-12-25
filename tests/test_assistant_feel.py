import numpy as np
import pytest

from robot_manipulator.assistant import feel
from robot_manipulator.assistant.feel import Touch, Where
from robot_manipulator.assistant.mpc import MpcSession
from robot_manipulator.assistant.teleop import SimScene
from robot_manipulator.sim.envs.cube_place import TABLE_Z

SQUARE = np.array([[0.22, 0.0], [0.24, 0.0], [0.24, 0.02], [0.22, 0.02]])
MIDDLE = SQUARE.mean(0)


@pytest.mark.parametrize("side", [1, -1])
def test_a_finger_that_lands_says_the_thing_is_on_its_side(side):
    where = Where(SQUARE)
    where.felt(MIDDLE, 0.0, 0.046, "landed", side)
    assert side * where.middle[0] > 0.004


def test_without_a_side_a_landing_favours_neither():
    where = Where(SQUARE, n=4000)
    where.felt(MIDDLE, 0.0, 0.046, "landed", 0)
    assert abs(where.middle[0]) < 0.002
    assert where.off[:, 0].std() > feel.SPREAD  # it did rule out the middle


def test_what_slipped_away_was_there_and_nothing_was_not():
    chance = {}
    for what in ("slipped", "empty"):
        where = Where(SQUARE)
        where.felt(MIDDLE, 0.0, 0.07, what)
        chance[what] = where.chance(MIDDLE, 0.0, 0.07)
    assert chance["slipped"] > chance["empty"] + 0.1


def test_touch_tells_which_finger_was_pushed():
    arm = MpcSession(SimScene(48605)).arm
    q, touch = arm.q.copy(), Touch(arm)
    ends = [touch._end(i, q)[:2] for i in range(2)]
    turn = float(np.arctan2(*(ends[0] - ends[1])[::-1]))
    q[4] += np.arctan2(ends[0][1], ends[0][0]) - turn  # one finger in front of the other
    ends = [touch._end(i, q)[:2] for i in range(2)]
    turn = float(np.arctan2(*(ends[0] - ends[1])[::-1]))
    for i, side in ((0, 1), (1, -1)):
        z = touch._end(i, q)[2]
        lift = [(touch._end(i, q + 1e-4 * np.eye(6)[k])[2] - z) / 1e-4 for k in range(5)]
        assert touch(q, 0.3 * np.array(lift), turn) == side
        assert touch(q, 0.3 * np.array(lift), turn + np.pi) == -side


def test_a_short_move_that_turns_far_gets_there():
    s = MpcSession(SimScene(48812, twin="shifted"))
    at = {"do": "move", "x": 259, "y": -55, "z": 60, "pitch": 80}
    assert s.command({**at, "turn": 140})["result"] == "arrived"
    assert s.command({**at, "x": 262, "turn": 80})["result"] == "arrived"


def test_a_stopped_lift_goes_on():
    s = MpcSession(SimScene(48605))
    s.command({"do": "move", "x": 240, "y": 0, "z": 40})
    move, said = s.move, []

    def stopped_once(goal, *a, **k):
        said.append(move(goal - [0, 0, 0.04] if not said else goal, *a, **k))
        return "resistance" if len(said) == 1 else said[-1]

    s.move = stopped_once
    assert feel.rise(s, 60) == pytest.approx(60, abs=4) and len(said) == 2


def test_a_camera_that_is_wrong_is_found_out_by_feel():
    """One finger lands on the thing at the first try."""
    from robot_manipulator.sim.objects import corners, thing

    said = {}
    for tries in (1, 4):
        fault = {"bias_xy": (0.007, -0.007)}
        scene = SimScene(48803, fault=fault, thing=thing("mug", 48803), twin="shifted")
        env = scene.env
        p = corners(env.model, env.data, env.model.body("cube").id)
        pts = p[:, :2] + env.cube_est[:2] - env.cube()[:2]
        s = MpcSession(scene)
        said[tries] = feel.pick(s, pts, float(p[:, 2].max() - TABLE_Z), tries)[0]
        held = scene._held() and env.cube()[2] - TABLE_Z > 0.03
        assert held == (tries == 4)
    assert said == {1: "down: resistance", 4: "picked"}
