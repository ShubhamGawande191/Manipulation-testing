import pytest

from robot_manipulator.assistant import feel
from robot_manipulator.assistant.mpc import MpcSession
from robot_manipulator.assistant.teleop import SimScene
from robot_manipulator.sim.envs.cube_place import TABLE_Z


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
    z = s.arm.tip()[2]
    assert feel.rise(s, 60) == "arrived" and len(said) == 2
    assert s.arm.tip()[2] - z == pytest.approx(0.06, abs=0.004)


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
