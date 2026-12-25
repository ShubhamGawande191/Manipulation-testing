import numpy as np
import pytest

from robot_manipulator.assistant.mpc import ACC, DT, HAND, MpcSession
from robot_manipulator.assistant.teleop import Session, SimScene, Teleop
from robot_manipulator.assistant.teleop_check import episode, pick_and_place


def test_mpc_places_the_cube_around_a_post():
    row = episode((48631, 1.0, "mpc", 130))
    assert row["success"] and not row["touched_post"]


def test_the_post_is_solid_for_a_mover_that_ignores_it():
    scene = SimScene(48631, fault={"post_mm": 130})
    pick_and_place(Session(scene))
    assert scene.touched


@pytest.mark.parametrize("cap", [1.0, 0.1])
def test_every_planned_step_keeps_the_limits(cap):
    s = MpcSession(SimScene(48605, max_vel=cap))
    sent, plan = [], s.planner.plan

    def spy(q, last, *rest):
        out = plan(q, last, *rest)
        sent.append((q[:5].copy(), last.copy(), out[0]))
        return out

    s.planner.plan = spy
    reply = s.command({"do": "move", "x": 220, "y": -60, "z": 80})
    assert reply["result"] == "arrived"
    assert np.linalg.norm(np.array(reply["tip_mm"]) - [220, -60, 80]) < 2.5
    for q, last, first in sent:
        assert np.abs(first - q).max() <= cap * DT * 1.02
        assert np.abs(first - q - last).max() <= ACC * DT**2 * 1.05


def test_routes_keep_clear_or_say_so():
    s = MpcSession(SimScene(48605))
    start, goal = np.array([0.22, -0.17, 0.03]), np.array([0.22, 0.17, 0.03])
    keep = (np.array([0.22, 0.0]), 0.01 + HAND, 0.1)
    path = s.route(start, goal, [keep])
    near = np.linalg.norm(path[:, :2] - keep[0], axis=1) < keep[1] - 0.001
    assert (path[near, 2] >= 0.1).all()
    assert s.route(start, goal, [(keep[0], 0.16, 0.6)]) is None  # too tall, too wide


def test_the_page_can_use_it_in_the_twin_only(tmp_path):
    with pytest.raises(ValueError):
        Teleop(folder=tmp_path, panel=object(), mpc=True)
    t = Teleop(folder=tmp_path, mpc=True)
    t.command({"do": "reset", "seed": 48605})
    assert isinstance(t.session, MpcSession)
    assert t.command({"do": "move", "x": 220, "y": 0, "z": 90})["result"] == "arrived"
    t.close()
