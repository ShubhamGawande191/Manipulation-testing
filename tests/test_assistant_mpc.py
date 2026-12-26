import numpy as np
import pytest

from robot_manipulator.assistant.mpc import ACC, DT, HAND, MpcSession
from robot_manipulator.assistant.teleop import Session, SimScene, Teleop
from robot_manipulator.assistant.teleop_check import episode, pick_and_place
from robot_manipulator.sim.envs.cube_place import TABLE_Z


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


def test_the_slopes_are_those_of_the_arm():
    planner = MpcSession(SimScene(48605)).planner
    qs = np.random.default_rng(0).uniform(planner.lo, planner.hi, (12, 5))
    p, jac = planner.points(qs)
    for j in range(4):
        moved = [planner.fk.tip(np.r_[q + 1e-6 * np.eye(5)[j], 0.0]) for q in qs]
        assert np.allclose((moved - p) / 1e-6, jac[:, :, j], atol=1e-5)


def test_a_plan_does_not_depend_on_the_plans_before_it():
    """The matrices are kept and only refilled: nothing of an earlier plan may stay in them."""

    def plan(planner, q, target, posts):
        flat = np.zeros(12)
        guess = np.tile(q, (12, 1))
        goal = np.tile(target, (12, 1))
        floor = TABLE_Z + 0.003
        return planner.plan(q, np.zeros(5), guess, goal, flat + 1.4, flat, flat + 1, floor, posts)

    q = MpcSession(SimScene(48605)).arm.cmd[:5]
    here = MpcSession(SimScene(48605)).arm.tip()
    post = [(here[:2] + [0.0, 0.07], 0.06, 0.3)]
    jobs = [([0.01, 0, 0], []), ([0, 0.02, 0], post), ([0, 0, -0.02], []), ([0, -0.01, 0], post)]
    used = MpcSession(SimScene(48605)).planner
    for by, posts in jobs + jobs[::-1]:
        fresh = MpcSession(SimScene(48605)).planner
        assert np.array_equal(plan(used, q, here + by, posts), plan(fresh, q, here + by, posts))


def test_a_short_move_that_turns_far_gets_there():
    s = MpcSession(SimScene(48812, twin="shifted"))
    at = {"do": "move", "x": 259, "y": -55, "z": 60, "pitch": 80}
    assert s.command({**at, "turn": 140})["result"] == "arrived"
    assert s.command({**at, "x": 262, "turn": 80})["result"] == "arrived"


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


@pytest.mark.parametrize("plan", [True, False])
def test_chase_puts_the_cube_on_a_point_that_moves(plan):
    s = MpcSession(SimScene(48741, fault={"slide": "place"}))
    scene, env = s.scene, s.scene.env
    ticks = [0]
    tick = s._tick

    def counted(q):
        tick(q)
        ticks[0] += 1

    s._tick = counted
    x, y = 1e3 * env.cube()[:2]
    s.command({"do": "aside"})
    s.command({"do": "grip", "width": 50})
    for turn in np.degrees(env.yaw_est) + [0, 90]:
        if s.command({"do": "move", "x": x, "y": y, "z": 60, "turn": turn})["result"] == "arrived":
            break
    s.command({"do": "move", "x": x, "y": y, "z": 10, "speed": 30})
    s.command({"do": "grip", "close": True})
    assert s.command({"do": "move", "by": [0, 0, 60]})["jaw_gap_mm"] > 12

    def aim(t):  # exact, so only the moving is tested
        a = scene.clock * scene._turn + (t - ticks[0] / 50) * scene._turn * 50
        c, si = np.cos(a), np.sin(a)
        return scene._hub + np.array([[c, -si], [si, c]]) @ scene._spoke

    near = 1e3 * aim(ticks[0] / 50 + 1)  # `chase` keeps the pitch this move settles on
    assert s.command({"do": "move", "x": near[0], "y": near[1], "z": 60})["result"] == "arrived"
    assert s.chase(aim, lambda: ticks[0] / 50, 0.012, -1.25, plan=plan) == "arrived"
    s.command({"do": "move", "by": [0, 0, 60]})
    out = s.command({"do": "done"})
    assert out["success"] and out["error_mm"] < 12, out


@pytest.mark.parametrize("cap", [1.0, 0.1])
def test_chase_stops_following_what_it_has_grasped(cap):
    speed = 20 * cap
    s = MpcSession(SimScene(48741, cap, fault={"slide": "cube", "slide_speed": speed}))
    env, ticks, tick = s.scene.env, [0], s._tick

    def counted(q):
        tick(q)
        ticks[0] += 1

    s._tick = counted
    s.command({"do": "aside"})
    s.command({"do": "grip", "width": 50})
    x, y = 1e3 * env.cube()[:2]
    for turn in np.degrees(env.yaw_est) + [0, 90]:
        if s.command({"do": "move", "x": x, "y": y, "z": 60, "turn": turn})["result"] == "arrived":
            break
    # the target is where the cube is now, so it goes wherever the hand takes it
    s.chase(lambda t: env.cube()[:2].copy(), lambda: ticks[0] / 50, 0.01, 0.0)
    assert abs(env.cube()[2] - env.side / 2 + 0.0275) < 0.01  # still on the table
    assert s.command({"do": "move", "by": [0, 0, 60]})["jaw_gap_mm"] > 12


def test_a_thing_resting_on_the_table_is_not_taken_for_sag():
    """Once wound up, the correction pressed the opened hand onto the table (issue 008)."""
    from robot_manipulator.sim.envs.cube_place import TABLE_Z

    s = MpcSession(SimScene(seed=48770))
    s.command({"do": "aside"})
    x, y = 1e3 * s.scene.env.cube_est[:2]
    s.command({"do": "move", "x": x, "y": y, "z": 60})
    s.command({"do": "move", "x": x, "y": y, "z": 12})
    s.command({"do": "grip", "close": True})
    s.command({"do": "move", "by": [0, 0, 40]})
    tip = s.arm.tip(s.arm.cmd)
    # 5 mm lower than it was picked up: the cube is on the table before the fingertip gets there
    s.command({"do": "move", "x": 1e3 * tip[0], "y": 1e3 * tip[1], "z": 7})
    assert s.offset[2] <= 0
    assert 1e3 * (s.arm.tip(s.arm.cmd)[2] - TABLE_Z) > 5


def test_a_move_ends_when_the_hand_cannot_take_the_angle():
    s = MpcSession(SimScene(48605))
    s.planner.plan = lambda q, last, guess, *rest: np.tile(q[:5], (len(guess), 1))  # stands still
    ticks, tick = [0], s._tick

    def count(q):
        ticks[0] += 1
        assert ticks[0] < 1000, "it never gives up"
        return tick(q)

    s._tick = count
    pitch = np.degrees(s.arm.cmd[1:4].sum()) - 5
    assert s.move(s._here(), pitch=pitch).startswith("unreachable: stuck")


@pytest.mark.parametrize("turn", [-65, 25])
def test_open_jaws_of_a_tilted_hand_do_not_press_on_the_table(turn):
    scene = SimScene(48605)
    s = MpcSession(scene)
    at = {"do": "move", "x": 220, "y": 60, "pitch": 80, "turn": turn}  # away from the cube
    s.command({**at, "z": 60})
    assert s.command({**at, "z": 6, "speed": 40})["result"] == "arrived"
    for width in (60, 10, 40):
        s.command({"do": "grip", "width": width})
    s.command({"do": "grip", "close": True})
    assert scene.press == 0
    assert s.arm.tip()[2] < TABLE_Z + 0.012  # and it came down again as they closed


def test_fingers_hang_lower_half_open_and_tilted():
    s = MpcSession(SimScene(48605))
    at = np.array([0.2, 0.0, 0.02])

    def drop(pitch, gap):
        q = s.arm.ik.solve(at, np.radians(pitch), np.radians(-23), margin=0.0)
        return 1e3 * s.fingers.drop(np.r_[q[:5], -gap / 40])

    assert drop(90, 2) < 1 and 4 < drop(90, 30) < 6 and 9 < drop(80, 60) < 12


@pytest.mark.parametrize("kind", [Session, MpcSession])
def test_closing_low_gets_down_where_sticking_motors_stop_short(kind):
    """Issue 014: joints that stick leave the hand millimetres above where it was told to go."""
    lowest = {}
    for low in (False, True):
        scene = SimScene(48901, twin="shifted_exact")
        s = kind(scene)
        at = {"do": "move", "x": 220, "y": 60, "pitch": 90, "turn": 0}  # away from the cube
        s.command({**at, "z": 60})
        s.command({"do": "grip", "width": 40})
        assert s.command({**at, "z": 6, "speed": 40})["result"] == "arrived"
        seen, tick = [], s._tick

        def watched(q, tick=tick, s=s, seen=seen):
            tick(q)
            seen.append(1e3 * (s.arm.tip()[2] - TABLE_Z - s.fingers.drop(s.arm.q)))

        s._tick = watched
        s.command({"do": "grip", "close": True, **({"low": True} if low else {})})
        lowest[low] = min(seen)
        assert scene.press == 0
        s.command({"do": "move", "by": [0, 0, 60]})
        assert 1e3 * (s.arm.tip()[2] - TABLE_Z) > 40  # and it still lifts from there
    assert 0 < lowest[True] < 3 < lowest[False]
