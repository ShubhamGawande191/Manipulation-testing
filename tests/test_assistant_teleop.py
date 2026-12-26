"""Step-by-step driving: the twin session, the shared commands, and the rules of the live one."""

import threading
import types

import cv2
import numpy as np
import pytest

pytest.importorskip("mujoco")

from robot_manipulator.assistant.teleop import LiveScene, Session, SimScene, Teleop
from robot_manipulator.assistant.teleop_check import episode
from robot_manipulator.sim.envs.cube_place import TABLE_Z


def test_a_plain_rule_can_pick_and_place_with_the_commands():
    row = episode((48000, 1.0, "rule", 0))
    assert row["success"] and row["error_mm"] < 20


@pytest.fixture
def drive():
    made = []
    yield lambda *a, **k: made.append(Teleop(*a, **k)) or made[-1]
    for t in made:
        t.close()


def test_commands_are_checked_and_replies_hide_the_true_pose(drive, tmp_path):
    t = drive(tmp_path)
    with pytest.raises(ValueError, match="reset"):
        t.command({"do": "look"})
    look = t.command({"do": "reset", "seed": 48001})
    assert set(look) == {  # nothing about where the cube really is
        "tip_mm", "pitch_deg", "turn_deg", "jaw_gap_mm", "jaw_blocked", "strain_mm",
        "goal", "place_px",
    }  # fmt: skip
    for bad in (
        {"do": "fly"},
        {"do": "move", "z": -5},
        {"do": "move", "x": float("nan")},
        {"do": "move", "by": [0, 0, 5], "torque": 1},
        {"do": "grip"},
        {"do": "done", "ok": True},
    ):
        with pytest.raises(ValueError):
            t.command(bad)
    before = look["tip_mm"][2]
    after = t.command({"do": "move", "by": [0, 0, -30], "why": "closer"})
    assert after["result"] == "arrived" and before - after["tip_mm"][2] > 20
    assert len(t.log.read_text().splitlines()) == 2
    assert set(t.frames) == {"workspace", "wrist"}


def test_table_stops_the_arm_instead_of_the_motors_pushing_on():
    s = Session(SimScene(48002))
    assert s.command({"do": "move", "z": 40})["result"] == "arrived"
    result = s.move(s.arm.tip(s.arm.cmd) - [0, 0, 0.08])
    assert result == "resistance"
    assert s.state()["strain_mm"] < 12


def test_stop_works_during_a_move(drive, tmp_path):
    t = drive(tmp_path)
    t.command({"do": "reset", "seed": 48003})
    timer = threading.Timer(0.2, t.command, [{"do": "stop"}])
    timer.start()
    with pytest.raises(RuntimeError, match="Stopped"):
        for dz in (-60, 60) * 20:
            t.command({"do": "move", "by": [0, 0, dz], "speed": 5})
    with pytest.raises(RuntimeError, match="Stopped"):
        t.command({"do": "grip", "close": True})
    assert "Stopped" in t.log.read_text()  # failures are kept


def test_live_scene_uses_the_supervised_arm_and_latches(drive, tmp_path):
    sim = SimScene(48004)
    jpeg = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    feed = types.SimpleNamespace(snapshot=lambda: jpeg)
    feeds = {"/workspace.jpg": feed, "/wrist.jpg": feed}
    panel = types.SimpleNamespace(arm=sim.arm, aborted=False)
    t = drive(tmp_path, panel=panel, feeds=feeds)
    with pytest.raises(ValueError):
        t.command({"do": "reset", "seed": 1})
    t.command({"do": "reset", "place_px": [437, 277]})
    assert isinstance(t.session.scene, LiveScene)
    with pytest.raises(ValueError, match="twin only"):
        t.command({"do": "grip", "close": True, "low": True})
    assert t.command({"do": "move", "by": [0, 0, -10]})["result"] == "arrived"
    t.command({"do": "stop"})
    assert panel.aborted
    with pytest.raises(RuntimeError, match="inspection"):
        t.command({"do": "reset", "place_px": [437, 277]})
    with pytest.raises(RuntimeError, match="supervised"):
        LiveScene(types.SimpleNamespace(arm=None, aborted=False), feeds, [0, 0])


def test_hidden_faults_really_happen():
    s = Session(SimScene(48400, fault={"bump_mm": (25, 20)}))
    before = s.scene.env.cube()
    s.command({"do": "move", "z": 30})
    assert np.allclose(1e3 * (s.scene.env.cube() - before)[:2], [25, 20], atol=1)
    # a nudged camera: the ring is drawn where the destination really appears, the numbers are off
    off = []
    for fault in ({}, {"camera_mm": (20, 20)}):
        s = Session(SimScene(48400, fault=fault))
        seen = s.command({"do": "where", "px": [float(v) for v in s.scene.place_px]})
        off.append(1e3 * s.scene.env.place - [seen["x"], seen["y"]])
    assert np.allclose(off[1] - off[0], [20, 20], atol=1)


def test_the_twin_driver_gets_the_ordinary_calibration_errors():
    scene = SimScene(48401)
    env = scene.env
    assert np.abs(env._bias_q[:5]).max() > 1e-3 and np.linalg.norm(env.shared) > 1e-3
    assert np.allclose(scene.arm.q - env.be.read()["q"], env._bias_q, atol=1e-6)
    seen = scene.cam.pixel_to_plane([scene.place_px], TABLE_Z)[0, :2]
    assert np.allclose(seen - env.place, env.shared, atol=1e-3)


def test_a_turning_wrist_separates_the_two_camera_errors():
    import importlib.util

    from robot_manipulator.profile import REPO

    path = REPO / "tracks" / "agent-teleop" / "camera_check.py"
    spec = importlib.util.spec_from_file_location("camera_check", path)
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    a, b, turns = np.array([20.0, -5.0]), np.array([3.0, 12.0]), np.radians([10, 60, 120])
    spin = [np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) for t in turns]
    found = check.solve(turns, [a + r @ b for r in spin])
    assert np.allclose(found, [a, b])
