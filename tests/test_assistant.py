"""Exercise the camera API without opening hardware."""

import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from importlib.resources import files

from robot_manipulator.assistant.server import Feed, Handler


def test_local_camera_routes(tmp_path):
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.feeds = {"/workspace.jpg": Feed(tmp_path / "missing")}
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:

            def request(path, headers=None, method="GET"):
                client = HTTPConnection(*server.server_address, timeout=3)
                try:
                    client.request(method, path, headers=headers or {})
                    response = client.getresponse()
                    return response.status, response.read()
                finally:
                    client.close()

            assert b"NO MOTION" in request("/")[1]
            assert request("/workspace.jpg") == (204, b"")
            assert request("/", {"Host": "outside.invalid"})[0] == 403
            assert request("/workspace.jpg", {"Sec-Fetch-Site": "cross-site"})[0] == 403
            assert request("/arm.move_joints")[0] == 404
            assert request("/", method="POST")[0] == 404
        finally:
            server.shutdown()
            thread.join()


def test_twin_transfer_and_limits():
    import pytest

    pytest.importorskip("mujoco")
    from robot_manipulator.assistant.twin import run

    result = run({"workspace_px": [[390, 311], [482, 297]]})
    assert result["lifted"] and result["placed"]
    assert result["error_mm"] < 20
    assert len(result["frames"]) == 8
    for bad in (
        {"pose": [99] * 6},
        {"pose": [float("nan")] * 6},
        {"workspace_px": [[0, 0], [482, 297]]},
        {"workspace_px": [[400, 300], [401, 301]]},
        {"live": True},
    ):
        with pytest.raises(ValueError):
            run(bad)


def test_far_workspace_transfer_needs_shallower_hover():
    import pytest

    pytest.importorskip("mujoco")
    from robot_manipulator.assistant.twin import run

    result = run({"workspace_px": [[522, 184], [291, 184]]})
    assert result["lifted"] and result["placed"]
    assert result["error_mm"] < 20


def test_cube_requires_one_central_candidate():
    import cv2
    import numpy as np
    import pytest

    from robot_manipulator.assistant.cube import locate

    frame = np.full((480, 640), 230, dtype=np.uint8)

    def detect():
        return locate(cv2.imencode(".jpg", frame)[1].tobytes())

    with pytest.raises(ValueError):
        detect()
    frame[260:309, 325:355] = 30
    assert detect() == [340, 273]
    frame[260:309, 255:285] = 30
    with pytest.raises(ValueError):
        detect()


def test_physical_panel_mapping_and_replay(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import numpy as np
    import pytest

    from robot_manipulator.assistant.follower import STEP, Panel
    from robot_manipulator.harness.units import CMD_JOINTS, JointMap
    from robot_manipulator.profile import ACTIVE

    q = np.array([0.0, -0.5, 0.3, 0.2, 0.0, -0.8])
    commands = []
    bus = SimpleNamespace(sync_read=lambda *a, **kw: dict.fromkeys(CMD_JOINTS, 0))
    backend = SimpleNamespace(
        _robot=SimpleNamespace(bus=bus),
        read=lambda: {"q": q.copy()},
        joint_map=JointMap.from_yaml(ACTIVE.joint_map),
        dry_run=True,
        command=commands.append,
    )
    monkeypatch.setattr("robot_manipulator.assistant.follower.position_issues", lambda _: [])
    panel = Panel()
    monkeypatch.setattr(panel, "connection", lambda: nullcontext(backend))
    for i, name in enumerate(CMD_JOINTS):
        state = panel.request({"action": "read"})
        cmd = dict(joint=name, direction=1, token=state["token"])
        assert panel.request(cmd)["dry_run"]
        np.testing.assert_allclose(commands[-1], q + np.eye(6)[i] * STEP)
        with pytest.raises(ValueError):
            panel.request(cmd)
    state = panel.request({"action": "read"})
    q[2] += 0.1
    with pytest.raises(ValueError, match="Pose changed"):
        panel.request(dict(joint="gripper", direction=-1, token=state["token"]))
    with pytest.raises(ValueError):
        panel.request({"live": True})
    assert len(commands) == 6


def test_supervised_steps_and_stop(monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    import pytest

    from robot_manipulator.assistant import follower
    from robot_manipulator.harness.units import CMD_JOINTS, JointMap
    from robot_manipulator.profile import ACTIVE

    monkeypatch.setattr(follower, "require_trial", lambda: None)
    q = np.array([0.0, -0.5, 0.3, 0.2, 0.0, -0.8])
    bus = SimpleNamespace(sync_read=lambda *a, **kw: dict.fromkeys(CMD_JOINTS, 1))
    backend = SimpleNamespace(
        _robot=SimpleNamespace(bus=bus),
        read=lambda: {"q": q.copy()},
        joint_map=JointMap.from_yaml(ACTIVE.joint_map),
        dry_run=False,
    )
    steps = []

    def step(goal):
        steps.append(goal.copy())
        q[:] = goal
        return q.copy()

    arm = SimpleNamespace(
        be=backend,
        lo=q - 1,
        hi=q + 1,
        cmd=q,
        step=step,
        tip=lambda _: [0, 0, 0.2],
        _guards=lambda: None,
    )
    monkeypatch.setattr(follower, "position_issues", lambda _: [])
    panel = follower.Panel(arm)
    state = panel.request({"action": "read"})
    result = panel.request(dict(joint="shoulder_pan", direction=1, token=state["token"]))
    assert len(steps) == 15
    assert result["measured"][0] == pytest.approx(0.02)
    assert panel.request({"action": "stop"})["stopped"]
    with pytest.raises(RuntimeError, match="halted"):
        panel.request(dict(joint="shoulder_pan", direction=1, token=result["token"]))
    assert len(steps) == 15


def test_live_gate_before_serial(monkeypatch, tmp_path):
    import pytest

    from robot_manipulator.assistant import follower

    monkeypatch.setattr(follower, "REPO", tmp_path)
    monkeypatch.setattr(follower, "read_only", lambda: pytest.fail("opened serial"))
    with pytest.raises(RuntimeError, match="01_bench"):
        with follower.supervised_session():
            pytest.fail("live")


def test_measured_wrist_optics():
    import numpy as np
    import pytest
    import yaml

    pytest.importorskip("mujoco")
    from robot_manipulator.profile import REPO
    from robot_manipulator.sim.model import load_model

    model = load_model()
    cfg = yaml.safe_load((REPO / "config/extrinsics/wrist_mount.yaml").read_text())
    intrinsics = yaml.safe_load((REPO / "config/camera_intrinsics/wrist.yaml").read_text())
    camera = model.camera("wrist_cam")
    assert camera.bodyid[0] == model.body(cfg["body"]).id
    np.testing.assert_allclose(camera.pos, cfg["t_m"], atol=1e-6)
    import mujoco

    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, camera.quat)
    np.testing.assert_allclose(rot.reshape(3, 3) * [1, -1, -1], cfg["R"], atol=2e-6)
    assert np.tan(camera.fovy[0] * np.pi / 360) == pytest.approx(
        intrinsics["image_size"][1] / (2 * intrinsics["camera_matrix"][1][1])
    )


def test_encoder_outside_calibration():
    from types import SimpleNamespace

    from robot_manipulator.assistant.follower import CMD_JOINTS, position_issues

    raw = dict.fromkeys(CMD_JOINTS, 2048)
    raw["shoulder_lift"] = 910
    robot = SimpleNamespace(
        bus=SimpleNamespace(sync_read=lambda *a, **kw: raw),
        calibration=dict.fromkeys(CMD_JOINTS, SimpleNamespace(range_min=918, range_max=3394)),
    )
    assert position_issues(robot) == ["shoulder_lift encoder 910 outside 918–3394"]
    raw["shoulder_lift"] = 2048
    assert not position_issues(robot)


def test_page_state_is_declared_before_the_first_render():
    """A later `let stopped` threw at load and left Stop motion without a handler."""
    html = files("robot_manipulator.assistant").joinpath("index.html").read_text()
    assert html.index("stopped=false") < html.index("\nrender();")
