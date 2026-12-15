"""No serial port, camera or motor writes. Real IK, fake encoder feedback."""

from types import SimpleNamespace

import numpy as np
import pytest

from robot_manipulator.assistant import follower, transfer
from robot_manipulator.harness.units import CMD_JOINTS, JointMap
from robot_manipulator.profile import ACTIVE
from robot_manipulator.rig.arm import RigArm

PAIR = [[390, 311], [482, 297]]
PLAN = dict(action="plan", workspace_px=PAIR)


@pytest.fixture
def panel(monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.setattr(follower, "require_trial", lambda: None)
    monkeypatch.setattr(follower, "position_issues", lambda robot: [])
    monkeypatch.setattr(transfer, "locate", lambda frame: frame)
    bus = SimpleNamespace(sync_read=lambda *a, **kw: dict.fromkeys(CMD_JOINTS, 1))
    backend = SimpleNamespace(
        _robot=SimpleNamespace(bus=bus),
        dry_run=False,
        joint_map=JointMap.from_yaml(ACTIVE.joint_map),
        read=lambda: {"q": np.zeros(6)},
    )
    arm = RigArm(live=False, backend=backend, max_vel=0.1)
    arm.cmd = transfer.plan(arm, *transfer.targets(PAIR))[0][1][0].copy()
    arm.q = arm.cmd.copy()
    backend.read = lambda: {"q": arm.q.copy()}
    arm._guards = lambda: None
    arm.steps = 0
    arm.object = True

    def step(q):
        assert np.max(abs(q - arm.cmd)) <= arm.step_max + 1e-8
        arm.steps += 1
        arm.cmd = q.copy()
        arm.q = q.copy()
        if arm.object:
            arm.q[5] = min(arm.q[5], -0.25)
        return arm.q

    arm.step = step
    return follower.Panel(arm, transfer=True)


def snapshot():
    return PAIR[0]


def prepare(panel):
    return dict(action="execute", token=panel.cube_request(PLAN, snapshot)["token"])


def test_one_attempt(panel):
    cmd = prepare(panel)
    assert panel.arm.steps == 0
    assert panel.cube_request(cmd, snapshot) == {"completed": True}
    assert panel.arm.steps > 1000
    assert panel.arm.tip()[2] == pytest.approx(0.11, abs=0.001)
    with pytest.raises(RuntimeError, match="halted"):
        panel.cube_request(cmd, snapshot)


def test_moved_cube_or_changed_plan(panel):
    cmd = prepare(panel)
    with pytest.raises(ValueError, match="Cube moved"):
        panel.cube_request(cmd, lambda: [410, 311])
    with pytest.raises(ValueError, match="matching"):
        panel.cube_request(cmd, snapshot)
    cmd = prepare(panel)
    prepare(panel)
    with pytest.raises(ValueError, match="matching"):
        panel.cube_request(cmd, snapshot)
    assert not panel.arm.steps


def test_dry(panel):
    panel.transfer = False
    panel.arm.be.dry_run = True
    assert "token" not in panel.cube_request(PLAN, snapshot)
    with pytest.raises(ValueError):
        panel.cube_request(dict(action="execute", token="x"), snapshot)
    assert not panel.arm.steps


def test_stop(panel):
    step = panel.arm.step

    def interrupt(q):
        panel.request({"action": "stop"})
        return step(q)

    panel.arm.step = interrupt
    with pytest.raises(RuntimeError, match="Stopped|stopped"):
        panel.cube_request(prepare(panel), snapshot)
    assert panel.arm.steps == 1


def test_empty_grip(panel):
    panel.arm.object = False
    with pytest.raises(RuntimeError, match="grip unconfirmed"):
        panel.cube_request(prepare(panel), snapshot)
    assert panel.aborted


def test_bad_markers():
    for px in ([[0, 0], [1, 1]], [[390, 311]] * 2, [[np.nan, 311], [482, 297]], [1, 2]):
        with pytest.raises(ValueError):
            transfer.targets(px)
