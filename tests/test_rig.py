"""Auto-reset rig logic that needs no hardware: grasp planning against the tray walls, gripper
opening, and the rig-moved check."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from robot_manipulator.rig.perception import load_rig, rig_changed, rig_mask  # noqa: E402
from robot_manipulator.rig.scripted import grip_opening, jaw_plan  # noqa: E402
from robot_manipulator.vision.workspace import WorkspaceCamera  # noqa: E402

RIG = load_rig()


def _obj(x, y, angle=0.0, size=(0.04, 0.035)):
    return {"xy": [x, y], "angle_deg": angle, "size_m": list(size), "area": 1000}


def test_grip_opening_monotonic_and_clamped():
    g_small, h_small = grip_opening(0.015)
    g_big, h_big = grip_opening(0.045)
    assert g_big < g_small  # more negative = wider
    assert h_big > h_small
    assert grip_opening(1.0)[0] == pytest.approx(-1.833)


def test_jaw_plan_centre_ok_corner_refused():
    (x0, x1), (y0, y1) = RIG["tray"]["x"], RIG["tray"]["y"]
    assert jaw_plan(_obj((x0 + x1) / 2, (y0 + y1) / 2), RIG) is not None
    # the 2026-11-01 failure: small blob 1.5 cm from the side wall, in the back corner
    assert jaw_plan(_obj(x1 - 0.015, y0 + 0.015, size=(0.03, 0.015)), RIG) is None


def test_jaw_plan_turns_jaws_parallel_to_a_near_wall():
    x1, (y0, y1) = RIG["tray"]["x"][1], RIG["tray"]["y"]
    # squarish object 4 cm from the back wall: closing along x would hit it, along y fits
    plan = jaw_plan(_obj(x1 - 0.045, (y0 + y1) / 2, angle=90.0, size=(0.036, 0.033)), RIG)
    assert plan is not None
    th = plan[0] % np.pi
    assert abs(th - np.pi / 2) < 0.2


def test_rig_changed_detects_moved_walls_not_brightness():
    cam = WorkspaceCamera.from_config()
    h, w = 480, 640
    rng = np.random.default_rng(0)
    base = np.full((h, w, 3), 200, np.uint8)
    base += rng.integers(0, 6, base.shape, dtype=np.uint8)
    m = rig_mask(cam, RIG, (h, w))
    assert m.sum() > 1000
    brighter = np.clip(base.astype(int) + 25, 0, 255).astype(np.uint8)  # sun: global shift
    assert rig_changed(base, brighter, cam, RIG) < 0.01
    moved = base.copy()
    moved[m > 0] = (60, 60, 60)  # something dark where the tray walls were
    assert rig_changed(base, moved, cam, RIG) > 0.3


def test_vectorised_couplings_match_the_reference():
    mujoco = pytest.importorskip("mujoco")
    from robot_manipulator.sim.model import JointCouplings, apply_joint_couplings, load_model

    m = load_model()
    d1, d2 = mujoco.MjData(m), mujoco.MjData(m)
    jc = JointCouplings(m)
    rng = np.random.default_rng(0)
    for _ in range(20):
        d1.qpos[:] = d2.qpos[:] = m.qpos0 + rng.normal(0, 0.5, m.nq)
        apply_joint_couplings(m, d1)
        jc(d2)
        assert np.allclose(d1.qpos, d2.qpos, atol=1e-12)
