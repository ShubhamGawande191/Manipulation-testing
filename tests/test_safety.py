"""Unit tests: watchdog, workspace box, velocity cap."""

import numpy as np
import pytest

from robot_manipulator.core.safety import MotionBudget, VelocityCap, Watchdog, WorkspaceBox


def test_watchdog_staleness():
    t = {"now": 0.0}
    wd = Watchdog(timeout_s=0.1, clock=lambda: t["now"])
    assert not wd.stale
    t["now"] = 0.05
    assert not wd.stale
    t["now"] = 0.15
    assert wd.stale
    wd.beat()
    assert not wd.stale and wd.age_s == 0.0


def test_workspace_box():
    box = WorkspaceBox(lo=np.array([-0.1, -0.2, 0.0]), hi=np.array([0.3, 0.2, 0.25]))
    assert box.contains([0.0, 0.0, 0.1])
    assert not box.contains([0.0, 0.0, 0.3])
    np.testing.assert_allclose(box.clamp([0.5, -0.5, 0.1]), [0.3, -0.2, 0.1])


def test_velocity_cap():
    cap = VelocityCap(max_speed=np.array([1.0, 2.0]))
    stepped = cap.clamp_step(current=[0.0, 0.0], target=[10.0, -10.0], dt=0.1)
    np.testing.assert_allclose(stepped, [0.1, -0.2])
    # inside the limit -> passes through untouched
    np.testing.assert_allclose(cap.clamp_step([0.0, 0.0], [0.05, -0.1], 0.1), [0.05, -0.1])


def _run_budget(times, dt=0.02):
    now = [times[0]]
    b = MotionBudget(dt, clock=lambda: now[0])
    out = []
    for t in times:
        now[0] = t
        out.append(b.take())
    return np.array(out)


def test_motion_budget_exact_schedule_is_unchanged():
    assert np.all(_run_budget([k * 0.02 for k in range(500)]) == 0.02)


def test_motion_budget_jitter_does_not_slow_the_arm():
    rng = np.random.default_rng(0)
    t = np.arange(500) * 0.02 + rng.uniform(0, 0.009, 500)
    assert _run_budget(t).sum() == pytest.approx(500 * 0.02, abs=0.02)


def test_motion_budget_holds_the_cap_over_any_interval():
    rng = np.random.default_rng(1)
    t = np.cumsum(rng.choice([0.0, 0.001, 0.02, 0.15], 400))
    got = _run_budget(t)
    assert got.max() <= 0.02
    for i in range(len(t)):
        moved = np.cumsum(got[i:])
        assert np.all(moved <= t[i:] - t[i] + 1.5 * 0.02 + 1e-9)
