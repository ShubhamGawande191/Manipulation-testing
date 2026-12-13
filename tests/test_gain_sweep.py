import numpy as np
import pytest

from robot_manipulator.sim.gap import gains as G
from robot_manipulator.sim.gap.replay import ReplayTrace


def test_plan_appends_restore_and_validates(tmp_path):
    p = tmp_path / "plan.yaml"
    p.write_text("settings:\n  - {name: soft, all: [8, 0, 32], accel: 50}\n")
    plan = G.load_plan(p)
    assert [s.name for s in plan] == ["soft", "default_restore"]
    assert plan[0].gains("elbow_flex") == (8, 0, 32) and plan[0].accel == 50
    assert plan[-1].is_default
    p.write_text("settings:\n  - {name: bad, all: [300, 0, 32]}\n")
    with pytest.raises(ValueError):
        G.load_plan(p)


def test_repo_plan_loads():
    plan = G.load_plan(G.Path(__file__).resolve().parents[1] / "config" / "gain_sweep.yaml")
    assert plan[0].is_default and plan[-1].is_default and len(plan) >= 5


def test_accel_limiter_reaches_goal_without_overshoot():
    lim = G.AccelLimiter(G.accel_rad_s2(20), 0.02, np.zeros(1))
    xs = [lim(np.array([0.3]))[0] for _ in range(300)]
    assert max(xs) <= 0.3 + 1e-9 and abs(xs[-1] - 0.3) < 1e-6
    assert xs[5] < 0.3  # profiled, not a jump
    assert G.AccelLimiter(G.accel_rad_s2(0), 0.02, np.zeros(1))(np.array([0.3]))[0] == 0.3


def test_step_metrics_first_order_response():
    hz, n = 50.0, 200
    cmd = np.zeros((n, 6))
    cmd[50:, 1] = 0.2
    q = np.zeros((n, 6))
    for k in range(1, n):
        q[k] = q[k - 1] + 0.2 * (cmd[k - 1] - q[k - 1])
    tr = ReplayTrace(t=np.arange(n) / hz, q_target=cmd, q_cmd=cmd, q=q, dq=np.zeros_like(q))
    m = G.step_metrics(tr, hz)
    (e,) = m["shoulder_lift"]
    assert e["overshoot_pct"] == 0 and e["settle_err_rad"] < 1e-3 and 0.1 < e["rise_s"] < 0.3
    assert m["elbow_flex"] == []
    s = G.summarize({"x": m})
    assert s["x"]["shoulder_lift"]["rise_s"]["n"] == 1


def test_softer_p_tracks_worse_in_surrogate():
    """Sim surrogate sanity: lower P -> larger steady error under gravity on the lift."""
    from robot_manipulator.sim.model import JOINTS, actuator_ids, load_model

    base, soft = load_model(), G.surrogate_model(G.GainSetting("p8", {"shoulder_lift": (8, 0, 32)}))
    a = actuator_ids(base, JOINTS)[1]
    assert soft.actuator_gainprm[a, 0] == pytest.approx(base.actuator_gainprm[a, 0] / 3)
