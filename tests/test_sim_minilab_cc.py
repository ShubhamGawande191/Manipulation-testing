"""Scripted fader and encoder skills on the MiniLab twin (closed loop on sim MIDI)."""

import numpy as np
import pytest

pytest.importorskip("mujoco")

from robot_manipulator.sim import minilab as ml  # noqa: E402
from robot_manipulator.sim.minilab_cc import (  # noqa: E402
    Bench,
    CCParams,
    Unreachable,
    run_encoder,
    run_fader,
    sample_encoder_trials,
    sample_fader_trials,
)
from robot_manipulator.sim.minilab_press import aligned_roll, finger_heading, make_ik  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return ml.load_config()


def test_aligned_roll_works_with_a_tilted_tool():
    ik = make_ik()
    q = ik.solve([0.30, -0.10, 0.02], np.radians(50.0), margin=0.05)
    roll = aligned_roll(ik, q, 0.0)
    assert roll is not None
    q[4] = roll
    heading = finger_heading(ik, q)
    assert abs((heading + np.pi / 2) % np.pi - np.pi / 2) < np.radians(2)


def test_bench_steers_the_finger_low_point_and_refuses_far_targets(cfg):
    fd = cfg["faders"]
    start = [fd["near_x"] + 0.01, fd["y"][1], 0.06]
    bench = Bench(cfg, start)
    assert np.allclose(bench.measured_kb(), start, atol=1e-3)
    bench.goto([start[0] - 0.02, start[1], 0.05], 0.06)
    bench.hold(0.5)
    # the twin's soft servos sag and stop short by several mm (6.7 mm here), not more
    assert np.linalg.norm(bench.measured_kb() - bench.p) < 0.010
    lo, hi = bench.finger_x_extent(0.0, 0.004)
    assert lo < 0 < hi and 0.005 < bench.half_width < 0.015
    with pytest.raises(Unreachable):
        Bench(cfg, [-0.40, 0.0, 0.06])


@pytest.mark.parametrize(
    "index,start,target",
    [(1, 20, 90), (0, 100, 30), (3, 127, 60), (2, 50, 127)],
    ids=["push-then-pull", "starts-above", "starts-at-the-stop", "to-the-stop"],
)
def test_fader_reaches_target_and_touches_nothing_else(cfg, index, start, target):
    r = run_fader(cfg, index, start, target)
    assert r.planned and r.success and r.clean, (r.final, r.note, r.other_events, r.pad_touches)
    assert abs(r.final - target) <= 3 and r.true_error < 3.5


def test_fader_open_loop_baseline_runs_without_cc_feedback(cfg):
    pp = CCParams(feedback=False, fader_push_offset_m=0.008, fader_pull_offset_m=-0.016)
    r = run_fader(cfg, 1, 20, 90, pp=pp)
    assert r.planned and r.final is not None and r.strokes == 2


@pytest.mark.parametrize("index,delta", [(5, 12), (0, -20)], ids=["near-row", "far-row"])
def test_encoder_turns_by_delta_and_touches_nothing_else(cfg, index, delta):
    r = run_encoder(cfg, index, delta)
    assert r.planned and r.success and r.clean, (r.final, r.note, r.other_events, r.pad_touches)
    assert r.true_error <= 3.0
    assert np.sign(r.final - cfg["encoders"]["start_value"]) == np.sign(delta)


def test_trial_samplers_and_summary():
    rng = np.random.default_rng(0)
    faders = sample_fader_trials(40, rng)
    assert {f for f, _, _ in faders} == {0, 1, 2, 3}
    assert all(0 <= s <= 127 and 0 <= t <= 127 and abs(s - t) >= 10 for _, s, t in faders)
    encoders = sample_encoder_trials(40, rng)
    assert {e for e, _ in encoders} == set(range(8))
    assert all(4 <= abs(d) <= 30 for _, d in encoders) and {np.sign(d) for _, d in encoders} == {
        -1,
        1,
    }
