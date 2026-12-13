import numpy as np
import pytest

from robot_manipulator.eval.smoothness import log_dimensionless_jerk, reversals_per_s, sparc
from robot_manipulator.eval.stats import bootstrap_ci, fmt_rate, mcnemar_p, wilson


def test_wilson_known_values_and_edges():
    lo, hi = wilson(34, 100)
    assert lo == pytest.approx(0.2546, abs=1e-3) and hi == pytest.approx(0.4372, abs=1e-3)
    assert wilson(0, 20)[0] == 0.0 and wilson(0, 20)[1] == pytest.approx(0.161, abs=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)
    assert fmt_rate(34, 100) == "34 % [25-44] (n=100)"


def test_mcnemar_exact():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(10, 0) == pytest.approx(2 / 1024)
    assert mcnemar_p(5, 5) == 1.0


def test_bootstrap_ci_brackets_the_median():
    v = np.random.default_rng(0).normal(3.0, 1.0, 200)
    lo, hi = bootstrap_ci(v)
    assert lo < np.median(v) < hi and hi - lo < 0.5
    assert np.isnan(bootstrap_ci([])[0])


def test_reversals_count_direction_changes_only():
    hz = 50.0
    t = np.arange(100) / hz
    zigzag = np.where(np.arange(100) % 2 == 0, 0.0, 0.01)[:, None]  # reverses every tick
    ramp = (0.01 * t)[:, None]
    assert reversals_per_s(ramp, hz) == 0.0
    assert reversals_per_s(zigzag, hz) == pytest.approx(98 / (99 / hz))
    assert reversals_per_s(1e-6 * zigzag, hz) == 0.0  # below min_step: not a direction


def test_smooth_profile_scores_better_than_an_oscillating_one():
    hz = 50.0
    t = np.linspace(0, 2, 101)
    bell = np.sin(np.pi * t / 2) ** 2  # one smooth movement
    wobbly = bell * (1 + 0.5 * np.sin(2 * np.pi * 6 * t))
    assert sparc(bell, hz) > sparc(wobbly, hz)
    pos = np.cumsum(bell) / hz
    pos_w = np.cumsum(np.abs(wobbly)) / hz
    assert log_dimensionless_jerk(pos, hz) > log_dimensionless_jerk(pos_w, hz)
