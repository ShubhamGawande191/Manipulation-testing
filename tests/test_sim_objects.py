"""Random objects, the grip rule, and one recorded pick and place of each kind."""

import sys

import numpy as np
import pytest

from robot_manipulator.assistant.grips import different, grips
from robot_manipulator.profile import REPO
from robot_manipulator.sim.objects import HELD_OUT, TRAIN, thing

sys.path.insert(0, str(REPO / "tracks" / "agent-teleop"))


@pytest.mark.parametrize("family", TRAIN + HELD_OUT)
def test_a_thing_is_always_the_same_and_stands_on_the_table(family):
    one = thing(family, 3)
    thing.cache_clear()
    assert one == thing(family, 3) != thing(family, 4)
    assert 0.004 < one.rest < 0.04 and 0.01 <= one.mass <= 0.06


def test_grips_close_across_the_short_side_of_a_bar():
    u = np.linspace(-1, 1, 25)
    bar = np.array([(0.03 * a, 0.008 * b) for a in u for b in (-1, 1)])
    bar = np.vstack([bar, [(0.03 * a, 0.008 * b) for a in (-1, 1) for b in u]]) + [0.2, 0.05]
    best = different(grips(bar, np.array([0.2, 0.05])))[0]
    assert abs(np.degrees(best[1]) - 90) <= 10 and best[3] == pytest.approx(0.016, abs=0.004)
    assert np.linalg.norm(best[2] - [0.2, 0.05]) < 0.006


@pytest.mark.parametrize("mover", ["script", "mpc"])
@pytest.mark.parametrize("skill", ["pick", "place"])
def test_recording(tmp_path, skill, mover):
    from collect import episode
    from learn import AHEAD, table

    row = episode((48810, skill, mover, ("block",), "train", str(tmp_path)))
    assert row["success"], row
    (file,) = tmp_path.glob("*.npz")
    z = np.load(file)
    assert len(z["q"]) == len(z["cmd"]) == len(z["qpos"]) > 200
    assert np.abs(np.diff(z["cmd"], axis=0)).max() < 0.1  # what was sent, without jumps
    x, y = table([file], skill)
    assert np.isfinite(x).all() and y.shape == (len(x), 6 * AHEAD)
