"""The reactive chain: it finishes, survives interference, and the wider objects are sound."""

import sys

import numpy as np
import pytest

from robot_manipulator.assistant.chain import grip_height
from robot_manipulator.profile import REPO
from robot_manipulator.sim.objects import SCAN_LIST, SCANS, WIDER, thing

sys.path.insert(0, str(REPO / "tracks" / "agent-teleop"))
here = [f for f in WIDER if f != "scan" or SCANS.exists()]  # the scans are a separate download


@pytest.mark.parametrize("family", here)
def test_wider_things_stand_and_are_always_the_same(family):
    one = thing(family, 5)
    thing.cache_clear()
    assert one == thing(family, 5) and 0.002 < one.rest < 0.07


def test_scan_list_has_no_repeats():
    names = SCAN_LIST.read_text().split()
    assert len(names) == len(set(names)) > 40


def test_grip_is_low_on_low_things_and_within_the_palm_on_tall_ones():
    assert grip_height(0.006) == 3 and grip_height(0.025) == pytest.approx(10.5)
    assert grip_height(0.12) == pytest.approx(90)


@pytest.mark.parametrize("event", ["none", "descend", "snatch", "goal"])
def test_watching_chain_gets_it_there_whatever_happens(event):
    from reactive import episode

    row = episode((48910, ("block",), event, "watch", "script", "train", None))
    assert row["happened"] and row["success"], row
    if event == "snatch":
        assert "it is no longer in the jaws" in [w for _, w in row["log"]]
    assert 0 < row["hold_n"] <= row["peak_n"] and np.isfinite(row["lean_deg"])


def test_looking_once_loses_a_thing_that_was_taken_away():
    from reactive import episode

    row = episode((48910, ("block",), "descend", "once", "script", "train", None))
    assert row["happened"] and not row["success"]
