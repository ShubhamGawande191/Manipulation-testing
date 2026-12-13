"""Sim MIDI converters (no MuJoCo): joint samples in, the device's MidiEvents out."""

import numpy as np
import pytest

from robot_manipulator.eval.scorer import EncoderDelta, FaderTarget, PressHold, PressKey, score
from robot_manipulator.io.midi import CONTROL_CHANGE, NOTE_OFF, NOTE_ON, MidiEvent
from robot_manipulator.io.midi_map import summarize_events
from robot_manipulator.sim.minilab_midi import EncoderCC, FaderCC, KeyTrigger


def trig() -> KeyTrigger:
    return KeyTrigger(first=0.02, on=0.06, speed_v1=0.0, speed_v127=4.0, note=60, channel=0)


def feed(src, samples):
    out = []
    for t, x in samples:
        out += src.update(t, x)
    return out


def ramp(speed, t_end, dt=0.005, t0=0.0):
    return [(t0 + i * dt, speed * i * dt) for i in range(int(round(t_end / dt)) + 1)]


def test_note_on_at_second_contact_with_interpolated_time():
    ev = feed(trig(), ramp(1.0, 0.1))  # 1 rad/s: crosses 0.06 rad at t = 0.06 s
    assert [e.kind for e in ev] == [NOTE_ON]
    assert ev[0].number == 60 and ev[0].t == pytest.approx(0.06, abs=1e-9)


def test_velocity_follows_speed_and_not_the_sample_rate():
    slow = feed(trig(), ramp(1.0, 0.1))[0].value
    fast = feed(trig(), ramp(3.0, 0.05))[0].value
    assert abs(slow - (1 + 126 * 1.0 / 4.0)) <= 1 and abs(fast - (1 + 126 * 3.0 / 4.0)) <= 1
    # a coarse 20 ms sampling of the same motion gives the same velocity (crossings interpolated)
    assert abs(feed(trig(), ramp(3.0, 0.06, dt=0.02))[0].value - fast) <= 1


def test_velocity_is_clamped_to_1_127():
    assert feed(trig(), ramp(50.0, 0.01, dt=0.001))[0].value == 127
    t = KeyTrigger(0.02, 0.06, speed_v1=1.0, speed_v127=4.0, note=60, channel=0)
    assert feed(t, ramp(0.1, 1.0))[0].value == 1


def test_no_note_when_released_before_second_contact_and_no_retrigger_while_held():
    t = trig()
    assert feed(t, [(0, 0.0), (0.1, 0.05), (0.2, 0.0)]) == []
    ev = feed(t, [(0.3, 0.07), (0.4, 0.03), (0.5, 0.07), (0.6, 0.0)])
    # dipping back between the contacts neither releases nor re-fires
    assert [e.kind for e in ev] == [NOTE_ON, NOTE_OFF]
    assert ev[1].t == pytest.approx(0.5 + 0.1 * (0.07 - 0.02) / 0.07)


def test_press_scores_through_the_one_scorer():
    t = trig()
    ev = feed(t, ramp(1.0, 0.07)) + feed(t, [(0.5, 0.07), (0.51, 0.0)])
    assert score(PressKey(60), ev).success
    assert score(PressHold(60, min_hold_s=0.4), ev).success
    assert not score(PressHold(60, min_hold_s=0.5), ev).success
    assert not score(PressKey(61), ev).success


def test_fader_is_silent_until_it_moves_then_tracks_position():
    f = FaderCC(travel=0.037, cc=82, channel=0)
    assert f.update(0.0, 0.0) == [] and f.update(0.1, 0.0) == []
    ev = feed(f, [(0.2, 0.0185), (0.3, 0.037), (0.4, 0.05)])
    assert [(e.kind, e.number, e.value) for e in ev] == [
        (CONTROL_CHANGE, 82, 64),
        (CONTROL_CHANGE, 82, 127),
    ]
    assert score(FaderTarget(cc=82, target=127), ev).success


def test_encoder_counts_detents_and_clamps():
    e = EncoderCC(counts_per_rev=64, start_value=64, cc=74, channel=0)
    step = 2 * np.pi / 64
    ev = feed(e, [(0.0, 0.0)] + [(0.1 * i, i * step) for i in range(1, 11)])
    assert [x.value for x in ev] == list(range(65, 75))
    assert score(EncoderDelta(cc=74, delta=9), ev).success  # scorer counts from the first event
    e.reset()
    ev = feed(e, [(0.0, 0.0), (1.0, -2 * np.pi * 2)])  # two turns back: clamps at 0
    assert [x.value for x in ev] == [0]


def test_midi_map_summary():
    ev = [
        MidiEvent(0.0, NOTE_ON, 0, 48, 20),
        MidiEvent(0.1, NOTE_OFF, 0, 48, 0),
        MidiEvent(0.2, NOTE_ON, 0, 72, 110),
        MidiEvent(0.3, CONTROL_CHANGE, 0, 82, 0),
        MidiEvent(0.4, CONTROL_CHANGE, 0, 82, 127),
    ]
    s = summarize_events(ev)
    assert (s["notes"]["lowest"], s["notes"]["highest"]) == (48, 72)
    assert (s["notes"]["velocity_min"], s["notes"]["velocity_max"]) == (20, 110)
    assert s["cc"][82]["min"] == 0 and s["cc"][82]["max"] == 127 and s["cc"][82]["max_step"] == 127


def test_encoder_detent_hysteresis_stops_chatter_on_a_boundary():
    e = EncoderCC(counts_per_rev=64, start_value=64, cc=74, channel=0, hysteresis=0.25)
    step = 2 * np.pi / 64
    # wobbling around the midpoint between two counts sends nothing
    wobble = [(0.0, 0.0)] + [(0.01 * i, (0.5 + 0.2 * (-1) ** i) * step) for i in range(1, 20)]
    assert feed(e, wobble) == []
    # a real turn past the detent does, once
    assert [x.value for x in feed(e, [(1.0, 0.8 * step), (1.1, 0.7 * step)])] == [65]
