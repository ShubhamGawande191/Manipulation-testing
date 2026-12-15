"""Melody on the MiniLab twin: note names, song loading, MIDI export, one slow clean play."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from robot_manipulator.io.midi import NOTE_OFF, NOTE_ON  # noqa: E402
from robot_manipulator.sim import minilab as ml  # noqa: E402
from robot_manipulator.sim.minilab_melody import (  # noqa: E402
    MelodyParams,
    MelodyPlayer,
    load_song,
    note_number,
    reference_events,
    save_mid,
)


@pytest.mark.parametrize(
    ("name", "num"), [("C4", 60), ("E4", 64), ("F#3", 54), ("Bb4", 70), ("C3", 48), ("c5", 72)]
)
def test_note_number(name, num):
    assert note_number(name) == num


def test_jingle_bells_loads_and_fits_the_keyboard():
    song = load_song("jingle_bells")
    assert len(song.notes) == len(song.beats) == 51
    lo, hi = min(song.notes), max(song.notes)
    first = ml.load_config()["keys"]["first_note"]
    assert first <= lo and hi < first + 25
    onsets, durs = song.schedule(120, lead_in_s=1.0)
    assert onsets[0] == pytest.approx(1.0)
    assert durs[0] == pytest.approx(0.5)  # one beat at 120 bpm


def test_reference_mid_round_trip(tmp_path):
    mido = pytest.importorskip("mido")
    song = load_song("jingle_bells")
    ev = reference_events(song, 120)
    assert sum(e.kind == NOTE_ON for e in ev) == sum(e.kind == NOTE_OFF for e in ev) == 51
    path = save_mid(ev, tmp_path / "ref.mid", bpm=120)
    notes = [m.note for m in mido.MidiFile(path).tracks[0] if m.type == "note_on" and m.velocity]
    assert notes == list(song.notes)


def test_slow_play_is_clean_on_the_nominal_keyboard():
    """60 bpm at the validated 1 rad/s cap, after practice: every note on time, nothing extra
    (tempo sweep 2026-12-15: 51/51, mean onset error 2 ms)."""
    cfg, song = ml.load_config(), load_song("jingle_bells")
    s = MelodyPlayer(cfg, song, 60, MelodyParams(max_vel=1.0)).practise(3)[-1].summary()
    assert s["played"] == 51 and s["on_time"] == 51 and s["extra"] == 0


def test_graze_of_a_song_neighbour_moves_the_aim():
    """A press that also sounds the next song note within the graze window is a graze, not that
    note played early: practice must aim away from it (the bug behind 5/10 clean poses,
    2026-12-15)."""
    from robot_manipulator.io.midi import MidiEvent
    from robot_manipulator.sim.minilab_melody import Performance

    cfg, song = ml.load_config(), load_song("jingle_bells")
    p = MelodyPlayer(cfg, song, 60, MelodyParams())
    i = next(k for k in range(len(song.notes) - 1) if abs(song.notes[k + 1] - song.notes[k]) == 2)
    t0, nb = float(p.onsets[i]), song.notes[i + 1]
    events = [
        MidiEvent(t0, NOTE_ON, 0, song.notes[i], 80),
        MidiEvent(t0 + 0.02, NOTE_ON, 0, nb, 40),
    ]
    errors = [0.0] * len(song.notes)
    p.learn(Performance(events, None, errors, 0.0, 0.0, 0.0))
    away = np.sign(p._key[song.notes[i]]["y"] - p._keys_y[nb])
    assert np.sign(p.shifts[i]) == away and abs(p.shifts[i]) > 0
