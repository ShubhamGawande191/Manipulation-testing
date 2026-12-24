"""Live player with fake MIDI and no audio device: sound, note-off, velocity, kit, unplug, log."""

import ctypes.util

import mido
import numpy as np
import pytest

from robot_manipulator.eval.scorer import KeySequence, score
from robot_manipulator.io.audio import AudioClip, write_wav
from robot_manipulator.io.live_sound import (
    SOUNDFONT,
    FluidPiano,
    LiveMixer,
    LiveSession,
    PortWatcher,
    load_kit,
)
from robot_manipulator.io.midi import EventLog

SR = 48000
needs_synth = pytest.mark.skipif(
    ctypes.util.find_library("fluidsynth") is None or not SOUNDFONT.exists(),
    reason="needs libfluidsynth and a GM soundfont",
)


class Clock:
    t = 10.0

    def __call__(self):
        return self.t


def on(note, velocity=100):
    return mido.Message("note_on", note=note, velocity=velocity)


def off(note):
    return mido.Message("note_off", note=note)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


@pytest.fixture
def piano():
    p = FluidPiano(SR)
    yield p
    p.close()


@needs_synth
def test_piano_velocity_note_off_and_pitch(piano):
    s = LiveSession(LiveMixer(piano))
    assert rms(s.audio_block(4800, 0)) < 1e-4  # silent before any key
    levels = []
    for vel in (30, 110):
        s.on_message(on(69, vel))
        x = s.audio_block(SR // 2, 0)
        levels.append(rms(x))
        s.on_message(off(69))
        s.audio_block(2 * SR, 0)
        assert rms(s.audio_block(4800, 0)) < 0.02 * levels[-1]  # note-off silences it
    assert levels[1] > 3 * levels[0]
    peak = np.argmax(np.abs(np.fft.rfft(x[:, 0]))) * SR / len(x)
    assert peak == pytest.approx(440, abs=4)  # A4: right sample rate and channel layout


@needs_synth
def test_unplug_silences_held_note_and_replug_plays(piano):
    s = LiveSession(LiveMixer(piano))
    ports, opened = ["Minilab3:Minilab3 MIDI 36:0"], []

    class Port:
        closed = False

        def close(self):
            self.closed = True

    def open_port(name, cb):
        opened.append((Port(), cb))
        return opened[-1][0]

    w = PortWatcher(s, "minilab3 midi", lambda: list(ports), open_port)
    assert w.check() == "open" and w.check() is None
    opened[0][1](on(60))
    held = rms(s.audio_block(SR // 4, 0))
    ports.clear()
    assert w.check() == "lost" and opened[0][0].closed and w.check() is None
    s.audio_block(2 * SR, 0)
    assert rms(s.audio_block(4800, 0)) < 0.02 * held
    ports.append("Minilab3:Minilab3 MIDI 40:0")  # comes back under another client number
    assert w.check() == "open"
    opened[1][1](on(60))
    assert rms(s.audio_block(SR // 4, 0)) == pytest.approx(held, rel=0.3)
    assert len(s.disconnects) == 1 and s.disconnects[0]["back_t"] is not None
    assert [e.kind for e in s.log.events] == ["note_on", "note_on"]  # no invented note-off


def test_kit_maps_note_to_wav_resamples_and_scales(tmp_path):
    x = np.full(2205, 0.5)
    write_wav(tmp_path / "48-mail.wav", AudioClip(x, 22050, 0.0))
    write_wav(tmp_path / "readme.wav", AudioClip(x, 22050, 0.0))
    kit = load_kit(tmp_path, SR)
    assert list(kit) == [48] and kit[48].shape == (4800, 2)
    m = LiveMixer(kit=kit)
    s = LiveSession(m)
    s.on_message(on(48, 127))
    s.on_message(off(48))  # one-shot: plays on
    assert s.audio_block(128, 0)[-1] == pytest.approx([0.5, 0.5], abs=1e-3)
    s.audio_block(4800 - 128, 0)
    assert rms(s.audio_block(128, 0)) == 0
    s.on_message(on(50))  # not in the kit, no piano
    assert rms(s.audio_block(128, 0)) == 0 and len(s.latencies_s) == 1


def test_duplicate_kit_note_is_refused(tmp_path):
    for name in ("48-a.wav", "48-b.wav"):
        write_wav(tmp_path / name, AudioClip(np.zeros(10), SR, 0.0))
    with pytest.raises(ValueError, match="two samples"):
        load_kit(tmp_path, SR)


def test_latency_and_log_reach_the_scorer(tmp_path):
    clock = Clock()
    s = LiveSession(LiveMixer(kit={48: np.ones((10, 2), np.float32)}), clock)
    for note in (48, 50, 52):
        clock.t += 0.5
        s.on_message(on(note))
        s.on_message(off(note))
        clock.t += 0.002  # the block is computed 2 ms later and heard 5 ms after that
        s.audio_block(128, 0.005)
    assert s.latencies_s == pytest.approx([0.007])
    assert s.summary()["latency_ms"]["median"] == pytest.approx(7)
    log = EventLog.load(s.log.save(tmp_path / "events.jsonl"))
    assert log.events == s.log.events and log.events[0].t == pytest.approx(0.5)
    assert score(KeySequence((48, 50, 52)), log.events).success
