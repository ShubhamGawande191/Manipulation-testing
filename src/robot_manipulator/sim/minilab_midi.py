"""Sim MIDI: turns MiniLab joint positions into the same `MidiEvent`s the real device sends.

`eval/scorer.py` therefore scores a sim episode and a real one through one code path. The three
converters are plain classes fed ``(t, position)`` samples, so they are tested without MuJoCo:

- `KeyTrigger`: two contacts per key, like a velocity-sensitive keybed. The first contact starts
  a timer, the second fires note-on with a velocity set by the time between them. Note-off fires
  when the key rises back above the first contact. Crossing times are interpolated inside the
  sample interval, so velocity does not depend on the physics step.
- `FaderCC`: position along the slot -> CC 0..127, sent on change.
- `EncoderCC`: endless knob in absolute mode; every ``1/counts_per_rev`` of a turn moves the CC
  value by one, clamped to 0..127.

All mapping constants come from ``config/minilab.yaml`` and are drafts until the real device's
MIDI sweep is recorded (board task ``minilab-midi-map``).
"""

from __future__ import annotations

import numpy as np

from robot_manipulator.io.midi import (
    CONTROL_CHANGE,
    NOTE_OFF,
    NOTE_ON,
    EventLog,
    MidiEvent,
    MidiState,
)
from robot_manipulator.sim import minilab as ml


def _cross(t0: float, x0: float, t1: float, x1: float, level: float) -> float:
    """Time at which the segment (t0, x0) -> (t1, x1) passes ``level``."""
    return t1 if x1 == x0 else t0 + (t1 - t0) * (level - x0) / (x1 - x0)


class KeyTrigger:
    def __init__(
        self, first: float, on: float, speed_v1: float, speed_v127: float, note: int, channel: int
    ) -> None:
        if not 0 <= first < on:
            raise ValueError("need 0 <= first < on")
        self.first, self.on = first, on
        self.speed_v1, self.speed_v127 = speed_v1, speed_v127
        self.note, self.channel = note, channel
        self.reset()

    def reset(self) -> None:
        self._prev: tuple[float, float] | None = None
        self._t_first: float | None = None
        self.held = False

    def velocity(self, speed: float) -> int:
        frac = (speed - self.speed_v1) / (self.speed_v127 - self.speed_v1)
        return int(np.clip(round(1 + 126 * frac), 1, 127))

    def update(self, t: float, angle: float) -> list[MidiEvent]:
        prev, self._prev = self._prev, (t, angle)
        if prev is None:
            return []
        t0, a0 = prev
        out: list[MidiEvent] = []
        if not self.held:
            if a0 < self.first <= angle:
                self._t_first = _cross(t0, a0, t, angle, self.first)
            if a0 < self.on <= angle and self._t_first is not None:
                t_on = _cross(t0, a0, t, angle, self.on)
                dt = max(t_on - self._t_first, 1e-9)
                vel = self.velocity((self.on - self.first) / dt)
                out.append(MidiEvent(t_on, NOTE_ON, self.channel, self.note, vel))
                self.held = True
            elif angle < self.first:
                self._t_first = None
        elif angle < self.first:
            t_off = _cross(t0, a0, t, angle, self.first)
            out.append(MidiEvent(t_off, NOTE_OFF, self.channel, self.note, 0))
            self.held = False
            self._t_first = None
        return out


class FaderCC:
    def __init__(self, travel: float, cc: int, channel: int) -> None:
        self.travel, self.cc, self.channel = travel, cc, channel
        self.reset()

    def reset(self) -> None:
        self.value: int | None = None

    def update(self, t: float, pos: float) -> list[MidiEvent]:
        v = int(round(127 * float(np.clip(pos / self.travel, 0.0, 1.0))))
        first, changed = self.value is None, v != self.value
        self.value = v
        if first or not changed:  # the device says nothing until a control moves
            return []
        return [MidiEvent(t, CONTROL_CHANGE, self.channel, self.cc, v)]


class EncoderCC:
    """``hysteresis`` (fraction of a step) stands in for the knob's detents: the count only
    changes once the angle is that far past the midpoint between two counts, so a knob resting
    on a boundary does not chatter."""

    def __init__(
        self,
        counts_per_rev: int,
        start_value: int,
        cc: int,
        channel: int,
        hysteresis: float = 0.25,
    ) -> None:
        self.step = 2 * np.pi / counts_per_rev
        self.start_value, self.cc, self.channel = start_value, cc, channel
        self.hysteresis = hysteresis
        self.reset()

    def reset(self) -> None:
        self.value = self.start_value
        self._count: int | None = None

    def update(self, t: float, angle: float) -> list[MidiEvent]:
        x = angle / self.step
        if self._count is None:
            self._count = int(np.floor(x + 0.5))
            return []
        prev = self._count
        if x > prev + 0.5 + self.hysteresis:
            self._count = int(np.floor(x + 0.5 - self.hysteresis))
        elif x < prev - 0.5 - self.hysteresis:
            self._count = int(np.ceil(x - 0.5 + self.hysteresis))
        if self._count == prev:
            return []
        v = int(np.clip(self.value + (self._count - prev), 0, 127))
        if v == self.value:
            return []
        self.value = v
        return [MidiEvent(t, CONTROL_CHANGE, self.channel, self.cc, v)]


class SimMidiEmitter:
    """Reads the MiniLab joints of a MuJoCo model. Call `step(data)` after every physics step
    (or control tick); events go to `log` and `state`, the same pair `MidiListener` fills."""

    def __init__(self, model, cfg: dict | None = None) -> None:
        cfg = cfg if cfg is not None else ml.load_config()
        k, fd, en = cfg["keys"], cfg["faders"], cfg["encoders"]
        self._src: list[tuple[int, KeyTrigger | FaderCC | EncoderCC]] = []
        for key in ml.keys(cfg):
            trig = KeyTrigger(
                k["first_frac"] * key.travel,
                k["on_frac"] * key.travel,
                k["speed_v1"],
                k["speed_v127"],
                key.note,
                k["channel"],
            )
            self._src.append((self._adr(model, key.joint), trig))
        for i, cc in enumerate(fd["cc"]):
            fader = FaderCC(fd["travel"], cc, fd["channel"])
            self._src.append((self._adr(model, ml.fader_joint(i)), fader))
        for i, cc in enumerate(en["cc"]):
            enc = EncoderCC(
                en["counts_per_rev"], en["start_value"], cc, en["channel"], en["detent_hysteresis"]
            )
            self._src.append((self._adr(model, ml.encoder_joint(i)), enc))
        self.reset()

    @staticmethod
    def _adr(model, joint: str) -> int:
        return int(model.jnt_qposadr[model.joint(joint).id])

    def reset(self) -> None:
        for _, src in self._src:
            src.reset()
        self.log = EventLog()
        self.state = MidiState()

    def step(self, data) -> list[MidiEvent]:
        t = float(data.time)
        new: list[MidiEvent] = []
        for adr, src in self._src:
            new += src.update(t, float(data.qpos[adr]))
        new.sort(key=lambda e: e.t)
        for ev in new:
            self.log.append(ev)
            self.state.update(ev)
        return new
