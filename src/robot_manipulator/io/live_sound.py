"""Play the MiniLab through the speakers while logging the same events for the scorer.

    uv run --no-sync python -m robot_manipulator.io.live_sound                  # GM piano
    uv run --no-sync python -m robot_manipulator.io.live_sound --kit <folder>   # one WAV per key
    uv run --no-sync python -m robot_manipulator.io.live_sound --self-test      # no keyboard needed

Read-only towards the keyboard. Needs the `midi` and `audio` extras and system libfluidsynth.
A kit is a folder of `<note number>-<name>.wav` files (what `minilab-sim remix-kit` writes);
notes with no WAV stay on the piano unless `--kit-only`.

Path of one key press: MIDI arrives on the rtmidi thread -> the note is queued in the mixer ->
the next audio block is computed with it -> the block waits in the output buffer -> DAC. Two of
those are waits set by the block size, so a smaller block means less delay, until the block is no
longer computed in time and the output clicks (an underrun, counted in the summary).
The reported latency runs from MIDI arrival to PortAudio's estimate of when the block reaches the
DAC. It leaves out the keyboard's own scan, USB, and the speaker, so it is a lower bound.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np
import typer

from robot_manipulator.io.audio import read_wav
from robot_manipulator.io.midi import (
    CONTROL_CHANGE,
    NOTE_OFF,
    NOTE_ON,
    EventLog,
    MidiEvent,
    from_mido,
)

SOUNDFONT = Path("/usr/share/sounds/sf2/default-GM.sf2")
SUSTAIN_CC = 64  # the only CC sent to the synth: the knobs would otherwise bend the piano's tone


class FluidPiano:
    """libfluidsynth as a block renderer. Its API is thread-safe, so notes can come from the MIDI
    thread while the audio thread renders."""

    def __init__(self, samplerate: int, soundfont: Path = SOUNDFONT, gain: float = 0.6) -> None:
        lib = ctypes.util.find_library("fluidsynth")
        if lib is None:
            raise RuntimeError("libfluidsynth not found (apt install fluidsynth)")
        fs = self._fs = ctypes.CDLL(lib)
        ptr, i = ctypes.c_void_p, ctypes.c_int
        fs.new_fluid_settings.restype = ptr
        fs.new_fluid_synth.restype, fs.new_fluid_synth.argtypes = ptr, [ptr]
        fs.fluid_settings_setnum.argtypes = [ptr, ctypes.c_char_p, ctypes.c_double]
        fs.fluid_synth_sfload.argtypes = [ptr, ctypes.c_char_p, i]
        fs.fluid_synth_noteon.argtypes = [ptr, i, i, i]
        fs.fluid_synth_noteoff.argtypes = [ptr, i, i]
        fs.fluid_synth_cc.argtypes = [ptr, i, i, i]
        fs.fluid_synth_all_notes_off.argtypes = [ptr, i]
        fs.fluid_synth_write_float.argtypes = [ptr, i, ptr, i, i, ptr, i, i]
        fs.delete_fluid_synth.argtypes = fs.delete_fluid_settings.argtypes = [ptr]
        self._settings = fs.new_fluid_settings()
        fs.fluid_settings_setnum(self._settings, b"synth.sample-rate", float(samplerate))
        fs.fluid_settings_setnum(self._settings, b"synth.gain", gain)
        self._synth = fs.new_fluid_synth(self._settings)
        if fs.fluid_synth_sfload(self._synth, str(soundfont).encode(), 1) < 0:
            self.close()
            raise RuntimeError(f"cannot load soundfont {soundfont}")

    def note_on(self, note: int, velocity: int) -> None:
        self._fs.fluid_synth_noteon(self._synth, 0, note, velocity)

    def note_off(self, note: int) -> None:
        self._fs.fluid_synth_noteoff(self._synth, 0, note)

    def sustain(self, value: int) -> None:
        self._fs.fluid_synth_cc(self._synth, 0, SUSTAIN_CC, value)

    def release_all(self) -> None:
        self.sustain(0)
        self._fs.fluid_synth_all_notes_off(self._synth, -1)

    def render(self, frames: int) -> np.ndarray:
        out = np.zeros((frames, 2), dtype=np.float32)
        p = out.ctypes.data
        self._fs.fluid_synth_write_float(self._synth, frames, p, 0, 2, p, 1, 2)
        return out

    def close(self) -> None:
        if self._synth:
            self._fs.delete_fluid_synth(self._synth)
            self._fs.delete_fluid_settings(self._settings)
            self._synth = None


def load_kit(folder: str | Path, samplerate: int) -> dict[int, np.ndarray]:
    """`<note>-<name>.wav` files -> {note: (n, 2) float32}, resampled to ``samplerate``."""
    kit: dict[int, np.ndarray] = {}
    for path in sorted(Path(folder).glob("*.wav")):
        m = re.match(r"(\d+)(?:-|$)", path.stem)
        if not m or int(m[1]) > 127:
            continue
        note = int(m[1])
        if note in kit:
            raise ValueError(f"two samples for note {note} in {folder}")
        clip = read_wav(path)
        x = clip.samples.astype(np.float32) / 32768.0
        x = np.repeat(x[:, None], 2, axis=1) if x.ndim == 1 else x[:, :2]
        if clip.samplerate != samplerate:  # linear: fine for alert sounds
            n = round(len(x) * samplerate / clip.samplerate)
            at = np.arange(n) * clip.samplerate / samplerate
            x = np.stack([np.interp(at, np.arange(len(x)), x[:, c]) for c in (0, 1)], axis=1)
        kit[note] = x.astype(np.float32)
    if not kit:
        raise ValueError(f"no <note number>-<name>.wav files in {folder}")
    return kit


class LiveMixer:
    """Turns events into audio blocks: a WAV for notes in the kit, the piano for the rest.

    Kit sounds are one-shots: they play to their end whatever the note-off does, and a repeat of
    the same note cuts the earlier one. `handle` runs on the MIDI thread, `render` on the audio
    thread; deque append/popleft are atomic, so neither waits for the other."""

    def __init__(self, piano=None, kit: dict[int, np.ndarray] | None = None) -> None:
        self.piano, self.kit = piano, kit or {}
        self._hits: deque[tuple[int, float] | None] = deque()
        self._voices: dict[int, tuple[int, float]] = {}  # note -> (position, gain)

    def handle(self, ev: MidiEvent) -> bool:
        """Returns True if the event starts a sound."""
        if ev.kind == NOTE_ON:
            if ev.number in self.kit:
                self._hits.append((ev.number, ev.value / 127.0))
                return True
            if self.piano:
                self.piano.note_on(ev.number, ev.value)
                return True
        elif self.piano and ev.kind == NOTE_OFF and ev.number not in self.kit:
            self.piano.note_off(ev.number)
        elif self.piano and ev.kind == CONTROL_CHANGE and ev.number == SUSTAIN_CC:
            self.piano.sustain(ev.value)
        return False

    def release_all(self) -> None:
        self._hits.append(None)
        if self.piano:
            self.piano.release_all()

    def render(self, frames: int) -> np.ndarray:
        out = self.piano.render(frames) if self.piano else np.zeros((frames, 2), np.float32)
        while self._hits:
            hit = self._hits.popleft()
            if hit is None:
                self._voices.clear()
            else:
                self._voices[hit[0]] = (0, hit[1])
        for note, (pos, gain) in list(self._voices.items()):
            chunk = self.kit[note][pos : pos + frames]
            out[: len(chunk)] += gain * chunk
            if pos + frames >= len(self.kit[note]):
                del self._voices[note]
            else:
                self._voices[note] = (pos + frames, gain)
        return np.clip(out, -1.0, 1.0, out=out)


class LiveSession:
    """One playing session: every event goes to the mixer and to the log, on one clock."""

    def __init__(self, mixer: LiveMixer, clock: Callable[[], float] = time.monotonic) -> None:
        self.mixer, self._clock = mixer, clock
        self.t0 = clock()
        self.log = EventLog()
        self.disconnects: list[dict] = []
        self.latencies_s: list[float] = []
        self.underruns = 0
        self._waiting: deque[float] = deque()

    def on_message(self, msg) -> None:
        now = self._clock()
        ev = from_mido(msg, now - self.t0)
        if ev is None:
            return
        if self.mixer.handle(ev):
            self._waiting.append(now)
        self.log.append(ev)

    def audio_block(self, frames: int, dac_delay_s: float) -> np.ndarray:
        """``dac_delay_s``: how long from now until this block is heard."""
        n = len(self._waiting)  # notes queued before the render, so certainly in this block
        out = self.mixer.render(frames)
        heard = self._clock() + dac_delay_s
        self.latencies_s += [heard - self._waiting.popleft() for _ in range(n)]
        return out

    def lost(self) -> None:
        """Unplugged: no note-off will come, so silence what is held. The log keeps only what the
        device really sent; the gap is recorded next to it."""
        self.mixer.release_all()
        self.disconnects.append({"lost_t": self._clock() - self.t0, "back_t": None})

    def back(self) -> None:
        if self.disconnects:
            self.disconnects[-1]["back_t"] = self._clock() - self.t0

    def summary(self) -> dict:
        ms = 1000 * np.array(self.latencies_s)
        return {
            "events": len(self.log.events),
            "notes_sounded": len(ms),
            "latency_ms": {
                "what": "MIDI arrival to PortAudio's DAC estimate; excludes keyboard scan, USB, "
                "speaker",
                "median": float(np.median(ms)),
                "p95": float(np.percentile(ms, 95)),
                "max": float(ms.max()),
            }
            if len(ms)
            else None,
            "underruns": self.underruns,
            "disconnects": self.disconnects,
        }


class PortWatcher:
    """Keeps one MIDI input open across unplug and replug. ALSA does not tell an open port that
    its device went away, so `check` looks at the port list; call it a few times a second."""

    def __init__(self, session: LiveSession, substring: str, list_ports, open_port) -> None:
        self.session, self.substring = session, substring
        self._list, self._open = list_ports, open_port
        self.name: str | None = None
        self._port = None

    def check(self) -> str | None:
        """Returns "open", "lost" or None when nothing changed."""
        names = self._list()
        if self.name is not None:
            if self.name in names:
                return None
            self.close()
            self.session.lost()
            return "lost"
        match = [n for n in names if self.substring.lower() in n.lower()]
        if not match:
            return None
        self._port = self._open(match[0], self.session.on_message)
        self.name = match[0]
        self.session.back()
        return "open"

    def close(self) -> None:
        if self._port is not None:
            self._port.close()
        self._port = self.name = None


def self_test_messages():
    """(delay before, message): a scale at rising velocity, then a held chord."""
    import mido

    for i, note in enumerate((60, 62, 64, 65, 67, 69, 71, 72)):
        yield 0.2, mido.Message("note_on", note=note, velocity=30 + 12 * i)
        yield 0.15, mido.Message("note_off", note=note)
    for note in (60, 64, 67):
        yield 0.0, mido.Message("note_on", note=note, velocity=90)
    yield 1.0, mido.Message("note_off", note=60)
    for note in (64, 67):
        yield 0.0, mido.Message("note_off", note=note)


app = typer.Typer(add_completion=False)


@app.command(help=__doc__)
def main(
    port: str = typer.Option("Minilab3 MIDI", help="substring of the MIDI input port name"),
    kit: Path | None = typer.Option(None, help="folder of <note number>-<name>.wav"),
    kit_only: bool = typer.Option(False, help="notes with no WAV stay silent"),
    soundfont: Path = SOUNDFONT,
    device: str | None = typer.Option(None, help="output device; default: the desktop's own"),
    block: int = typer.Option(128, help="frames per audio block; raise it if the sound clicks"),
    samplerate: int = 48000,
    self_test: bool = typer.Option(False, help="play a built-in scale instead of the keyboard"),
    out: Path | None = None,
) -> None:
    if kit_only and kit is None:
        raise typer.BadParameter("--kit-only needs --kit")
    # PipeWire picks a ~21 ms block unless asked; read when the stream opens.
    os.environ.setdefault("PIPEWIRE_LATENCY", f"{block}/{samplerate}")
    import mido
    import sounddevice as sd

    piano = None if kit_only else FluidPiano(samplerate, soundfont)
    session = LiveSession(LiveMixer(piano, load_kit(kit, samplerate) if kit else None))

    def callback(outdata, frames, t, status):
        session.underruns += bool(status.output_underflow)
        outdata[:] = session.audio_block(frames, t.outputBufferDacTime - t.currentTime)

    stream = sd.OutputStream(
        samplerate=samplerate,
        blocksize=block,
        channels=2,
        dtype="float32",
        latency="low",
        device=device,
        callback=callback,
    )
    watcher = PortWatcher(
        session,
        port,
        mido.get_input_names,
        lambda name, cb: mido.open_input(name, callback=cb),
    )
    stop = threading.Event()
    try:
        with stream:
            typer.echo(f"output latency reported by PortAudio: {1000 * stream.latency:.1f} ms")
            if self_test:
                for delay, msg in self_test_messages():
                    time.sleep(delay)
                    session.on_message(msg)
                time.sleep(1.0)
            else:
                if watcher.check() is None:
                    typer.echo(f"no MIDI input matching {port!r} yet; waiting for it")
                else:
                    typer.echo(f"playing {watcher.name}; Ctrl-C to stop")
                while not stop.wait(0.25):
                    if (change := watcher.check()) is not None:
                        typer.echo(f"MIDI port {change}")
    except KeyboardInterrupt:
        pass
    finally:
        watcher.close()
        if piano:
            piano.close()
        out = out or Path("runs") / "minilab_live" / time.strftime("%Y%m%d-%H%M%S")
        session.log.save(out / "events.jsonl")
        info = {"block": block, "samplerate": samplerate, "self_test": self_test}
        info |= session.summary()
        (out / "summary.json").write_text(json.dumps(info, indent=2))
        typer.echo(json.dumps(info, indent=2))
        typer.echo(f"-> {out}")


if __name__ == "__main__":
    app()
