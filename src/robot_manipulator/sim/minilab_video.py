"""Watch and hear the twin play a song: MP4 of the SO-101 on the MiniLab, with sound.

    uv run minilab-sim video --song jingle_bells --bpm 60 --max-vel 1.0
    uv run minilab-sim video --bpm 120 --max-vel 2.0 --practice 6

The arm runs exactly as in `minilab-sim play` (practice first, then the final performance on the
calibrated twin). Frames come from MuJoCo's offscreen renderer during that final run. The sound
track is synthesised from the MIDI events the simulated keyboard emitted, so what you hear is what
the scorer scored: late notes sound late and a grazed neighbour key sounds too. A strip at the
bottom marks each scheduled note (grey) and each played note (green on time, orange late or early,
red not in the score).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
import wave
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import typer  # noqa: E402
import yaml  # noqa: E402

from robot_manipulator.io.midi import NOTE_OFF, NOTE_ON, MidiEvent  # noqa: E402
from robot_manipulator.sim import minilab as ml  # noqa: E402
from robot_manipulator.sim.minilab_melody import (  # noqa: E402
    MelodyParams,
    MelodyPlayer,
    load_song,
    note_number,
    song_path,
)
from robot_manipulator.sim.minilab_press import REPO, app, make_backend  # noqa: E402

SR = 44100


def synth(events: list[MidiEvent], duration: float, sr: int = SR) -> np.ndarray:
    """A plain plucked-piano-like tone per note (a few harmonics, exponential decay, released
    at note off), loudness from velocity. Mono float32 in [-1, 1]."""
    out = np.zeros(int((duration + 1.5) * sr), dtype=np.float64)
    offs: dict[int, list[float]] = {}
    for e in events:
        if e.kind == NOTE_OFF:
            offs.setdefault(e.number, []).append(e.t)
    for e in events:
        if e.kind != NOTE_ON or e.value == 0:
            continue
        later = [t for t in offs.get(e.number, []) if t > e.t]
        length = min((later[0] if later else e.t + 1.0) - e.t, 2.0) + 0.25
        n = int(length * sr)
        t = np.arange(n) / sr
        f = 440.0 * 2 ** ((e.number - 69) / 12)
        tone = sum(
            a * np.sin(2 * np.pi * f * k * t) for k, a in ((1, 1.0), (2, 0.45), (3, 0.2), (4, 0.1))
        )
        env = np.exp(-t * 3.0) * np.minimum(t / 0.004, 1.0)
        env[t > length - 0.25] *= np.exp(-(t[t > length - 0.25] - (length - 0.25)) * 25)
        i0 = int(e.t * sr)
        seg = out[i0 : i0 + n]
        seg += (e.value / 127.0) * 0.25 * (tone * env)[: len(seg)]
    peak = np.abs(out).max()
    return (out / peak * 0.8 if peak > 0 else out).astype(np.float32)


def write_wav(path: Path, x: np.ndarray, sr: int = SR) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _panel(t: float, sched, played, w: int, h: int, caption: str, window: float = 4.0, names=None):
    """Piano roll under the views: one row per song note, scheduled notes as grey bars, played
    notes as coloured ticks; the white line is now."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (w, h), (24, 24, 28))
    dr = ImageDraw.Draw(img)
    notes = sorted({n for _, n in sched} | {n for _, n, _ in played})
    top, rh, x0 = 30, max(8, (h - 40) // max(len(notes), 1)), 60
    now = x0 + (w - x0) // 4

    def px(tt):
        return int(now + (tt - t) / window * (w - x0))

    for k, n in enumerate(reversed(notes)):
        y = top + k * rh
        label = (names or {}).get(n, f"{_NAMES[n % 12]}{n // 12 - 1}")
        dr.text((8, y), label, fill=(200, 200, 200))
        for tt, m in sched:
            if m == n and x0 - 20 < px(tt) < w:
                dr.rectangle([max(px(tt), x0), y + 1, px(tt) + 18, y + rh - 3], fill=(90, 90, 98))
        for tt, m, col in played:
            if m == n and x0 < px(tt) < w:
                dr.rectangle([px(tt) - 2, y - 1, px(tt) + 2, y + rh - 1], fill=col)
    dr.line([now, top - 4, now, h - 6], fill=(255, 255, 255), width=2)
    dr.text((8, 8), caption, fill=(235, 235, 235))
    dr.text(
        (w - 330, 8),
        "grey: score   green: on time   orange: off   red: wrong key",
        fill=(170, 170, 170),
    )
    return np.asarray(img)


@app.command()
def video(
    song: str = "jingle_bells",
    bpm: float = 60.0,
    practice: int = 6,
    max_vel: float = typer.Option(
        1.0, help="joint speed cap, rad/s (1.0 = validated on the real arm)"
    ),
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
    out: Path | None = None,
) -> None:
    """Render the final practised performance as an MP4 with sound."""
    cfg, sng = ml.load_config(), load_song(song)
    raw = yaml.safe_load(song_path(song).read_text())
    is_remix = "keys" in raw
    player = MelodyPlayer(cfg, sng, bpm, MelodyParams(max_vel=max_vel or None))
    hist = player.practise(practice)
    typer.echo(f"practised {practice} passes: last {hist[-1].summary()}")

    from robot_manipulator.sim.minilab_midi import SimMidiEmitter

    t, q, _ = player.joint_trajectory()
    model = ml.load_scene()
    # video only: a darker table so the white keys and chassis read; physics untouched
    model.mat_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "table")] = (
        0.36,
        0.27,
        0.20,
        1.0,
    )
    vh, ph = int(height * 0.78), height - int(height * 0.78)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width // 2)
    model.vis.global_.offheight = max(model.vis.global_.offheight, vh)
    backend = make_backend(model, player.pp.hz, player.twin)
    emitter = SimMidiEmitter(model, cfg)
    renderer = mujoco.Renderer(model, vh, width // 2)
    ys = [player._key[n]["top"] for n in sng.notes]
    centre = np.mean(ys, axis=0)
    side, over = mujoco.MjvCamera(), mujoco.MjvCamera()
    side.lookat[:] = (centre[0], centre[1], centre[2] + 0.01)
    side.azimuth, side.elevation, side.distance = 270.0, -18.0, 0.36
    over.lookat[:] = (centre[0] - 0.03, centre[1] - 0.03, 0.04)
    over.azimuth, over.elevation, over.distance = 300.0, -42.0, 0.62
    caption = (
        f"{sng.title}: SO-101 twin, {bpm:g} bpm, joint speed cap {max_vel:g} rad/s, "
        f"after {practice} practice passes. "
        + (
            "Alerts = the arm's MIDI; beat and pad = clocked backing track."
            if is_remix
            else "Sound = the MIDI the simulated keyboard emitted."
        )
    )
    names = {note_number(k): s for s, k in raw["keys"].items()} if is_remix else None

    tmp = Path(tempfile.mkdtemp(prefix="minilab_video_"))
    frames_path = tmp / "frames.rgb"
    fh = frames_path.open("wb")
    next_frame = [0.0]
    n_frames = [0]
    sched = list(zip(player.onsets, sng.notes, strict=True))
    tol = player.pp.tol_s
    targets = dict.fromkeys(sng.notes)

    def colour(e: MidiEvent):
        if e.number not in targets:
            return (230, 60, 50)
        near = min((abs(e.t - o) for o, n in sched if n == e.number), default=9.0)
        if near <= tol:
            return (80, 220, 90)
        return (240, 160, 40) if near < 0.25 else (230, 60, 50)

    def hook(m, d):
        emitter.step(d)
        if d.time + 1e-9 >= next_frame[0]:
            views = []
            for cam in (side, over):
                renderer.update_scene(d, cam)
                views.append(renderer.render().copy())
            played = [(e.t, e.number, colour(e)) for e in emitter.log.events if e.kind == NOTE_ON]
            img = np.vstack(
                [np.hstack(views), _panel(d.time, sched, played, width, ph, caption, names=names)]
            )
            fh.write(img.tobytes())
            n_frames[0] += 1
            next_frame[0] += 1.0 / fps

    backend.reset(q[0])
    backend.substep_hook = hook
    for row in q:
        backend.command(row)
    fh.close()
    events = list(emitter.log.events)
    duration = float(backend.data.time)
    backend.close()
    renderer.close()

    wav = tmp / "sound.wav"
    if is_remix:
        from robot_manipulator.sim.minilab_remix import soundtrack

        write_wav(wav, soundtrack(raw, sng, bpm, events, duration, player.pp.lead_in_s))
    else:
        write_wav(wav, synth(events, duration))
    out = out or REPO / "runs" / "minilab_sim" / time.strftime(
        f"video-{song}-{bpm:g}bpm-{max_vel:g}rads-%Y%m%d-%H%M%S.mp4"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            str(frames_path),
            "-i",
            str(wav),
            "-vf",
            "tpad=stop_mode=clone:stop_duration=3",  # hold the last frame while the sound rings out
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-shortest",
            str(out),
        ],
        check=True,
    )
    frames_path.unlink()
    typer.echo(f"{n_frames[0]} frames, {sum(e.kind == NOTE_ON for e in events)} notes -> {out}")
