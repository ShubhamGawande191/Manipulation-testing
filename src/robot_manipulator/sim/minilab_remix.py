"""Remix songs: every MiniLab key triggers a sound, a backing track fills in the rest.

    uv run minilab-sim remix --song oncall             # practise, play, write a mixed .wav
    uv run minilab-sim remix-layout --song oncall      # which key should trigger which sound
    uv run minilab-sim remix-kit --song oncall         # one .wav per key, for any sampler

One finger capped at 1 rad/s plays two or three notes a second at best, so it cannot carry a dense
track note by note. It can trigger one, the way a finger drummer does. The arm's own MIDI decides
when each sound starts, so its timing errors and wrong keys stay audible; the backing track runs on
the clock and is labelled as such.

All sounds are synthesised here and imitate kinds of alert (pager, knock, chime, ringing call).
They are not recordings of any product's sounds. To use your own, put `<sound>.wav` files in a
folder and pass `--samples`.
"""

from __future__ import annotations

import itertools
import json
import re
import time
import wave
from pathlib import Path

import numpy as np
import typer
import yaml

from robot_manipulator.io.midi import NOTE_ON, MidiEvent
from robot_manipulator.sim import minilab as ml
from robot_manipulator.sim.minilab_melody import (
    MelodyParams,
    MelodyPlayer,
    _line,
    load_song,
    note_number,
    save_mid,
    song_path,
)
from robot_manipulator.sim.minilab_press import REPO, app

SR = 44100


def load_remix(name: str) -> dict:
    """The song file as written (``keys``, ``bpm``, ``notes`` as sound names)."""
    raw = yaml.safe_load(song_path(name).read_text())
    if "keys" not in raw:
        raise ValueError(f"{name} has no `keys`: it is a melody, not a remix")
    return raw


# --- sounds (mono float64, peak about 1)
def _hz(note: float) -> float:
    return 440.0 * 2 ** ((note - 69) / 12)


def _t(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * SR)) / SR


def _bell(note: float, seconds: float, decay: float = 6.0) -> np.ndarray:
    t, f = _t(seconds), _hz(note)
    x = np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * 2.76 * f * t) * np.exp(-9 * t)
    return x * np.exp(-decay * t) * np.minimum(t / 0.002, 1)


def _saw(note: float, seconds: float, partials: int = 12) -> np.ndarray:
    t, f = _t(seconds), _hz(note)
    ks = [k for k in range(1, partials + 1) if k * f < 0.45 * SR]
    return sum(np.sin(2 * np.pi * k * f * t) / k for k in ks) * 0.6


def _place(parts: list[tuple[float, np.ndarray]]) -> np.ndarray:
    out = np.zeros(max(int(t * SR) + len(x) for t, x in parts))
    for t, x in parts:
        i = int(t * SR)
        out[i : i + len(x)] += x
    return out


def _fade(x: np.ndarray, seconds: float = 0.01) -> np.ndarray:
    n = min(int(seconds * SR), len(x))
    x = x.copy()
    x[len(x) - n :] *= np.linspace(1, 0, n)
    return x


def synth_kit(bpm: float) -> dict[str, np.ndarray]:
    """Sound name -> one-shot. A minor throughout, so any overlap still fits the backing."""
    beat = 60.0 / bpm
    rng = np.random.default_rng(0)

    def beep(note: float, seconds: float) -> np.ndarray:
        return _fade(np.tanh(3 * np.sin(2 * np.pi * _hz(note) * _t(seconds))) * 0.7, 0.004)

    def tap(f: float) -> np.ndarray:
        t = _t(0.09)
        body = np.sin(2 * np.pi * f * t) + 0.6 * np.sin(2 * np.pi * 1.62 * f * t)
        return (body + 0.5 * rng.standard_normal(len(t)) * np.exp(-300 * t)) * np.exp(-55 * t)

    ring = [(k * beat / 4, _bell(n, 0.5, 7)) for k, n in enumerate((76, 81, 84, 81, 79, 76))]
    t = _t(0.55)
    horn = sum(_saw(n, 0.55) for n in (57, 60, 64, 69)) * np.minimum(t / 0.01, 1)
    t = _t(3.0)
    chord = sum(_saw(n, 3.0, 5) for n in (60, 64, 67, 72)) * np.exp(-1.2 * t)
    kit = {
        "pager": _place([(0.0, beep(81, 0.055)), (0.085, beep(88, 0.055))]),
        "knock": _place([(0.0, tap(420)), (0.10, tap(420)), (0.20, tap(560))]),
        "chat": _place([(0.0, _bell(76, 0.4, 9)), (0.09, _bell(81, 0.6, 7))]),
        "mail": _place([(0.08 * k, _bell(n, 0.8, 5)) for k, n in enumerate((69, 72, 76, 81))]),
        "call": _place(ring),
        "horn": _fade(horn, 0.08),
        "resolve": _fade(_place([(0.0, chord), (0.0, _bell(84, 2.5, 2))]), 0.2),
    }
    # A square wave at the same peak is about four times louder than a bell: turn the pager down.
    gain = {"pager": 0.4}
    return {k: gain.get(k, 1.0) * x / np.abs(x).max() for k, x in kit.items()}


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SR or w.getsampwidth() != 2:
            raise ValueError(f"{path.name}: need 16-bit {SR} Hz")
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768
        return x.reshape(-1, w.getnchannels()).mean(axis=1)


def kit_for(raw: dict, bpm: float, samples: Path | None = None) -> dict[int, np.ndarray]:
    """Key note number -> sound. ``samples``: a folder of `<sound>.wav` that override ours."""
    kit = synth_kit(bpm)
    if samples:
        kit |= {p.stem: read_wav(p) for p in sorted(samples.glob("*.wav"))}
    missing = sorted(set(raw["keys"]) - set(kit))
    if missing:
        raise ValueError(f"no sound for {missing}")
    return {note_number(key): kit[sound] for sound, key in raw["keys"].items()}


def backing(bpm: float, beats: float, drop_beat: float) -> np.ndarray:
    """Pad and hats from the start, kick, clap and bass from ``drop_beat`` on."""
    beat, rng = 60.0 / bpm, np.random.default_rng(1)
    t = _t(0.28)
    kick = np.sin(2 * np.pi * (48 * t + 7 * (1 - np.exp(-28 * t)))) * np.exp(-11 * t)
    t = _t(0.05)
    hat = np.diff(rng.standard_normal(len(t)), prepend=0) * np.exp(-90 * t)
    t = _t(0.16)
    clap = np.diff(rng.standard_normal(len(t)), prepend=0) * np.exp(-26 * t)
    chords = ((45, (57, 60, 64)), (41, (53, 57, 60)), (48, (55, 60, 64)), (43, (55, 59, 62)))
    parts = []
    for bar in range(int(np.ceil(beats / 4))):
        root, triad = chords[bar % 4]
        t0, dur = 4 * bar * beat, 4 * beat
        x = _t(dur)
        env = np.minimum(x / 0.3, 1) * np.minimum((dur - x) / 0.3, 1)
        parts.append((t0, 0.06 * env * sum(_saw(n, dur, 4) for n in triad)))
        for k in range(8):
            b = 4 * bar + k / 2
            if b >= beats:
                break
            if k % 2:
                parts.append((b * beat, 0.06 * hat))
            if b >= drop_beat:
                if k % 2 == 0:
                    parts.append((b * beat, 0.8 * kick))
                if k in (2, 6):
                    parts.append((b * beat, 0.16 * clap))
                if k % 2:
                    parts.append((b * beat, 0.22 * _fade(_saw(root - 12, beat * 0.45, 6), 0.03)))
    return _place(parts)


def mix(
    events: list[MidiEvent],
    kit: dict[int, np.ndarray],
    duration: float,
    bed: np.ndarray | None = None,
    bed_start_s: float = 0.0,
) -> np.ndarray:
    """Sounds at the times the keyboard reported them, over the backing. A key without a sound is
    silent. Velocity counts for little: the arm does not control it."""
    parts = [(0.0, np.zeros(int((duration + 1.0) * SR)))]
    if bed is not None:
        parts.append((bed_start_s, bed))
    for e in events:
        if e.kind == NOTE_ON and e.value and e.number in kit:
            parts.append((e.t, (0.35 + 0.2 * e.value / 127) * kit[e.number]))
    x = np.tanh(1.2 * _place(parts))
    peak = np.abs(x).max()
    return (0.85 * x / peak if peak else x).astype(np.float32)


def soundtrack(raw: dict, song, bpm: float, events, duration: float, lead_in_s: float):
    """The full mix for a played remix: the arm's sounds over the clocked backing."""
    bed = backing(bpm, sum(song.beats), raw.get("drop_beat", 0))
    return mix(events, kit_for(raw, bpm), duration, bed, lead_in_s)


def audible_extras(events: list[MidiEvent], matched: int, mapped: set[int]) -> int:
    """Notes beyond the matched ones that would be heard, that is, on keys with a sound."""
    return sum(e.kind == NOTE_ON and e.number in mapped for e in events) - matched


# --- which key gets which sound
def gap_matrix(cfg: dict, notes: list[int], pp: MelodyParams) -> np.ndarray:
    """Shortest time (s) between two onsets, for every ordered pair of keys."""
    from robot_manipulator.sim.minilab_melody import Song

    p = MelodyPlayer(cfg, Song("", tuple(notes), (1.0,) * len(notes)), 60, pp)
    press = pp.plunge_s + pp.min_hold_s + pp.rise_s
    return np.array(
        [
            [press + (p.slide_time(a, b) + pp.settle_s if a != b else 0) for b in notes]
            for a in notes
        ]
    )


def best_layout(raw: dict, gaps: np.ndarray, notes: list[int], bpm: float, step: int = 1) -> dict:
    """Try every order of the sounds on every ``step``-th key of ``notes``; keep the one with the
    least time shortage, then the least travel."""
    sounds = list(raw["keys"])
    seq = [(sounds.index(s), float(b) * 60 / bpm) for s, b in raw["notes"]]
    a = np.array([s for s, _ in seq[:-1]])
    b = np.array([s for s, _ in seq[1:]])
    have = np.array([d for _, d in seq[:-1]])
    best = None
    for start in range(len(notes) - step * (len(sounds) - 1)):
        slots = start + step * np.arange(len(sounds))
        for perm in itertools.permutations(slots):
            where = np.array(perm)
            need = gaps[where[a], where[b]]
            short = np.maximum(need - have, 0)
            cost = (round(float(short.sum()), 4), float(need.sum()))
            if best is None or cost < best[0]:
                best = (cost, where, int((short > 0).sum()))
    (short_s, _), where, n = best
    return {
        "keys": {s: notes[i] for s, i in zip(sounds, where, strict=True)},
        "short_s": short_s,
        "short_transitions": n,
    }


_WHITE = {0: "C", 2: "D", 4: "E", 5: "F", 7: "G", 9: "A", 11: "B"}


def white_name(note: int) -> str:
    return f"{_WHITE[note % 12]}{note // 12 - 1}"


@app.command("remix-layout")
def remix_layout(song: str = "oncall", bpm: float = 0.0, max_vel: float = 1.0) -> None:
    """Best key for each sound at this tempo. Neighbouring keys: leaving silent keys between the
    sounds costs more in travel than it hides (tracks/minilab/issues/002)."""
    raw, cfg = load_remix(song), ml.load_config()
    bpm = bpm or raw["bpm"]
    notes = [k.note for k in ml.keys(cfg) if not k.black]
    gaps = gap_matrix(cfg, notes, MelodyParams(max_vel=max_vel or None))
    r = best_layout(raw, gaps, notes, bpm)
    keys = ", ".join(f"{s}: {white_name(n)}" for s, n in r["keys"].items())
    typer.echo(
        f"keys: {{{keys}}}\n{r['short_transitions']} transitions short of time, "
        f"{1000 * r['short_s']:.0f} ms in all"
    )


def _write(path: Path, x: np.ndarray) -> None:
    from robot_manipulator.sim.minilab_video import write_wav

    path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(path, x, SR)


@app.command("remix-kit")
def remix_kit(song: str = "oncall", out: Path = REPO / "runs" / "minilab_sim" / "kit") -> None:
    """Write `<note number>-<sound>.wav` per key, to load in a sampler for the real keyboard."""
    raw = load_remix(song)
    kit = kit_for(raw, raw["bpm"])
    for sound, key in raw["keys"].items():
        _write(out / f"{note_number(key)}-{sound}.wav", 0.8 * kit[note_number(key)])
    typer.echo(f"{len(kit)} sounds -> {out}")


@app.command()
def remix(
    song: str = "oncall",
    bpm: float = typer.Option(0.0, help="0 = the song's own tempo"),
    practice: int = 6,
    max_vel: float = 1.0,
    samples: Path | None = typer.Option(None, help="folder of <sound>.wav to use instead"),
    out: Path | None = None,
) -> None:
    """Practise a remix on the twin and write the mixed track, driven by the arm's MIDI."""
    raw, cfg, sng = load_remix(song), ml.load_config(), load_song(song)
    bpm = bpm or raw["bpm"]
    player = MelodyPlayer(cfg, sng, bpm, MelodyParams(max_vel=max_vel or None))
    last = player.practise(practice)[-1]
    kit = kit_for(raw, bpm, samples)
    summary = last.summary()
    summary["audible_extra"] = audible_extras(last.events, summary["played"], set(kit))
    typer.echo(_line("final", summary) + f", audible extra {summary['audible_extra']}")
    out = out or REPO / "runs" / "minilab_sim" / time.strftime(f"remix-{song}-%Y%m%d-%H%M%S")
    bed = backing(bpm, sum(sng.beats), raw.get("drop_beat", 0))
    _write(out / "mix.wav", mix(last.events, kit, last.duration_s, bed, player.pp.lead_in_s))
    _write(out / "arm_only.wav", mix(last.events, kit, last.duration_s))
    save_mid(last.events, out / "performance.mid", bpm)
    (out / "summary.json").write_text(
        json.dumps({"song": song, "bpm": bpm, "max_vel": max_vel, **summary}, indent=2)
    )
    typer.echo(f"-> {out}")


# --- let Gemini compose, under the arm's limits
def check_arrangement(raw: dict, notes: list, beats: float) -> list[str]:
    """What is wrong with a proposed ``notes`` list, in words a composer can act on."""
    faults = []
    unknown = sorted({str(s) for s, _ in notes} - set(raw["keys"]))
    if unknown:
        faults.append(f"unknown sounds: {', '.join(unknown)}")
    if any(b <= 0 or (2 * b) % 1 for _, b in notes):
        faults.append("every length must be a positive multiple of 0.5 beats")
    total = sum(b for _, b in notes)
    if total != beats:
        faults.append(f"lengths add up to {total:g} beats, need exactly {beats:g}")
    return faults


def slow_moves(raw: dict, notes: list, bpm: float, max_vel: float) -> tuple[dict, list[str]]:
    """Best layout for the arrangement, and the moves it still leaves too little time for."""
    cfg = ml.load_config()
    white = [k.note for k in ml.keys(cfg) if not k.black]
    gaps = gap_matrix(cfg, white, MelodyParams(max_vel=max_vel))
    keys = best_layout({**raw, "notes": notes}, gaps, white, bpm)["keys"]
    at = {s: white.index(n) for s, n in keys.items()}
    slow = []
    for i, ((a, b), (c, _)) in enumerate(itertools.pairwise(notes)):
        need = gaps[at[a], at[c]] * bpm / 60
        if need > b:
            slow.append(f"note {i} {a} ({b:g} beats) then {c}: the move needs {need:.2f} beats")
    return {s: white_name(n) for s, n in keys.items()}, slow


PROMPT = """You compose for one robot finger on a small keyboard. Each key triggers one sound:
pager (urgent double beep), knock (wooden triple tap), chat (two-note chime), mail (rising chime),
call (ringing phrase, one and a half beats long), horn (brass stab), resolve (long final chord).
A backing track with pads and hats runs all the time; kick, clap and bass enter at beat {drop:g}.

Write a funny, danceable track about an on-call engineer whose day falls apart and is resolved.
Hard rules: {bpm:g} bpm; lengths are multiples of 0.5 beats and add up to exactly {beats:g} beats
(each length is the time until the next sound). The finger is slow: 0.5 beats is enough only to
repeat the same sound, 1 beat only to reach a sound on a nearby key, so keep to small groups of
sounds that follow each other. Build tension before the drop, repeat a hook after it, and end on
resolve.{feedback}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"sound": {"type": "string"}, "beats": {"type": "number"}},
                "required": ["sound", "beats"],
            },
        },
    },
    "required": ["title", "notes"],
}


class NotJson(ValueError):
    """The model answered, but not with JSON; the message is its raw text."""


def reply_json(reply: dict) -> dict:
    """The JSON in a reply: every text part except thoughts, with or without a code fence."""
    parts = ((reply.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise NotJson(json.dumps(reply)[:4000]) from e


def ask_gemini(prompt: str, model: str) -> dict:
    """One structured request. The key comes from GEMINI_API_KEY, or from a proxy that adds it."""
    import os
    import urllib.error
    import urllib.request

    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": SCHEMA}},
            "thinkingConfig": {"thinkingLevel": "low"},  # the default can take minutes
        },
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        json.dumps(body).encode(),
        {
            "Content-Type": "application/json",
            "x-goog-api-key": os.environ.get("GEMINI_API_KEY", "set-by-proxy"),
        },
    )
    for wait in (2, 5, 10, None):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                raw = r.read().decode(errors="replace")
            reply = json.loads(raw)
            break
        except json.JSONDecodeError as e:  # the HTTP body itself is broken: not the model's doing
            if wait is None:
                raise RuntimeError(f"Gemini {model}: body is not JSON: {raw[:600]!r}") from e
            time.sleep(wait)
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")
            # The free tier allows 5 requests a minute and 20 a day; the reply says when to retry.
            asked = re.search(r'"retryDelay": "(\d+)', text)
            delay = int(asked[1]) + 1 if asked else wait
            if wait is None or e.code not in (429, 500, 503) or delay > 90:
                raise RuntimeError(f"Gemini {model}: {e.code} {text[:600]}") from e
            time.sleep(delay)
    return reply_json(reply)


def compose(raw: dict, bpm: float, beats: float, max_vel: float, tries: int, ask) -> dict:
    """Ask, check, send the faults back. Returns the last proposal with every try's faults."""
    log, feedback = [], ""
    for _ in range(tries):
        got = ask(
            PROMPT.format(bpm=bpm, beats=beats, drop=raw.get("drop_beat", 0), feedback=feedback)
        )
        notes = [[n["sound"], float(n["beats"])] for n in got["notes"]]
        faults, keys = check_arrangement(raw, notes, beats), raw["keys"]
        if not faults:
            keys, faults = slow_moves(raw, notes, bpm, max_vel)
        log.append(faults)
        if not faults:
            break
        feedback = (
            f"\n\nYour last attempt: {json.dumps(notes)}\nFix these faults and keep the rest:\n- "
            + "\n- ".join(faults[:20])
        )
    song = {**raw, "title": got["title"], "bpm": bpm, "keys": keys, "notes": notes}
    return {"song": song, "faults_per_try": log}


@app.command("remix-compose")
def remix_compose(
    song: str = typer.Option("oncall", help="takes the sounds and the drop from this song"),
    bpm: float = 120.0,
    beats: float = 64.0,
    max_vel: float = 1.0,
    tries: int = 4,
    model: str = "gemini-4-helium",
    out: Path | None = None,
) -> None:
    """Gemini writes an arrangement; faults against the arm's limits go back to it."""
    got = compose(
        load_remix(song), bpm, beats, max_vel, tries, lambda prompt: ask_gemini(prompt, model)
    )
    for i, faults in enumerate(got["faults_per_try"]):
        typer.echo(f"try {i + 1}: {len(faults)} faults" + "".join(f"\n  {f}" for f in faults[:5]))
    out = out or REPO / "runs" / "minilab_sim" / time.strftime("gemini-%Y%m%d-%H%M%S.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump({**got["song"], "composer": model}, sort_keys=False))
    typer.echo(f"{got['song']['title']} -> {out}\nplay it: minilab-sim remix --song {out}")
