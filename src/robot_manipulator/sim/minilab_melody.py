"""Play a melody on the MiniLab twin, on the beat, and practise it from MIDI feedback.

    uv run minilab-sim play --song jingle_bells --bpm 120 --practice 6 --mid runs/jingle.mid
    uv run minilab-sim tempo-sweep --song jingle_bells

The arm does not press-and-wait as in `minilab_press`. The whole song is one timed fingertip
trajectory: hover just above the keys, plunge, hold, rise, slide to the next key. It is built
from keyframes in the keyboard plane (min-jerk between them) and turned into joint commands by
IK at the control rate (radians, CMD order, through `SimBackend`, the calibrated twin).

The soft servos lag and stop short, so a note sounds later than its plunge is commanded, by an
amount that depends on the key and on what the arm was doing just before. Practice fixes that
the way a player would: play the song, read each note's onset error from MIDI
(`eval.scorer.match_melody`), start that note's plunge earlier or later next time, and press
deeper where a note did not sound. This is iterative learning control on two numbers per note
(lead time, overpress); it uses only MIDI, so it runs unchanged on the real keyboard.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import typer
import yaml

from robot_manipulator.eval.scorer import Melody, ScoreResult, match_melody, score
from robot_manipulator.io.midi import NOTE_OFF, NOTE_ON, MidiEvent
from robot_manipulator.sim import minilab as ml
from robot_manipulator.sim.minilab_press import (
    REPO,
    aligned_roll,
    app,
    make_backend,
    make_ik,
    perturb_pose,
)

SONGS = REPO / "config" / "songs"
_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note_number(name: str) -> int:
    """'E4' -> 64, 'F#3' -> 54, 'Bb4' -> 70 (C4 = 60)."""
    letter, rest = name[0].upper(), name[1:]
    shift = 0
    while rest and rest[0] in "#b":
        shift += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return 12 * (int(rest) + 1) + _SEMITONE[letter] + shift


@dataclass(frozen=True)
class Song:
    title: str
    notes: tuple[int, ...]
    beats: tuple[float, ...]  # length of each note in quarter-note beats

    def schedule(self, bpm: float, lead_in_s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """(onset time, time to the next onset) per note, in seconds."""
        dur = np.asarray(self.beats) * 60.0 / bpm
        return lead_in_s + np.r_[0.0, np.cumsum(dur)[:-1]], dur


def song_path(name: str) -> Path:
    return Path(name) if name.endswith(".yaml") else SONGS / f"{name}.yaml"


def load_song(name: str) -> Song:
    raw = yaml.safe_load(song_path(name).read_text())
    keys = raw.get("keys", {})  # a remix names sounds; `keys` says which key triggers each
    return Song(
        raw["title"],
        tuple(note_number(keys.get(n, n)) for n, _ in raw["notes"]),
        tuple(float(b) for _, b in raw["notes"]),
    )


@dataclass
class MelodyParams:
    hover_m: float = 0.004  # fingertip height above the key tops between notes
    plunge_s: float = 0.05  # commanded time from hover to full depth
    rise_s: float = 0.03  # was 0.05; 2026-12-15 notebook: more notes on time at 120 bpm
    overpress_m: float = 0.004  # commanded depth past bottom-out, first guess
    lead_s: float = 0.10  # plunge starts this long before the note should sound, first guess
    gate: float = 0.5  # held fraction of the time to the next note
    min_hold_s: float = 0.02
    max_hold_s: float = 0.30
    lead_in_s: float = 1.0
    tail_s: float = 0.5
    finger_offset_m: float = 0.005  # as in `minilab_press.PressParams`
    margin: float = 0.05  # rad kept from the joint limits
    hz: float = 50.0
    settle_s: float = 0.02  # be over the next key this long before its plunge starts (was 0.04)
    # Joint speed cap on the commands, rad/s (None = none). The real arm has only been run, and
    # the twin only checked, up to 1.0 rad/s; the harness clips to its `--max-vel` in any case.
    max_vel: float | None = 1.0
    # practice
    lead_gain: float = 0.7  # fraction of the onset error taken out per pass
    overpress_step_m: float = 0.0015  # added where a note did not sound
    overpress_max_m: float = 0.012
    shift_missed: float = 0.4  # sideways correction when the neighbour sounded instead,
    shift_both: float = 0.15  # or as well: this fraction of the distance between the two keys
    shift_max_m: float = 0.012
    neighbour_window_s: float = 0.12
    graze_window_s: float = 0.06  # a song neighbour sounding this close to the press is a graze
    slide_vel: float = 3.0  # rad/s assumed for slide timing when there is no speed cap
    tol_s: float = 0.03  # "on time" for scoring


def _min_jerk(s: np.ndarray | float) -> np.ndarray | float:
    s = np.clip(s, 0.0, 1.0)
    return s**3 * (10 - 15 * s + 6 * s**2)


@dataclass
class Performance:
    events: list[MidiEvent]
    result: ScoreResult
    errors_s: list[float | None]  # per scheduled note: played - scheduled; None = missed
    peak_joint_speed: float  # rad/s, of the commanded trajectory
    peak_tip_speed: float  # m/s, of the commanded fingertip
    duration_s: float

    def summary(self) -> dict:
        hit = np.array([e for e in self.errors_s if e is not None])
        r = self.result
        return {
            "notes": len(self.errors_s),
            "played": r.notes_matched,
            "on_time": None if r.notes_on_time is None else int(r.notes_on_time),
            "extra": r.extra_notes,
            "f1": r.key_press_f1,
            "timing_mae_ms": None if r.timing_mae_s is None else 1000 * r.timing_mae_s,
            "timing_max_ms": None if r.timing_max_s is None else 1000 * r.timing_max_s,
            "timing_bias_ms": float(1000 * hit.mean()) if len(hit) else None,
            "timing_sd_ms": float(1000 * hit.std()) if len(hit) else None,
            "peak_joint_speed_rad_s": self.peak_joint_speed,
            "peak_tip_speed_m_s": self.peak_tip_speed,
        }


class MelodyPlayer:
    """One song at one tempo. `leads` and `overs` (per note) are what practice adjusts."""

    def __init__(
        self, cfg: dict, song: Song, bpm: float, pp: MelodyParams | None = None, twin: bool = True
    ) -> None:
        self.cfg, self.song, self.bpm = cfg, song, bpm
        self.pp = pp or MelodyParams()
        self.twin = twin
        self.onsets, self.durs = song.schedule(bpm, self.pp.lead_in_s)
        self.leads = np.full(len(song.notes), self.pp.lead_s)
        self.overs = np.full(len(song.notes), self.pp.overpress_m)
        self.shifts = np.zeros(len(song.notes))  # sideways aim correction, m towards high notes
        self.ik = make_ik()
        self.ik.polish_iters = 6
        keys = {k.note: k for k in ml.keys(cfg)}
        self._keys_y = {k.note: k.y for k in ml.keys(cfg)}
        missing = sorted(set(song.notes) - set(keys))
        if missing:
            raise ValueError(f"notes not on this keyboard: {missing}")
        psi = np.radians(cfg["pose"]["yaw_deg"]) - np.pi
        side = np.array([-np.sin(psi), np.cos(psi), 0.0])
        self._up_keys = -side  # keyboard +y (towards the high notes) in the base frame
        self._key: dict[int, dict] = {}
        for note in sorted(set(song.notes)):
            key = keys[note]
            top = ml.key_press_point(cfg, key, 0.0) - self.pp.finger_offset_m * side
            q = self.ik.solve(top + [0, 0, self.pp.hover_m], np.pi / 2, margin=self.pp.margin)
            roll = None if q is None else aligned_roll(self.ik, q, psi)
            if roll is None:
                raise ValueError(f"note {note} cannot be pressed straight down at this pose")
            stroke = float(top[2] - ml.key_press_point(cfg, key, 1.0)[2])
            q = self.ik.solve(top + [0, 0, self.pp.hover_m], np.pi / 2, roll=roll)
            self._key[note] = {"top": top, "roll": roll, "stroke": stroke, "y": key.y, "q": q}

    # --- trajectory
    def _pose(self, i: int, below_top: float) -> np.ndarray:
        """Aim point [x, y, z, roll] for scheduled note ``i``, ``below_top`` under its key top."""
        k = self._key[self.song.notes[i]]
        return np.r_[k["top"] - [0.0, 0.0, below_top] + self.shifts[i] * self._up_keys, k["roll"]]

    def slide_time(self, a: int, b: int) -> float:
        """Time to budget for moving between two keys' hover poses at the joint speed cap."""
        dq = np.abs(self._key[a]["q"][:5] - self._key[b]["q"][:5]).max()
        return 1.2 * dq / (self.pp.max_vel or self.pp.slide_vel) + 0.04

    def keyframes(self) -> list[tuple[float, np.ndarray]]:
        """(time, [x, y, z, roll]) of the fingertip aim point; min-jerk between neighbours.

        Per note: plunge, hold, rise; then slide to the next key straight away and wait there.
        The hold gives way first when time is short: a slide that has not finished when the
        plunge starts lands on the wrong key."""
        pp, notes = self.pp, self.song.notes
        hover = -pp.hover_m
        kf: list[tuple[float, np.ndarray]] = [(0.0, self._pose(0, hover))]
        self.squeezed = 0  # transitions with less time than rise + slide + settle needs

        def add(t: float, pose: np.ndarray) -> float:
            t = max(t, kf[-1][0] + 1.0 / pp.hz)  # never two keyframes inside one control tick
            kf.append((t, pose))
            return t

        for i, note in enumerate(notes):
            depth = self._key[note]["stroke"] + self.overs[i]
            start = add(self.onsets[i] - self.leads[i], self._pose(i, hover))
            down = add(start + pp.plunge_s, self._pose(i, depth))
            hold = float(
                np.clip(pp.gate * self.durs[i] - pp.plunge_s, pp.min_hold_s, pp.max_hold_s)
            )
            slide = 0.0
            if i + 1 < len(notes):
                if notes[i + 1] != note:
                    slide = self.slide_time(note, notes[i + 1]) + pp.settle_s
                latest = self.onsets[i + 1] - self.leads[i + 1] - pp.rise_s - slide
                if latest - down < pp.min_hold_s:
                    self.squeezed += 1
                hold = float(np.clip(latest - down, pp.min_hold_s, hold))
            up = add(down + hold, self._pose(i, depth))
            risen = add(up + pp.rise_s, self._pose(i, hover))
            if slide:
                add(risen + slide - pp.settle_s, self._pose(i + 1, hover))
        return kf

    def sample(self, kf: list[tuple[float, np.ndarray]], t: np.ndarray) -> np.ndarray:
        times = np.array([k[0] for k in kf])
        poses = np.array([k[1] for k in kf])
        i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(kf) - 2)
        s = _min_jerk((t - times[i]) / (times[i + 1] - times[i]))
        return poses[i] + (poses[i + 1] - poses[i]) * s[:, None]

    def joint_trajectory(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(times, joint commands (n, 6), fingertip aim path (n, 3)) at the control rate."""
        kf = self.keyframes()
        t = np.arange(0.0, kf[-1][0] + self.pp.tail_s, 1.0 / self.pp.hz)
        path = self.sample(kf, t)
        q = self.ik.solve(path[0, :3], np.pi / 2, roll=path[0, 3], margin=self.pp.margin)
        if q is None:
            raise ValueError("start pose out of reach")
        out = np.empty((len(t), 6))
        for n, row in enumerate(path):
            q = q.copy()
            q[4] = row[3]
            q = self.ik.polish(q, np.r_[row[:3], np.pi / 2])
            if not self.ik.within_limits(q, 0.0):
                raise ValueError(f"joint limit at t={t[n]:.2f} s")
            out[n] = q
        if self.pp.max_vel is not None:  # what the harness safety layer does to fast commands
            step = self.pp.max_vel / self.pp.hz
            for n in range(1, len(out)):
                out[n] = out[n - 1] + np.clip(out[n] - out[n - 1], -step, step)
        return t, out, path[:, :3]

    # --- playing
    def play(self, true_cfg: dict | None = None) -> Performance:
        from robot_manipulator.sim.minilab_midi import SimMidiEmitter

        true_cfg = true_cfg or self.cfg
        t, q, path = self.joint_trajectory()
        same = (
            true_cfg is self.cfg
            and ml.OUT.exists()
            and ml.scene_xml(true_cfg) == ml.OUT.read_text()
        )
        model = ml.load_scene(None if same else true_cfg)
        backend = make_backend(model, self.pp.hz, self.twin)
        emitter = SimMidiEmitter(model, true_cfg)
        backend.reset(q[0])
        backend.substep_hook = lambda _m, d: emitter.step(d)
        for row in q:
            backend.command(row)
        events = list(emitter.log.events)
        end = float(backend.data.time)
        backend.close()
        task = Melody(self.song.notes, tuple(self.onsets), tol_s=self.pp.tol_s)
        dq = np.abs(np.diff(q[:, :5], axis=0)).max() * self.pp.hz if len(q) > 1 else 0.0
        dp = np.linalg.norm(np.diff(path, axis=0), axis=1).max() * self.pp.hz if len(q) > 1 else 0.0
        return Performance(
            events,
            score(task, events, t_end=end),
            match_melody(task, events),
            float(dq),
            float(dp),
            end,
        )

    def learn(self, perf: Performance) -> None:
        """One practice step, from MIDI alone: move each plunge by its onset error, aim away
        from a neighbouring key that sounded, press deeper where nothing sounded."""
        pp = self.pp
        ons = [e for e in perf.events if e.kind == NOTE_ON]
        for i, err in enumerate(perf.errors_s):
            note = self.song.notes[i]
            when = self.onsets[i] + (err or 0.0)
            around = self.song.notes[max(i - 1, 0) : i + 2]  # these may sound nearby anyway
            wrong = [
                e.number
                for e in ons
                if e.number != note
                and abs(e.number - note) <= 2
                and abs(e.t - when)
                <= (pp.graze_window_s if e.number in around else pp.neighbour_window_s)
            ]
            if wrong:
                gain = pp.shift_missed if err is None else pp.shift_both
                away = self._key[note]["y"] - self._keys_y[wrong[0]]
                self.shifts[i] = np.clip(
                    self.shifts[i] + gain * away, -pp.shift_max_m, pp.shift_max_m
                )
            elif err is None:
                self.overs[i] = min(self.overs[i] + pp.overpress_step_m, pp.overpress_max_m)
            if err is not None:
                self.leads[i] += pp.lead_gain * err
        self.leads = np.clip(self.leads, 0.02, 0.3)

    def practise(self, passes: int, true_cfg: dict | None = None) -> list[Performance]:
        """Play, learn, repeat. Returns every pass plus a final one with the learned settings.
        ``true_cfg``: practise on a keyboard placed differently from where the plan thinks it is
        (the real case: the arm only knows the measured pose; MIDI tells it what it hit)."""
        history = []
        for _ in range(passes):
            perf = self.play(true_cfg)
            history.append(perf)
            self.learn(perf)
        history.append(self.play(true_cfg))
        return history


def save_mid(events: list[MidiEvent], path: str | Path, bpm: float = 120.0) -> Path:
    """Write note events as a standard MIDI file (plays in any player or DAW)."""
    import mido

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    tempo = mido.bpm2tempo(bpm)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    last = 0
    for e in sorted(events, key=lambda e: e.t):
        if e.kind not in (NOTE_ON, NOTE_OFF):
            continue
        tick = int(round(mido.second2tick(e.t, mid.ticks_per_beat, tempo)))
        vel = max(e.value, 1) if e.kind == NOTE_ON else 0
        track.append(mido.Message(e.kind, note=e.number, velocity=vel, time=tick - last))
        last = tick
    mid.save(str(path))
    return path


def reference_events(
    song: Song, bpm: float, lead_in_s: float = 1.0, gate: float = 0.8
) -> list[MidiEvent]:
    """The song as written, for a reference .mid to compare by ear."""
    onsets, durs = song.schedule(bpm, lead_in_s)
    out = []
    for n, t, d in zip(song.notes, onsets, durs, strict=True):
        out += [
            MidiEvent(float(t), NOTE_ON, 0, n, 90),
            MidiEvent(float(t + gate * d), NOTE_OFF, 0, n, 0),
        ]
    return out


def _line(tag: str, s: dict) -> str:
    def ms(v):
        return "-" if v is None else f"{v:.0f}"

    return (
        f"{tag}: played {s['played']}/{s['notes']}, on time {s['on_time']}, extra {s['extra']}, "
        f"onset error mean|.| {ms(s['timing_mae_ms'])} ms, max {ms(s['timing_max_ms'])} ms, "
        f"bias {ms(s['timing_bias_ms'])} ms, sd {ms(s['timing_sd_ms'])} ms"
    )


@app.command()
def play(
    song: str = "jingle_bells",
    bpm: float = 120.0,
    practice: int = typer.Option(6, help="practice passes before the final performance"),
    max_vel: float = typer.Option(1.0, help="joint speed cap on the commands, rad/s (0 = none)"),
    ideal: bool = typer.Option(False, help="nominal servos, no twin"),
    mid: Path | None = typer.Option(None, help="write the final performance as a .mid file"),
    out: Path | None = None,
) -> None:
    """Practise a song on the twin and report notes and rhythm of every pass."""
    cfg, sng = ml.load_config(), load_song(song)
    player = MelodyPlayer(cfg, sng, bpm, MelodyParams(max_vel=max_vel or None), twin=not ideal)
    history = player.practise(practice)
    for i, perf in enumerate(history):
        tag = f"pass {i}" if i < len(history) - 1 else "final "
        typer.echo(_line(tag, perf.summary()))
    last = history[-1]
    typer.echo(
        f"{sng.title} at {bpm:g} bpm, {last.duration_s:.1f} s; commanded peaks: "
        f"{last.peak_joint_speed:.2f} rad/s joint, {last.peak_tip_speed:.2f} m/s fingertip"
    )
    out = out or REPO / "runs" / "minilab_sim" / time.strftime(
        f"play-{song}-{bpm:g}bpm-%Y%m%d-%H%M%S"
    )
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "song": song,
        "bpm": bpm,
        "twin": not ideal,
        "config_measured": cfg["measured"],
        "params": asdict(player.pp),
        "passes": [p.summary() for p in history],
        "leads_s": player.leads.tolist(),
        "shifts_m": player.shifts.tolist(),
        "squeezed_transitions": player.squeezed,
        "overpress_m": player.overs.tolist(),
        "final_errors_s": last.errors_s,
    }
    (out / "practice.json").write_text(json.dumps(record, indent=2))
    save_mid(last.events, mid or out / "performance.mid", bpm)
    save_mid(reference_events(sng, bpm), out / "reference.mid", bpm)
    typer.echo(f"-> {out}")


@dataclass
class SweepRow:
    bpm: float
    final: dict
    held_out: list[dict] = field(default_factory=list)


def tempo_sweep(
    cfg: dict,
    song: Song,
    bpms,
    practice: int = 6,
    held_out: int = 0,
    xy_mm: float = 2.0,
    yaw_deg: float = 1.0,
    seed: int = 0,
    twin: bool = True,
    pp: MelodyParams | None = None,
) -> list[SweepRow]:
    """Practise at each tempo at the nominal keyboard pose, then (optionally) play the learned
    settings on keyboards placed slightly differently, without further practice."""
    rng = np.random.default_rng(seed)
    rows = []
    for bpm in bpms:
        player = MelodyPlayer(cfg, song, bpm, pp, twin=twin)
        row = SweepRow(float(bpm), player.practise(practice)[-1].summary())
        for _ in range(held_out):
            row.held_out.append(player.play(perturb_pose(cfg, rng, xy_mm, yaw_deg)).summary())
        rows.append(row)
    return rows


@app.command("tempo-sweep")
def tempo_sweep_cmd(
    song: str = "jingle_bells",
    bpms: str = "60,90,120,150,180,210",
    practice: int = 6,
    held_out: int = typer.Option(0, help="plays per tempo on perturbed keyboard poses"),
    xy_mm: float = 2.0,
    yaw_deg: float = 1.0,
    max_vel: float = typer.Option(1.0, help="joint speed cap on the commands, rad/s (0 = none)"),
    ideal: bool = typer.Option(False, help="nominal servos, no twin"),
    out: Path | None = None,
) -> None:
    """How fast can it go: notes played and rhythm error against tempo."""
    cfg, sng = ml.load_config(), load_song(song)
    rows = tempo_sweep(
        cfg,
        sng,
        [float(b) for b in bpms.split(",")],
        practice,
        held_out,
        xy_mm,
        yaw_deg,
        twin=not ideal,
        pp=MelodyParams(max_vel=max_vel or None),
    )
    for r in rows:
        typer.echo(_line(f"{r.bpm:5g} bpm", r.final))
        if r.held_out:
            n = sum(h["notes"] for h in r.held_out)
            typer.echo(
                f"           held-out poses x{len(r.held_out)}: played "
                f"{sum(h['played'] for h in r.held_out)}/{n}, on time "
                f"{sum(h['on_time'] for h in r.held_out)}/{n}, extra "
                f"{sum(h['extra'] for h in r.held_out)}"
            )
    out = out or REPO / "runs" / "minilab_sim" / time.strftime(f"tempo-{song}-%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.json").write_text(json.dumps([asdict(r) for r in rows], indent=2))
    typer.echo(f"-> {out}")
