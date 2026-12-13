"""MIDI ground truth -> scores (PLAN item 6).

Task suite v0: press key K · 3-key sequence · press-and-hold · fader -> target
CC value · encoder -> delta-CC target. This module is the single scoring path
for every phase; the outputs flatten into `core.episode_log.EpisodeRecord`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robot_manipulator.io.midi import CONTROL_CHANGE, NOTE_OFF, NOTE_ON, MidiEvent


@dataclass(frozen=True)
class PressKey:
    note: int
    target_velocity: int | None = None


@dataclass(frozen=True)
class KeySequence:
    notes: tuple[int, ...]  # must appear in order (other presses allowed between)
    target_velocity: int | None = None


@dataclass(frozen=True)
class PressHold:
    note: int
    min_hold_s: float


@dataclass(frozen=True)
class FaderTarget:
    cc: int
    target: int
    tol: int = 3


@dataclass(frozen=True)
class EncoderDelta:
    cc: int
    delta: int  # net change of the CC value over the episode
    tol: int = 3


@dataclass(frozen=True)
class Melody:
    """Notes with onset times (seconds on the episode clock). Each scheduled note is matched to
    the closest unused note-on of the same pitch within ``window_s``."""

    notes: tuple[int, ...]
    onsets_s: tuple[float, ...]
    tol_s: float = 0.05  # a matched note counts as on time within this
    window_s: float = 0.25


Task = PressKey | KeySequence | PressHold | FaderTarget | EncoderDelta | Melody


@dataclass
class ScoreResult:
    task: str
    success: bool
    key_press_f1: float | None = None
    velocity_error: float | None = None  # MAE vs target velocity, matched notes only
    cc_error: float | None = None  # |final - target| (fader) or |net - delta| (encoder)
    time_to_success_s: float | None = None
    timing_mae_s: float | None = None  # melody: mean |onset error| over matched notes
    timing_max_s: float | None = None  # melody: worst |onset error| over matched notes
    notes_matched: int | None = None  # melody: scheduled notes that were played (any timing)
    notes_on_time: int | None = None  # melody: matched within tol_s
    extra_notes: int | None = None  # melody: note-ons that match no scheduled note


def _note_ons(events: list[MidiEvent]) -> list[MidiEvent]:
    return [e for e in events if e.kind == NOTE_ON]


def _f1(expected: list[int], played: list[int]) -> float:
    """Multiset F1 between expected and played note numbers."""
    if not played and not expected:
        return 1.0
    if not played or not expected:
        return 0.0
    exp = list(expected)
    matched = 0
    for n in played:
        if n in exp:
            exp.remove(n)
            matched += 1
    precision = matched / len(played)
    recall = matched / len(expected)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _velocity_error(target: int | None, matched: list[MidiEvent]) -> float | None:
    if target is None or not matched:
        return None
    return float(np.mean([abs(e.value - target) for e in matched]))


def _hold_spans(events: list[MidiEvent], note: int, t_end: float) -> list[tuple[float, float]]:
    """(on, off) spans for one note; an unreleased press runs to t_end."""
    spans: list[tuple[float, float]] = []
    t_on: float | None = None
    for e in events:
        if e.number != note:
            continue
        if e.kind == NOTE_ON and t_on is None:
            t_on = e.t
        elif e.kind == NOTE_OFF and t_on is not None:
            spans.append((t_on, e.t))
            t_on = None
    if t_on is not None:
        spans.append((t_on, t_end))
    return spans


def match_melody(task: Melody, events: list[MidiEvent]) -> list[float | None]:
    """Onset error (played - scheduled, seconds) per scheduled note, None where it was missed.
    Greedy in schedule order: the closest unused note-on of that pitch inside the window."""
    ons = _note_ons(events)
    used: set[int] = set()
    errors: list[float | None] = []
    for note, t in zip(task.notes, task.onsets_s, strict=True):
        best, best_d = None, task.window_s
        for i, e in enumerate(ons):
            if i in used or e.number != note:
                continue
            d = abs(e.t - t)
            if d <= best_d:
                best, best_d = i, d
        if best is None:
            errors.append(None)
        else:
            used.add(best)
            errors.append(ons[best].t - t)
    return errors


def score(task: Task, events: list[MidiEvent], t_end: float | None = None) -> ScoreResult:
    """Score one episode's event log against one task."""
    t_end = t_end if t_end is not None else (events[-1].t if events else 0.0)
    ons = _note_ons(events)

    if isinstance(task, PressKey):
        hits = [e for e in ons if e.number == task.note]
        return ScoreResult(
            task=f"press_key:{task.note}",
            success=bool(hits),
            key_press_f1=_f1([task.note], [e.number for e in ons]),
            velocity_error=_velocity_error(task.target_velocity, hits),
            time_to_success_s=hits[0].t if hits else None,
        )

    if isinstance(task, KeySequence):
        want = list(task.notes)
        i = 0
        t_done: float | None = None
        matched: list[MidiEvent] = []
        for e in ons:
            if i < len(want) and e.number == want[i]:
                matched.append(e)
                i += 1
                if i == len(want):
                    t_done = e.t
        return ScoreResult(
            task=f"key_sequence:{','.join(map(str, task.notes))}",
            success=t_done is not None,
            key_press_f1=_f1(want, [e.number for e in ons]),
            velocity_error=_velocity_error(task.target_velocity, matched),
            time_to_success_s=t_done,
        )

    if isinstance(task, PressHold):
        spans = _hold_spans(events, task.note, t_end)
        good = [(a, b) for a, b in spans if b - a >= task.min_hold_s]
        return ScoreResult(
            task=f"press_hold:{task.note}x{task.min_hold_s}s",
            success=bool(good),
            key_press_f1=_f1([task.note], [e.number for e in ons]),
            time_to_success_s=(good[0][0] + task.min_hold_s) if good else None,
        )

    if isinstance(task, FaderTarget):
        trace = [e for e in events if e.kind == CONTROL_CHANGE and e.number == task.cc]
        if not trace:
            return ScoreResult(task=f"fader:{task.cc}->{task.target}", success=False)
        final = trace[-1].value
        err = abs(final - task.target)
        # first time the value enters tolerance and stays there to the end
        t_ok: float | None = None
        for e in trace:
            if abs(e.value - task.target) <= task.tol:
                if t_ok is None:
                    t_ok = e.t
            else:
                t_ok = None
        return ScoreResult(
            task=f"fader:{task.cc}->{task.target}",
            success=err <= task.tol,
            cc_error=float(err),
            time_to_success_s=t_ok,
        )

    if isinstance(task, EncoderDelta):
        trace = [e for e in events if e.kind == CONTROL_CHANGE and e.number == task.cc]
        if len(trace) < 1:
            return ScoreResult(task=f"encoder:{task.cc}+{task.delta}", success=False)
        # net change relative to the first observed value (absolute-mode encoder)
        net = trace[-1].value - trace[0].value
        err = abs(net - task.delta)
        return ScoreResult(
            task=f"encoder:{task.cc}+{task.delta}",
            success=err <= task.tol,
            cc_error=float(err),
            time_to_success_s=trace[-1].t if err <= task.tol else None,
        )

    if isinstance(task, Melody):
        errors = match_melody(task, events)
        hit = [abs(e) for e in errors if e is not None]
        on_time = int(sum(e <= task.tol_s for e in hit))
        extra = len(ons) - len(hit)
        n = len(task.notes)
        # F1 over note events: a played note is correct when it matched a scheduled one
        precision = len(hit) / len(ons) if ons else 0.0
        recall = len(hit) / n if n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return ScoreResult(
            task=f"melody:{n}notes",
            success=on_time == n and extra == 0,
            key_press_f1=f1,
            time_to_success_s=t_end if on_time == n and extra == 0 else None,
            timing_mae_s=float(np.mean(hit)) if hit else None,
            timing_max_s=float(np.max(hit)) if hit else None,
            notes_matched=len(hit),
            notes_on_time=on_time,
            extra_notes=extra,
        )

    raise TypeError(f"unknown task type: {type(task)!r}")
