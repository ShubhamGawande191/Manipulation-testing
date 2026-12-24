"""Remix songs: sound mapping, mix timing, key layout and the shipped On-Call song."""

import numpy as np
import pytest

pytest.importorskip("mujoco")

from robot_manipulator.io.midi import NOTE_ON, MidiEvent
from robot_manipulator.sim import minilab as ml
from robot_manipulator.sim import minilab_remix as rx
from robot_manipulator.sim.minilab_melody import MelodyParams, MelodyPlayer, load_song, note_number


def on(t, n, v=100):
    return MidiEvent(t, NOTE_ON, 0, n, v)


def test_song_maps_sounds_to_keys_and_fills_whole_bars():
    raw, song = rx.load_remix("oncall"), load_song("oncall")
    assert song.notes[0] == note_number(raw["keys"]["chat"])
    assert set(song.notes) == {note_number(k) for k in raw["keys"].values()}
    assert sum(song.beats) == 16 * 4
    with pytest.raises(ValueError, match="melody"):
        rx.load_remix("jingle_bells")


def test_sounds_start_when_the_keyboard_reports_them_and_unmapped_keys_are_silent():
    kit = {60: np.ones(100)}
    x = rx.mix([on(0.5, 60), on(0.8, 62)], kit, 1.0)
    first = int(0.5 * rx.SR)
    assert np.all(x[:first] == 0) and np.all(x[first : first + 100] > 0)
    assert np.all(x[first + 100 :] == 0)
    assert rx.audible_extras([on(0, 60), on(0, 62), on(1, 60)], matched=1, mapped={60}) == 1


def test_kit_is_finite_and_a_missing_sound_is_named():
    raw = rx.load_remix("oncall")
    for x in rx.kit_for(raw, raw["bpm"]).values():
        assert np.isfinite(x).all() and 0.3 < np.abs(x).max() <= 1 + 1e-9
    with pytest.raises(ValueError, match="airhorn"):
        rx.kit_for({"keys": {"airhorn": "C4"}}, 120)


def test_layout_puts_the_frequent_hop_on_neighbouring_keys():
    raw = {
        "keys": {"a": "C4", "b": "D4", "c": "E4"},
        "notes": [["a", 1], ["b", 1]] * 4 + [["c", 1]],
    }
    gaps = 0.1 + 0.3 * np.abs(np.subtract.outer(range(4), range(4)))
    r = rx.best_layout(raw, gaps, [60, 62, 64, 65], bpm=120)
    assert abs(r["keys"]["a"] - r["keys"]["b"]) <= 2 and r["short_s"] == 0


def test_oncall_leaves_time_for_every_move_and_plays_clean_at_one_rad_s():
    raw, song, cfg = rx.load_remix("oncall"), load_song("oncall"), ml.load_config()
    player = MelodyPlayer(cfg, song, raw["bpm"], MelodyParams(max_vel=1.0))
    s = player.practise(4)[-1].summary()
    assert player.squeezed == 0
    assert s["on_time"] == len(song.notes) and s["extra"] == 0


def test_compose_sends_faults_back_until_the_arm_can_play_it():
    raw, prompts = rx.load_remix("oncall"), []
    bad = [("chat", 0.5), ("horn", 0.5), ("chat", 0.5), ("horn", 2.5)]
    good = [("chat", 2), ("horn", 2)]
    replies = [[("fax", 4)], bad, good]

    def ask(prompt):
        prompts.append(prompt)
        notes = [{"sound": s, "beats": b} for s, b in replies[len(prompts) - 1]]
        return {"title": "t", "notes": notes}

    got = rx.compose(raw, 120, 4, 1.0, 5, ask)
    assert [bool(f) for f in got["faults_per_try"]] == [True, True, False]
    assert "fax" in prompts[1] and "the move needs" in prompts[2]
    assert got["song"]["notes"] == [["chat", 2.0], ["horn", 2.0]]


def test_a_spent_daily_quota_fails_at_once_instead_of_sleeping(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    def refuse(req, timeout):
        body = io.BytesIO(b'{"error": {"details": [{"retryDelay": "55712s"}]}}')
        raise urllib.error.HTTPError(req.full_url, 429, "quota", {}, body)

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(rx.time, "sleep", lambda s: pytest.fail(f"slept {s} s"))
    with pytest.raises(RuntimeError, match="429"):
        rx.ask_gemini("x", "m")


def test_gemini_reply_is_read_with_thoughts_fences_and_split_parts():
    def reply(*parts):
        return {"candidates": [{"content": {"parts": list(parts)}}]}

    for r in (
        reply({"text": '{"a": 1}'}),
        reply({"text": "hm", "thought": True}, {"text": '{"a"'}, {"text": ": 1}"}, {"text": ""}),
        reply({"text": '```json\n{"a": 1}\n```'}),
    ):
        assert rx.reply_json(r) == {"a": 1}
    for r in (reply({"text": ""}), reply(), {"candidates": [{"finishReason": "MAX_TOKENS"}]}, {}):
        with pytest.raises(rx.NotJson):
            rx.reply_json(r)
