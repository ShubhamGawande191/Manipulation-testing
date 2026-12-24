"""Issue 003: does timing feedback let Gemini write songs the arm can play?

    uv run python tracks/minilab/gemini_study.py <out dir>          (about 5 min, 20 requests)
    uv run python tracks/minilab/gemini_study.py <out dir> --fake   (no requests, checks the script)

Free tier: 5 requests a minute and 20 a day, so requests are 13 s apart and capped. Every reply is
saved as it arrives; a spent quota ends the asking, and what was collected is still scored.
"""

import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import yaml

from robot_manipulator.sim import minilab as ml
from robot_manipulator.sim import minilab_remix as rx
from robot_manipulator.sim.minilab_melody import MelodyParams, MelodyPlayer, load_song

MODEL, SONGS, TRIES, REQUESTS, BPM, BEATS = "gemini-4-helium", 5, 4, 20, 120, 64


def play(path: str) -> dict:
    """Practise the song on the nominal twin at 1 rad/s and count what came out."""
    player = MelodyPlayer(ml.load_config(), load_song(path), BPM, MelodyParams(max_vel=1.0))
    s = player.practise(6)[-1].summary()
    return {k: s[k] for k in ("notes", "on_time", "extra")}


def score(raw: dict, reply: dict, path: Path) -> dict:
    """Faults of one reply; a playable copy is written unless a sound is unknown."""
    notes = [[n["sound"], float(n["beats"])] for n in reply["notes"]]
    row = {"title": reply["title"], "format_faults": rx.check_arrangement(raw, notes, BEATS)}
    if notes and {s for s, _ in notes} <= set(raw["keys"]) and min(b for _, b in notes) > 0:
        keys, slow = rx.slow_moves(raw, notes, BPM, 1.0)
        song = {**raw, "title": reply["title"], "keys": keys, "notes": notes, "composer": MODEL}
        path.write_text(yaml.safe_dump(song, sort_keys=False))
        row |= {"slow_moves": len(slow), "song": str(path)}
    row["passes"] = not row["format_faults"] and row.get("slow_moves") == 0
    return row


def main() -> None:
    out, fake = Path(sys.argv[1]), "--fake" in sys.argv
    out.mkdir(parents=True, exist_ok=True)
    raw, sent, last, rows, stopped = rx.load_remix("oncall"), 0, 0.0, [], None
    for i in range(SONGS):
        replies = []

        def ask(prompt: str, i=i, replies=replies) -> dict:
            nonlocal sent, last
            if sent >= REQUESTS:
                raise RuntimeError("request cap reached")
            if not fake:
                time.sleep(max(0.0, last + 13 - time.time()))
            sent, last = sent + 1, time.time()
            if fake:
                short = [n for n in raw["notes"] if n[0] != "resolve"]
                notes = short if len(replies) < i % 3 else raw["notes"]
                got = {"title": "fake", "notes": [{"sound": s, "beats": b} for s, b in notes]}
            else:
                try:
                    got = rx.ask_gemini(prompt, MODEL)
                except rx.NotJson as e:  # an answer without JSON is a failed attempt
                    (out / f"notjson-{i}-{len(replies) + 1}.txt").write_text(str(e))
                    got = {"title": "(not JSON)", "notes": []}
            replies.append(got)
            (out / f"reply-{i}-{len(replies)}.json").write_text(json.dumps(got))
            return got

        try:
            rx.compose(raw, BPM, BEATS, 1.0, TRIES, ask)
        except Exception as e:  # keep what was collected
            stopped = str(e)[:400]
        rows += [
            {"composition": i, "attempt": k + 1, **score(raw, r, out / f"song-{i}-{k + 1}.yaml")}
            for k, r in enumerate(replies)
        ]
        if stopped:
            break
    done = [r for r in rows if "song" in r]
    with get_context("spawn").Pool(4) as pool:
        for r, p in zip(done, pool.map(play, [r["song"] for r in done], chunksize=1), strict=True):
            r["played"] = p
    (out / "results.json").write_text(
        json.dumps({"requests": sent, "stopped": stopped, "fake": fake, "rows": rows}, indent=1)
    )
    for r in rows:
        print(
            r["composition"], r["attempt"], "PASS" if r["passes"] else "fail", repr(r["title"]),
            r["format_faults"], f"slow {r.get('slow_moves')}", r.get("played"),
        )  # fmt: skip
    print(f"{sent} requests; stopped early: {stopped}")


if __name__ == "__main__":
    main()
