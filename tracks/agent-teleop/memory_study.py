"""Issue 004: do notes from earlier episodes help an agent when the camera is not where we think?

    uv run python tracks/agent-teleop/memory_study.py serve <config.json>   one episode, one port
    uv run python tracks/agent-teleop/memory_study.py score <key.json> <logs folder>
    uv run python tracks/agent-teleop/memory_study.py script --start 73100 --n 40

The config holds port, seed, fault, folder and max_commands. The driver is never shown it: it talks
to the port with the small `arm` script written into the folder, and sees two pictures and replies.
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from multiprocessing import get_context
from pathlib import Path

from robot_manipulator.assistant.teleop import Session, SimScene, Teleop
from robot_manipulator.assistant.teleop_check import pick_and_place
from robot_manipulator.eval.stats import fmt_rate

FAULTS = {
    "none": {},
    "camera": {"camera_mm": (20, 20)},
    "slip": {"friction": (0.08, 0.08), "grip_force": (0.2, 0.2)},
    "bump": {"bump_mm": (25, 20)},
}
ARM = """#!/bin/bash
# ./arm '<json command>'   or   ./arm zoom <u> <v>   (enlarges the workspace picture there)
cd "$(dirname "$0")"
if [ "$1" = zoom ]; then
  at="min(max($2-50\\,0)\\,540):min(max($3-37\\,0)\\,405)"
  ffmpeg -v error -y -i workspace.jpg -vf "crop=100:75:$at,scale=800:600" zoom.png </dev/null
  echo "zoom.png: 8x, its centre is pixel $2,$3 unless that is near the picture edge"; exit
fi
curl -s --noproxy '*' -X POST --data-raw "$1" http://127.0.0.1:PORT/; echo
"""


def serve(path: str) -> None:
    c = json.loads(Path(path).read_text())
    folder = Path(c["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "arm").write_text(ARM.replace("PORT", str(c["port"])))
    (folder / "arm").chmod(0o755)
    teleop = Teleop(Path(c["log"]), fault=c["fault"])
    used = 0

    def show():
        for name, jpeg in teleop.frames.items():
            (folder / f"{name}.jpg").write_bytes(jpeg)

    teleop.command({"do": "reset", "seed": c["seed"]})
    teleop.session.on_frame = None  # no video during a move, it is most of the wait
    show()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal used
            try:
                cmd = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if cmd.get("do") == "reset":
                    raise ValueError("There is no reset in this episode.")
                used += cmd.get("do") not in ("look", "where", "done")
                if used > c["max_commands"]:
                    raise ValueError('No commands left. Send {"do": "done"}.')
                reply = teleop.command(cmd) | {"commands_left": c["max_commands"] - used}
            except (ValueError, RuntimeError, AttributeError) as exc:
                reply = {"error": str(exc), "commands_left": max(0, c["max_commands"] - used)}
            show()
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    HTTPServer(("127.0.0.1", c["port"]), Handler).serve_forever()


def score(key: str, logs: str) -> None:
    """Table from the logs; ``key`` maps an episode folder to [seed, arm of the study]."""
    rows = {}
    for name, (seed, arm) in json.loads(Path(key).read_text()).items():
        files = sorted((Path(logs) / name).glob("*.jsonl"))
        assert len(files) <= 1, f"{name} was started more than once"
        log = [json.loads(x) for f in files for x in f.read_text().splitlines()]
        moves = sum(x["command"]["do"] in ("move", "grip", "aside") for x in log)
        end = log[-1]["reply"] if log and log[-1]["command"]["do"] == "done" else {}
        grips = sum(x["command"].get("close", False) for x in log)
        rows[seed, arm] = (end.get("success"), moves, end.get("error_mm"), grips)
    print("scene  arm: success, arm commands, error mm, times the jaws were closed")
    for k in sorted(rows):
        print(*k, *rows[k])
    seeds = sorted({s for s, _ in rows})
    for arm in "nro":
        r = [rows[s, arm] for s in seeds if rows[s, arm][0] is not None]
        print(arm, fmt_rate(sum(x[0] for x in r), len(r)), "commands", sorted(x[1] for x in r),
              "error", sorted(x[2] for x in r))  # fmt: skip
    for a, b in (("r", "n"), ("o", "n"), ("r", "o")):
        for i, what in ((1, "commands"), (2, "error")):
            pairs = [(rows[s, a], rows[s, b]) for s in seeds]
            d = [x[i] - y[i] for x, y in pairs if None not in (x[0], y[0])]
            print(f"{a} minus {b}, {what}:", [round(x, 1) for x in d])


def scripted(job) -> bool:
    name, seed, offset = job
    s = Session(SimScene(seed, fault=FAULTS[name]))
    pick_and_place(s, offset=offset)
    return s.command({"do": "done"})["success"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["serve", "script", "score"])
    p.add_argument("config", nargs="?")
    p.add_argument("logs", nargs="?")
    p.add_argument("--start", type=int, default=73100)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--faults", nargs="*", choices=list(FAULTS))
    p.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0), help="mm, from the notes")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.what == "serve":
        return serve(a.config)
    if a.what == "score":
        return score(a.config, a.logs)
    faults = a.faults or list(FAULTS)
    jobs = [(f, s, a.offset) for f in faults for s in range(a.start, a.start + a.n)]
    # fresh processes: each scene leaves its renderer's memory behind
    with get_context("spawn").Pool(a.workers, maxtasksperchild=5) as pool:
        won = []
        for j, ok in zip(jobs, pool.imap(scripted, jobs), strict=True):
            print(j[0], j[1], ok, flush=True)
            won.append(ok)
    for f in faults:
        w = [x for x, j in zip(won, jobs, strict=True) if j[0] == f]
        print(f, fmt_rate(sum(w), len(w)))


if __name__ == "__main__":
    main()
