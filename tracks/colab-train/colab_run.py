"""Train a LeRobot policy on Colab without paying for a GPU that is not training.

On the PC (no GPU, no Colab):
    python tracks/colab-train/colab_run.py pack <dataset dir> <out dir>
        checks a LeRobot v3 dataset and writes <name>.tar + <name>.json (sha256, frames, tasks)
On Colab (see train.ipynb):
    python colab_run.py unpack <drive>/<name>.tar /content/data
    python colab_run.py train --data /content/data/<name> --drive <drive>/runs/<run> \
        --steps 50000 --save-freq 2000 --budget-min 120 -- --policy.type=act --batch_size=32

`train` resumes from the newest complete checkpoint on Drive, copies each new one there, and stops
at the first checkpoint past the time budget. Standard library only: it runs before anything is
installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

STEP = "training_state/training_step.json"  # LeRobot writes this with the optimiser state


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_dataset(root: Path) -> dict:
    """Facts about a LeRobot v3 dataset; raises on what would otherwise fail on the paid GPU."""
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise ValueError(f"{root}: no meta/info.json, not a LeRobot dataset")
    info = json.loads(info_path.read_text())
    if not str(info.get("codebase_version", "")).startswith("v3"):
        raise ValueError(f"dataset is {info.get('codebase_version')}, need v3")
    if not info["total_frames"] or not list(root.glob("data/**/*.parquet")):
        raise ValueError("dataset has no frames")
    if not (root / "meta" / "stats.json").is_file():
        raise ValueError("no meta/stats.json: normalisation would fail (was finalize() called?)")
    features = info["features"]
    if "action" not in features:
        raise ValueError("no `action` feature")
    for name, f in features.items():
        if f["dtype"] == "video" and not list(root.glob(f"videos/{name}/**/*.mp4")):
            raise ValueError(f"no video files for {name}")
    return {
        "episodes": info["total_episodes"],
        "frames": info["total_frames"],
        "fps": info["fps"],
        "features": {k: f["shape"] for k, f in features.items() if "." in k or k == "action"},
    }


def pack(root: Path, out: Path) -> Path:
    facts = check_dataset(root)
    out.mkdir(parents=True, exist_ok=True)
    tar = out / f"{root.name}.tar"
    with tarfile.open(tar, "w") as t:  # no compression: video and parquet already are
        t.add(root, arcname=root.name)
    facts |= {"bytes": tar.stat().st_size, "sha256": sha256(tar)}
    tar.with_suffix(".json").write_text(json.dumps(facts, indent=2))
    for name in ("colab_run.py", "train.ipynb"):  # the folder is then all Drive needs
        shutil.copy(Path(__file__).parent / name, out)
    return tar


def unpack(tar: Path, dest: Path) -> Path:
    """One sequential copy off Drive, checked, then extracted on the local disk."""
    want = json.loads(tar.with_suffix(".json").read_text())
    dest.mkdir(parents=True, exist_ok=True)
    local = Path(shutil.copy(tar, dest / tar.name))
    if sha256(local) != want["sha256"]:
        raise ValueError(f"{tar.name}: checksum differs; the upload to Drive is not complete")
    with tarfile.open(local) as t:
        t.extractall(dest, filter="data")
    local.unlink()
    check_dataset(dest / tar.stem)
    return dest / tar.stem


def checkpoints(run: Path) -> list[Path]:
    """Complete checkpoints, oldest first. LeRobot moves the `last` link once a save is finished,
    so anything newer than `last` is still being written. Drive copies have no link: they appear
    under their final name only when whole."""
    folder = run / "checkpoints"
    found = sorted((c for c in folder.glob("[0-9]*") if (c / STEP).is_file()), key=_step)
    last = folder / "last"
    return [c for c in found if _step(c) <= int(last.resolve().name)] if last.exists() else found


def _step(checkpoint: Path) -> int:
    return int(checkpoint.name)


def sync(run: Path, drive: Path, keep: int = 2) -> list[str]:
    """Copy the newest checkpoints that Drive lacks, each under a temporary name first, so a cut
    session never leaves half a checkpoint that looks whole. Drive keeps the last ``keep``."""
    if not (run / "checkpoints" / "last").exists():
        return []
    have = max(map(_step, checkpoints(drive)), default=-1)
    new = [c for c in checkpoints(run) if _step(c) > have][-keep:]
    (drive / "checkpoints").mkdir(parents=True, exist_ok=True)
    for c in new:
        tmp = drive / "checkpoints" / f"tmp-{c.name}"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(c, tmp)
        tmp.rename(drive / "checkpoints" / c.name)
    if new:
        for old in checkpoints(drive)[:-keep]:
            shutil.rmtree(old)
    return [c.name for c in new]


def train(a: argparse.Namespace, extra: list[str]) -> int:
    """0 = all steps done, 3 = stopped on the budget (run again to continue), else a failure."""
    start, run = time.monotonic(), a.out
    a.drive.mkdir(parents=True, exist_ok=True)
    check_dataset(a.data)
    saved = checkpoints(a.drive)
    if saved and int(saved[-1].name) >= a.steps:
        print(f"already at step {saved[-1].name} of {a.steps}; nothing to train")
        return 0
    cmd = [a.trainer, f"--output_dir={run}", f"--steps={a.steps}", f"--save_freq={a.save_freq}"]
    if saved:
        local = run / "checkpoints" / saved[-1].name
        if not local.exists():
            shutil.copytree(saved[-1], local)
        print(f"resuming from step {int(saved[-1].name)}")
        cmd += ["--resume=true", f"--config_path={local}/pretrained_model/train_config.json"]
    else:
        cmd += ["--policy.push_to_hub=false", f"--dataset.repo_id=local/{a.data.name}"]
    # LeRobot 0.7.1 tracks by default and syncs to a Hugging Face Space if logged in: stay local
    cmd += ["--trackio.push_to_hub=false", f"--dataset.root={a.data}", *extra]
    print(" ".join(map(str, cmd)), flush=True)
    proc = subprocess.Popen(cmd, start_new_session=True)
    stopped = False
    try:
        while proc.poll() is None:
            time.sleep(a.poll_s)
            new = sync(run, a.drive)
            if new:
                print(f"saved to Drive: {', '.join(new)}", flush=True)
            over = time.monotonic() - start - 60 * a.budget_min
            # Stop on a fresh checkpoint; do not wait for one longer than the grace period.
            if over > 0 and (new or over > 60 * a.grace_min):
                stopped = True
                break
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        sync(run, a.drive)
    at = checkpoints(a.drive)
    record = {
        "minutes": round((time.monotonic() - start) / 60, 2),
        "from_step": int(saved[-1].name) if saved else 0,
        "to_step": int(at[-1].name) if at else 0,
        "stopped_on_budget": stopped,
        "exit": proc.returncode,
    }
    with (a.drive / "sessions.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    print(record)
    return 3 if stopped else proc.returncode


def main() -> int:
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1 :]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pack", "unpack"):
        p = sub.add_parser(name)
        p.add_argument("src", type=Path)
        p.add_argument("dest", type=Path)
    p = sub.add_parser("train")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--drive", type=Path, required=True, help="run folder on Drive")
    p.add_argument("--out", type=Path, default=Path("/content/run"), help="local run folder")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--save-freq", type=int, default=2000)
    p.add_argument("--budget-min", type=float, required=True)
    p.add_argument("--grace-min", type=float, default=10)
    p.add_argument("--poll-s", type=float, default=10)
    p.add_argument("--trainer", default="lerobot-train")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        return train(a, extra)
    print({"pack": pack, "unpack": unpack}[a.cmd](a.src, a.dest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
