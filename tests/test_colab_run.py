"""Colab runner: dataset checks, archive integrity, budget stop, resume (with a fake trainer)."""

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "tracks" / "colab-train" / "colab_run.py"
spec = importlib.util.spec_from_file_location("colab_run", SRC)
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)

FAKE = """#!{py}
import json, os, sys, time
from pathlib import Path
a = dict(x[2:].split("=", 1) for x in sys.argv[1:] if x.startswith("--"))
Path("args.json").write_text(json.dumps(a))
root = Path(a["output_dir"]) / "checkpoints"
at = int(Path(a["config_path"]).parents[1].name) if a.get("resume") else 0
for step in range(at + 10, int(a["steps"]) + 1, 10):
    c = root / f"{{step:06d}}"
    (c / "training_state").mkdir(parents=True)
    (c / "pretrained_model").mkdir()
    (c / "pretrained_model" / "train_config.json").write_text("{{}}")
    (c / "training_state" / "training_step.json").write_text("{{}}")
    tmp = root / "l"
    tmp.symlink_to(c.name)
    os.replace(tmp, root / "last")
    time.sleep(float(a.get("nap", 0)))
"""


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "wave"
    (root / "meta").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "data" / "f.parquet").write_bytes(b"x")
    (root / "meta" / "stats.json").write_text("{}")
    info = {
        "codebase_version": "v3.0",
        "total_frames": 9,
        "total_episodes": 1,
        "fps": 10,
        "features": {"action": {"dtype": "float32", "shape": [6]}},
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    return root


@pytest.fixture
def job(tmp_path, data, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = tmp_path / "fake-train"
    fake.write_text(FAKE.format(py=sys.executable))
    fake.chmod(0o755)
    base = dict(data=data, drive=tmp_path / "drive", steps=50, save_freq=10, poll_s=0.05)
    return lambda **kw: Namespace(
        **(base | dict(trainer=str(fake), grace_min=1, budget_min=1, out=tmp_path / "r1") | kw)
    )


def test_pack_unpack_and_a_cut_upload(tmp_path, data):
    tar = cr.pack(data, tmp_path / "up")
    assert (cr.unpack(tar, tmp_path / "local") / "meta" / "info.json").is_file()
    tar.write_bytes(tar.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        cr.unpack(tar, tmp_path / "again")


def test_bad_datasets_are_refused_before_the_gpu(data):
    (data / "meta" / "stats.json").unlink()
    with pytest.raises(ValueError, match="stats"):
        cr.check_dataset(data)


def test_budget_stops_on_a_checkpoint_and_the_next_session_continues(tmp_path, job):
    assert cr.train(job(budget_min=0), ["--nap=0.5"]) == 3
    first = cr.checkpoints(tmp_path / "drive")[-1].name
    assert 0 < int(first) < 50
    assert cr.train(job(out=tmp_path / "r2"), []) == 0
    args = json.loads((tmp_path / "args.json").read_text())
    assert args["resume"] == "true" and first in args["config_path"]
    kept = [c.name for c in cr.checkpoints(tmp_path / "drive")]
    assert kept == ["000040", "000050"]
    (tmp_path / "args.json").unlink()
    assert cr.train(job(out=tmp_path / "r3"), []) == 0  # finished: does not start the trainer
    assert not (tmp_path / "args.json").exists()


def test_a_checkpoint_still_being_written_is_not_copied(tmp_path):
    root = tmp_path / "run" / "checkpoints"
    for name in ("000010", "000020"):
        (root / name / "training_state").mkdir(parents=True)
        (root / name / cr.STEP).write_text("{}")
    assert cr.sync(tmp_path / "run", tmp_path / "drive") == []
    (root / "last").symlink_to("000010")
    assert cr.sync(tmp_path / "run", tmp_path / "drive") == ["000010"]
