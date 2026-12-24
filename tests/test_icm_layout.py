"""The ICM layer stays walkable: contract links resolve and the track index is fresh."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", *args], cwd=ROOT, capture_output=True, text=True)


def test_contract_links_resolve():
    r = _run("_tools/links.py")
    assert r.returncode == 0, r.stdout


def test_link_check_still_catches_a_missing_file():
    code = "import sys; sys.path.insert(0, '_tools'); import links; "
    code += "print(links.is_local('runs/x'), links.is_local('src/no_such_file.py'))"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.stdout.split() == ["True", "False"], r.stderr


def test_track_index_is_fresh():
    r = _run("_tools/index.py", "--check")
    assert r.returncode == 0, r.stdout


def test_no_rejected_draft_left():
    r = _run("_tools/prune.py", "--check")
    assert r.returncode == 0, r.stdout


def test_every_stage_has_a_contract():
    stages = sorted((ROOT / "stages").iterdir())
    assert [s.name[:3] for s in stages] == ["01_", "02_", "03_", "04_", "05_"]
    for s in stages:
        text = (s / "CONTEXT.md").read_text()
        assert text.startswith(f"# {s.name} - ")
        for section in ("## Inputs", "## Process", "## Outputs", "## Check"):
            assert section in text, (s.name, section)


def test_agents_entry_is_small():
    assert len((ROOT / "AGENTS.md").read_text().splitlines()) <= 60
    assert (ROOT / "CLAUDE.md").read_text().strip() == "@AGENTS.md"
