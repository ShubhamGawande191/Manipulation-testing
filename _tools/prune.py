"""Find clutter in the tracked repo: candidates for removal, never removed automatically.

Usage (from the repo root):  python -I _tools/prune.py [--check] [--days N]

Reports, per category, tracked files that nothing seems to use:

- drafts:   tracks with `status: draft` whose `verdict.md` says `remove` (must go), or that have no
            verdict after N days (default 21; decide them).
- modules:  Python files under src/ that no other tracked file imports or names.
- configs:  files under config/ whose name appears in no other tracked file.
- docs:     Markdown under docs/ that no other tracked file links or names.
- root:     tracked files in the repo root outside the allow-list.
- large:    tracked files over 2 MB outside the robot mesh folders.

A hit is a lead, not a verdict: dynamic imports, CLI entry points and paths built at run time hide
real users. Read each one before deleting it (the repo-prune skill has the procedure).

`--check` exits 1 when a draft with a `remove` verdict is still in the tree (for tests and CI).
Standard library only.
"""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROOT_ALLOW = {
    "AGENTS.md",
    "CLAUDE.md",
    "CONTEXT.md",
    "README.md",
    "ledger.jsonl",  # research-harness ledger: every kept / reverted / diagnostic change
    "pyproject.toml",
    "uv.lock",
    ".gitignore",
    ".python-version",
    ".env.example",
}
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".sh",
    ".cfg",
    ".ini",
    ".txt",
    ".xml",
}
MESH_DIRS = ("src/robot_manipulator/sim/assets/",)
LARGE_BYTES = 2 * 1024 * 1024


def tracked() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    return [p for p in out if (ROOT / p).is_file()]


def corpus(files: list[str]) -> dict[str, str]:
    text = {}
    for p in files:
        if Path(p).suffix in TEXT_SUFFIXES and not p.startswith("_archive/"):
            try:
                text[p] = (ROOT / p).read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
    return text


def named_elsewhere(needles: list[str], owner: str, text: dict[str, str]) -> bool:
    return any(n in body for p, body in text.items() if p != owner for n in needles if n)


def frontmatter(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    meta: dict[str, str] = {}
    if lines and lines[0].strip() == "---":
        for line in lines[1:]:
            if line.strip() == "---":
                break
            key, _, value = line.partition(":")
            meta[key.strip()] = value.split("#", 1)[0].strip()
    return meta


def drafts(days: int) -> tuple[list[str], list[str]]:
    must_go, undecided = [], []
    for ctx in sorted((ROOT / "tracks").glob("*/CONTEXT.md")):
        meta = frontmatter(ctx)
        if meta.get("status") != "draft":
            continue
        name = ctx.parent.name
        verdict_file = ctx.parent / "verdict.md"
        verdict = (
            verdict_file.read_text(encoding="utf-8").strip().splitlines()[0]
            if verdict_file.exists()
            else ""
        )
        if verdict.startswith("remove"):
            must_go.append(f"tracks/{name}: {verdict}")
        elif not verdict.startswith("keep"):
            try:
                age = (date.today() - date.fromisoformat(meta.get("updated", ""))).days
            except ValueError:
                age = days + 1
            if age > days:
                undecided.append(f"tracks/{name}: draft for {age} days, no verdict")
    return must_go, undecided


def modules(files: list[str], text: dict[str, str]) -> list[str]:
    hits = []
    for p in files:
        if not (p.startswith("src/") and p.endswith(".py")) or p.endswith("__init__.py"):
            continue
        dotted = p.removeprefix("src/").removesuffix(".py").replace("/", ".")
        parent, _, stem = dotted.rpartition(".")
        needles = [
            dotted,
            f"from {parent} import {stem}",
            f"import {stem}",
            f"{stem}.py",
            f"/{stem}",
        ]
        rel_import = re.compile(
            rf"from \.+\w*(\.\w+)* import [^\n]*\b{re.escape(stem)}\b|from \.+{re.escape(stem)}\b"
            # multi-line form: from pkg import (\n    a,\n    stem,\n)
            rf"|from (\.+|{re.escape(parent)})\w*(\.\w+)* import \("
            rf"(?:(?!\n\))[\s\S])*\b{re.escape(stem)}\b"
        )
        if named_elsewhere(needles, p, text):
            continue
        if any(
            rel_import.search(body) for q, body in text.items() if q != p and q.startswith("src/")
        ):
            continue
        hits.append(p)
    return hits


def by_name(
    files: list[str], text: dict[str, str], prefix: str, suffixes: tuple[str, ...]
) -> list[str]:
    hits = []
    for p in files:
        if not p.startswith(prefix) or not p.endswith(suffixes):
            continue
        rel = p.removeprefix(prefix)
        folder = str(Path(p).parent)
        # A file in a sub-folder that code names (glob, or a name built at run time) counts.
        needles = [Path(p).name, rel, p] + (
            [folder + "/", f'"{Path(folder).name}"'] if folder + "/" != prefix else []
        )
        if not named_elsewhere(needles, p, text):
            hits.append(p)
    return hits


def main(argv: list[str]) -> int:
    days = int(argv[argv.index("--days") + 1]) if "--days" in argv else 21
    files = tracked()
    text = corpus(files)
    must_go, undecided = drafts(days)
    report = {
        "drafts (verdict: remove)": must_go,
        f"drafts (no verdict > {days} d)": undecided,
        "modules (no importer)": modules(files, text),
        "configs (never named)": by_name(
            files, text, "config/", (".yaml", ".yml", ".json", ".csv")
        ),
        "docs (never linked or named)": by_name(files, text, "docs/", (".md",)),
        "root (outside allow-list)": [p for p in files if "/" not in p and p not in ROOT_ALLOW],
        "large (> 2 MB)": [
            p
            for p in files
            if not p.startswith(MESH_DIRS) and (ROOT / p).stat().st_size > LARGE_BYTES
        ],
    }
    total = 0
    for title, items in report.items():
        print(f"## {title}: {len(items)}")
        for item in items:
            print(f"  {item}")
        total += len(items)
    print(f"{len(files)} tracked files, {total} candidates")
    if "--check" in argv and must_go:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
