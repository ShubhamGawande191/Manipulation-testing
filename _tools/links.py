"""Check that links and input paths in the repo's Markdown resolve (ICM walk test).

Usage (from the repo root):  python -I _tools/links.py [--all]

- Markdown links `[text](path)` in every tracked .md file must point at an existing file or folder.
- Backticked paths in the routing files (AGENTS.md, CONTEXT.md files, stage and track contracts)
  must exist too. Placeholders (`<ts>`, `*`, `{x}`, `NN_`) and command lines are skipped.
- Paths that git ignores (`runs/`, `data/`) or that lie outside the repo (`/data/...`) exist on one
  machine only: counted, not failed, or the check is red in every fresh clone and nobody reads it.
- `--all` also checks backticked paths in every other .md file (noisy: notes quote old paths).

Exit 0 when everything resolves, 1 otherwise. Standard library only.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = ("_archive/", "third_party/", ".venv/", "runs/")
MD_LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)")
TICKED = re.compile(r"`([^`\s]+)`")
PLACEHOLDER = re.compile(r"[<>*{}$]|NN_|\.\.\.")
PATH_LIKE = re.compile(r"^[\w.\-/]+$")


def tracked_md() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return [ROOT / p for p in out if not p.startswith(SKIP_DIRS) and (ROOT / p).exists()]


def is_routing(p: Path) -> bool:
    rel = p.relative_to(ROOT).as_posix()
    return rel == "AGENTS.md" or p.name == "CONTEXT.md"


def resolves(target: str, md: Path) -> bool:
    target = target.split("#", 1)[0].split(":", 1)[0]
    if not target:
        return True
    return any((base / target).exists() for base in (md.parent, ROOT))


def is_local(target: str) -> bool:
    """On one machine only: outside the repo, or ignored by git."""
    if target.startswith("/"):
        return True
    cmd = ["git", "check-ignore", "-q", "--no-index", target]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode == 0


def candidates(md: Path, check_ticks: bool) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    in_fence = False
    for n, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for m in MD_LINK.finditer(line):
            t = m.group(1)
            if not t.startswith(("http://", "https://", "mailto:", "#")):
                found.append((n, t))
        if check_ticks:
            for m in TICKED.finditer(line):
                t = m.group(1)
                if "/" not in t or PLACEHOLDER.search(t) or not PATH_LIKE.match(t):
                    continue
                if t.startswith(("/dev/", "~", "/opt", "/home")) or "output/" in t:
                    continue
                found.append((n, t))
    return found


def main(argv: list[str]) -> int:
    check_all = "--all" in argv
    bad = local = 0
    files = tracked_md()
    for md in files:
        for n, target in candidates(md, check_all or is_routing(md)):
            if not resolves(target, md):
                if is_local(target):
                    local += 1
                    continue
                bad += 1
                print(f"{md.relative_to(ROOT)}:{n}: missing {target}")
    print(f"{len(files)} files checked, {bad} unresolved, {local} on another machine")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
