---
name: repo-prune
description: >-
  Keep the public GitHub repo free of clutter: find tracked files nothing uses (orphan modules,
  configs, docs, root files, large files) and drafts whose verdict is `remove`, check each by hand,
  then delete them in one reviewed commit. Triggers: clean up the repo, prune, remove unused code,
  declutter, after a draft is rejected, before a push or release. Tool: `python -I _tools/prune.py`.
  Anti-keywords: deciding whether a draft is worth keeping (draft-verifier), result folders under
  runs/ (gitignored, not on GitHub).
---

# Repo prune

The repo is public, so everything tracked is part of the user's profile. Clutter goes; nothing goes
without a reason written in the commit.

## Procedure

1. `python -I _tools/prune.py` lists candidates per category. It only reports.
2. Check every hit before deleting; the tool cannot see:
   - `python -m robot_manipulator.x` entry points and `[project.scripts]` in `pyproject.toml`;
   - files loaded by glob or a name built at run time (it counts a named parent folder as use);
   - assets a skill or a person uses by hand (ask if unsure).
3. Classify each hit: **delete** (dead, superseded, one-off probe), **keep** (add the missing
   reference: a README line, a test, a link, so the tool stops flagging it), or **ask** (only the
   user knows: demos, hardware diagnostics).
4. Drafts with a `remove` verdict always go: `git rm -r tracks/<name>` plus any code, config and
   tests the draft added (its `verdict.md` lists them). Re-run `python -I _tools/index.py`.
5. Before committing: `python -I _tools/links.py`, `python -I _tools/prune.py --check`,
   `uv run pytest -q`, `uv run ruff check .`.
6. One commit per prune: `chore(prune): remove <what>` with one line per file and why.
   History keeps everything; a deleted file is one `git checkout <sha>^ -- path` away.

## Rules

- Never prune `third_party/`, `.colony/tasks.private.yaml` or `.env` (gitignored, private).
- Do not move dead code into `_archive/`: it is still on GitHub. Delete it; git is the archive.
  `_archive/` is for documents whose history matters (old plans, retired write-ups).
- Do not delete a module only because it has no importer: CLI scripts are used by people. Decide.
