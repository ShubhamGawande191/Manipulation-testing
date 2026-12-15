---
name: draft-verifier
description: >-
  Every new idea (the user's or Claude's: a simulator, solver, pipeline, paper method, tool) enters
  as a draft track, is tested against a stated claim and a baseline, and is kept only if the test
  shows value; otherwise it is removed. Triggers: try this paper/repo/solver, is this claim real,
  add a new sim or pipeline, evaluate a tool, keep or drop. Writes tracks/<name>/verdict.md.
  Anti-keywords: how to compute intervals and paired stats (so101-experiments), deleting files
  (repo-prune).
---

# Draft verifier

Claims in papers and READMEs are hypotheses until they reproduce here, on this hardware
(RTX 3060 laptop 6 GB, 31 GB RAM) and for this lab's tasks.

## 1. Open the draft (before running anything)

- `tracks/<name>/CONTEXT.md` from `_templates/track-CONTEXT.md` with `status: draft`.
- Write the **claim** in one line, quoted with its source (paper table, README line, URL).
- Write **what would make us keep it**: the metric, the baseline it must beat, and the margin that
  matters for us. Example: "NeDO cloth step faster than SolverVBD at equal final-position error vs a
  converged reference, on 3 scenes, n >= 20 timed steps each".
- Write the **relevance test**: which of our tasks it would serve (SO-101 twin, MiniLab, deformables,
  data generation across Newton / MuJoCo / SuperDex). A tool that works but serves nothing is `remove`.
- External code lives outside the repo (`/data/tools/review/<repo>`, its own venv); only our test
  script and results summary enter the draft.

## 2. Test

- Reproduce their own example or test first (does it run here at all?).
- Then the claim, against the baseline, paired on the same scenes or seeds, with n and a 95 %
  interval (`so101-experiments` skill). Report negative results and our own protocol bugs.
- Then the relevance test on our setup, smallest version first.

## 3. Verdict

`tracks/<name>/verdict.md`, first line exactly one of:

- `keep: <evidence in one line>` - then change `status:` to `active`, move code into `src/` with
  tests, and link it from the track.
- `remove: <why>` - then run the repo-prune skill: the draft and everything it added go.
- `pending: <what is missing>` - allowed for 21 days; `_tools/prune.py` flags it after that.

Below the first line: date, who decided, commands, run folders, numbers. The verdict is a record of
what was learned, even for `remove`: summarise it in `docs/LAB-NOTEBOOK.md` before pruning.
