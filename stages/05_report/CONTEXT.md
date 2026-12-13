# 05_report - turn results into a notebook entry

One job: write what was measured so someone else can check it.

## Inputs
Working (this run):
- `../03_sim-experiment/output/result.md`, `../04_real-trial/output/attempts.md`
Reference (every run):
- `.claude/skills/so101-experiments/SKILL.md` (reporting rules, no hype)
- `docs/LAB-NOTEBOOK.md` (existing style)
Do NOT load: raw run folders beyond what a number needs.

## Process
1. If either input is missing, stop and say which.
2. Add a dated section to `docs/LAB-NOTEBOOK.md`: question, setup, n, result with 95 % CI, paired
   comparison, failures, own protocol bugs, next step.
3. Update the track's `CONTEXT.md` (status, incumbent, next step) and `.colony/tasks.yaml`.
4. `python -I _tools/index.py` to refresh `tracks/_index.md`.

## Outputs
- the notebook section, the updated track contract.

## Check
`python -I _tools/links.py` passes and every number in the entry has n and an interval.
First line of `output/check.md`: `pass` or `fail: <why>`.
