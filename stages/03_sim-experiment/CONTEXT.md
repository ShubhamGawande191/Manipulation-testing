# 03_sim-experiment - train or evaluate one change in the twin

One job: test exactly one change (data, reward, DR, recipe, controller) against the incumbent in sim.

## Inputs
Working (this run):
- `../02_twin-calibration/output/check.md` (must start with `pass`)
- the track's current incumbent and the change, from `tracks/<track>/CONTEXT.md`
Reference (every run):
- `.claude/skills/so101-experiments/SKILL.md` (n, intervals, paired tests, validity checks)
- `src/robot_manipulator/eval/stats.py` (`wilson`, `mcnemar_p`, `bootstrap_ci`)
Do NOT load: real-arm motion tools.

## Process
1. If an input is missing, stop and say which.
2. Write the gates (success metric, n, seeds, keep/revert rule) into `output/plan.md` before running.
3. Re-run the incumbent on the same seeds, then the candidate (one heavy job at a time).
   Examples: `uv run sim-train-grasp ...`, `uv run harness reach --backend sim ...`, `uv run minilab-sim suite`.
4. Compare paired: k/n, Wilson 95 % CI, McNemar, gained/lost episodes.
5. Keep or revert. The record stays either way.

## Outputs
- `output/plan.md` (gates, written first), `output/result.md` (table + decision + run folders).

## Check
Script or person checks `result.md` against `plan.md`: same seeds, gates unchanged, n as planned.
First line of `output/check.md`: `pass` (candidate promoted) or `fail: <why>`.

---
Next: `../04_real-trial/CONTEXT.md` (promoted) or another 03 round (reverted).
