# 02_twin-calibration - keep the twin matched to this bench

One job: make sure the calibration, joint map, cameras and scene in the twin match the real arm.

## Inputs
Working (this run):
- `../01_bench-check/output/check.md` (must start with `pass`)
- what changed since the last pass (gripper swap, camera moved, recalibration, new fixture)
Reference (every run):
- `docs/DIGITAL-TWIN-RUNBOOK.md` (procedure + status table)
- `config/sim2real.yaml`, `config/extrinsics/`, `config/scene_bench.yaml`, `config/rig.yaml`
- `.claude/skills/digital-twin/SKILL.md`
Do NOT load: policy training code.

## Process
1. If the 01 check is missing or not `pass`, stop and say so.
2. `uv run calib-check` (calibration vs fleet stats).
3. Redo only the runbook section that matches what changed; nothing changed means steps 2 and 4 only.
4. `uv run tip-accuracy` (runbook §7b) when extrinsics or the gripper changed.
5. Update the runbook status table if a section changed.

## Outputs
- `output/check.md`: which sections were re-run, key numbers, links into `runs/`.

## Check
`calib-check` passes and the settle-trim tip error is no worse than the last run in runbook §7b
(4.9 mm median on 2026-10-20). First line `pass` or `fail: <why>`.

---
Next: `../03_sim-experiment/CONTEXT.md`.
