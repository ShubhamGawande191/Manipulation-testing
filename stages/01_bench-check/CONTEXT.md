# 01_bench-check - prove the hardware is there and sane

One job: confirm the follower, cameras and MIDI device enumerate and respond before anything moves.

## Inputs
Working (this run):
- the bench as it is now (after a reboot, replug or scene change)
Reference (every run):
- `.claude/skills/bench-check/SKILL.md`
- `config/so101.yaml`, `config/cameras.yaml`
Do NOT load: `docs/LAB-NOTEBOOK.md`, training code.

## Process
1. If `/dev/so101_follower` is missing, stop and say so (replug on a direct port, not the dock).
2. `uv run bench-check` and read every line.
3. After a replug: `uv run cam-setup` to re-lock exposure and white balance.

## Outputs
- `output/check.md`: the bench-check summary and the date.

## Check
`uv run bench-check` exits 0. Write `output/check.md` with first line `pass` or `fail: <device>`.

---
Next: `../02_twin-calibration/CONTEXT.md`.
