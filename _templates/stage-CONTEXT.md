# NN_stage-name - one job in a few words

One job: <what this stage produces, in one sentence>.

## Inputs
Working (this run):
- `../NN_previous/output/check.md` (must start with `pass`)
Reference (every run):
- `<path>`
Do NOT load: <what this stage never needs>.

## Process
1. If an input is missing or empty, stop and say which.
2. <step; name the command if it is code, run from the repo root>

## Outputs
- `output/<file>`

## Check
<one concrete act by a person, a script or a small model>. First line of `output/check.md`:
`pass` or `fail: <why>`.

---
Next: `../NN_next/CONTEXT.md`.
