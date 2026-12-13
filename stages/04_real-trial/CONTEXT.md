# 04_real-trial - run the promoted candidate on the arm

One job: measure the promoted candidate on the real arm, with the operator present.

## Inputs
Working (this run):
- `../03_sim-experiment/output/check.md` (must start with `pass`)
- `../01_bench-check/output/check.md` from today
- the trial protocol (number of attempts, reset, success rule), in `output/protocol.md`
Reference (every run):
- `.claude/skills/so101-robot-motion/SKILL.md` (dry run first, speed caps, parking)
- `.claude/skills/so101-debugging/SKILL.md` (when something misbehaves)
Do NOT load: training code.

## Process
1. If the operator has not said go for this session, stop and ask.
2. Dry run, then live. One attempt at a time; never chain a live command onto an inspection command.
3. After any abort (drag, voltage, stall): park, torque off, stop, let a person look.
4. Log each attempt: outcome, run folder, what the operator saw.

## Outputs
- `output/protocol.md`, `output/attempts.md` (one row per attempt, linked to `runs/rig/` or `runs/harness/`).

## Check
The operator confirms the attempt log. First line of `output/check.md`: `pass` (protocol completed) or
`fail: <why>`. Each failed attempt is triaged: twin mismatch -> 02, policy -> 03.

---
Next: `../05_report/CONTEXT.md`.
