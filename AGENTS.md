# SO-101 manipulation lab

A lab for testing control methods on the SO-101 arm (Feetech STS3215 x6): direct LeRobot control, a
ROS2 bridge, a harness + MuJoCo twin, learned policies, and the MiniLab 3 keyboard task. Layout follows
ICM (numbered stages, one contract per working folder, state on disk). Code lives in `src/`.

## Where to go

| You want to | Read |
|---|---|
| See the lab pipeline and what is active | `CONTEXT.md` |
| Units, joint order, control paths, hardware, sim | `_shared/conventions.md` (load before touching joints) |
| Run one step of the pipeline | `stages/NN_*/CONTEXT.md` |
| Work on a research track | `tracks/<track>/CONTEXT.md` (catalog: `tracks/_index.md`) |
| Look up a procedure | `.claude/skills/so101-concepts/SKILL.md` (hub; routes to the others) |
| Find a past result or lesson | `docs/LAB-NOTEBOOK.md`, `docs/DIGITAL-TWIN-RUNBOOK.md` |
| See what was tried, kept or reverted (and open issues) | `ledger.jsonl`, `tracks/<track>/issues/` (written by the research-harness CLI) |
| See or update the to-do list | `.colony/tasks.yaml` |
| Start a new stage, track or check | `_templates/` |
| Check links / rebuild indexes / security holes in uv.lock | `python -I _tools/links.py`, `python -I _tools/index.py`, `python -I _tools/audit.py` |
| Try a new idea (draft, test, keep or remove) / prune clutter | `.claude/skills/draft-verifier/SKILL.md`, `python -I _tools/prune.py` |
| Research loop (issues, ledger, packets, Colab, prune) | `~/Desktop/research-harness/AGENTS.md` (separate private repo) |
| Code, tests, configs | `src/robot_manipulator/`, `tests/`, `config/` |

## Commands

```bash
uv sync --extra sim --extra dev --extra midi --extra audio
uv run pytest                 # hardware tests are deselected (-m hw to run them)
uv run ruff check . && uv run ruff format .
```

## How to think (all agents)

Work like a PhD student, not a task runner, aimed at real-world deployment: every question is judged by
what it changes about how a policy performs on a real arm in real homes (clutter, lighting, people,
failures), not by sim scores alone. Before building, ask: what is the open question, what
would change our mind, and what is the cheapest experiment that answers it? State the hypothesis and
the strongest alternative explanation; look for the confound (data size, compute, seeds, eval leak)
before believing a gain. Prefer a different angle over a bigger version of the same thing, and say
what the result would mean for the field, not only for this repo. Literature before experiments:
someone has usually studied it. Find the studies (GitHub issues first, then papers), read their
methods, criticise them (confounds, missing baselines, n, eval leaks), and form our hypothesis from
their gaps. Run our own experiment only for the question the literature leaves open.
Always, in every substantial task (detail: `_shared/ways-of-working.md`):
- Improve the pipeline itself (skills, tools, checks, templates) so the next robot or task is faster; test, keep or prune.
- Real fault in a framework, simulator or dataset: minimal repro, fix, test; the user sees each PR before it goes out.
- Look for public real-robot deployment data before collecting or simulating; check licence and raw episodes first.

## Hard rules

1. Live arm motion only with the operator present; torque off while the scene changes. After any abort
   (drag, voltage, stall) stop and let a person look before the next live run.
2. One process per serial port. One heavy job (training, large eval) at a time (31 GB RAM).
3. Joint arrays: radians in CMD order inside harness and sim; degrees only in `src/robot_manipulator/harness/units.py`.
4. Results carry n and a 95 % interval; compare paired on the same seeds; report negative results (`so101-experiments`).
5. Commit or push only when asked. The GitHub repo is public: private notes stay in gitignored
   `third_party/` and `.colony/tasks.private.yaml`. Never print secrets from `.env`.
6. No probe scripts in the repo root. Never reintroduce OpenClaw/CMDOP.
7. Nothing moves to the next stage until the last one's check passes (`check.md`: `pass` or `fail: <why>`).
