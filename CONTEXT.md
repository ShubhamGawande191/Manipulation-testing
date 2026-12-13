# Lab pipeline

One job: take a control idea from bench to a measured result on the real arm.

```
01_bench-check -> 02_twin-calibration -> 03_sim-experiment -> 04_real-trial -> 05_report
       ^                                                             |
       +------------------- measured real failure ------------------+
```

| Stage | One job | Check |
|---|---|---|
| `stages/01_bench-check/` | prove the hardware is there and sane | `uv run bench-check` exits 0 |
| `stages/02_twin-calibration/` | keep the twin matched to this bench | `uv run calib-check` + tip error no worse than runbook §7b |
| `stages/03_sim-experiment/` | train or evaluate one change in the twin | paired eval against the incumbent, gates written before the run |
| `stages/04_real-trial/` | run the promoted candidate on the arm | operator present; per-attempt outcome logged |
| `stages/05_report/` | turn results into a notebook entry | numbers have n + 95 % CI and link their run folders |

The inner loop (03 only) runs many times per outer round. A real-trial failure goes back to 02 if the
twin disagrees with the arm, or to 03 if the policy is at fault.

## Where state lives

- Stage status: `stages/*/output/check.md` (local, gitignored, written per run).
- Heavy artifacts: `runs/<tool>/<timestamp>/` (gitignored). Stage outputs link to them.
- Track status: frontmatter of `tracks/*/CONTEXT.md`; catalog `tracks/_index.md` (generated).
- To-do list: `.colony/tasks.yaml`. Durable results: `docs/LAB-NOTEBOOK.md`.

## Folders

| Folder | Kind | Holds |
|---|---|---|
| `stages/` | sequence | the five pipeline steps, one contract each |
| `tracks/` | shelf | one folder per research track (plan, brief, write-up) |
| `docs/` | shelf | cross-track references: runbook, notebook, benchmarks, upstream bugs, blog |
| `_shared/` | factory | conventions every stage loads |
| `_templates/` | factory | blank starters for stages, tracks and checks |
| `_tools/` | factory | link check, index generator, one-off repo scripts |
| `_archive/` | dead | superseded plans kept for history; do not follow them |
| `src/`, `tests/`, `config/`, `integrations/` | product | the Python package, its tests, bench configs |
