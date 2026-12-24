# Ways of working (L3 reference: improving the pipeline, upstream fixes, deployment data)

Asked for by the user on 2026-12-24. `AGENTS.md` holds the one-line version; the detail lives here.

## Keep improving the agentic pipeline

The way agents work here (skills, gates, ledger, tracks, runners, templates) is a product too: it should
make the next robot, task or project faster. In every substantial task:

- Reuse first: check `.claude/skills/`, `_tools/`, `_templates/` and `tracks/` before writing a new tool.
- When a step was repeated, failed silently or needed a hand-written workaround, fix the pipeline itself:
  a check, a test, a skill edit or a small general tool, not only this one result.
- Keep task-specific values in configs, so the tool works for another arm, object or simulator.
- Same bar as any idea: say what it should improve, test it, keep it only if it helps, prune the rest
  (`draft-verifier`, `repo-prune`). Better beats more.
- End the task by noting in the track or `docs/LAB-NOTEBOOK.md` what the pipeline learned.

## Give back upstream, learn from deployment data

- **Upstream:** when a framework, simulator or dataset we use has a real fault, reduce it to a minimal
  reproduction on its latest release, search its open issues and PRs, then prepare the fix with a test. Rule
  out our own config first. Show the user every issue, comment or PR before it goes out under their name.
- **Deployment data:** before collecting or simulating, look for public real-robot data (rollouts, failures,
  interventions) that answers the question. Check who publishes it, licence, robot, control rate, units and a
  few raw episodes; do not trust the headline size. Download only the parts needed, into gitignored `data/`, and
  record source, version, licence and what we learned in the track.
- Hugging Face, most dataset hosts and vendor sites may be blocked in cloud sessions; say so and ask, do not work around it.
