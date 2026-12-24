---
id: so101-lab/command-pick-place/002
status: open
track: command-pick-place
opened: 2026-12-24
---
# Is one line of the rule enough to match the learned regrasp?

Issue 001 found what the networks use: fingers that close on nothing push the cube to the side it lay on.

- Hypothesis: `pushed` (search first where the cube went) closes the gap between `searching` and the learned policies.
- Strongest alternative: the networks also use size and combination of signals, and the rule stays behind.

## Gates (written before the run)
Twins, script and measures as in issue 001; new seeds 61000-61199 per twin, paired, used once. The RL and regression
files are those of issue 001.

- `pushed` becomes the default of `rig cube --tries` if, pooled, its second try beats `searching` with McNemar p < 0.05 and
  success within 3 tries is not lower on either twin.
- A learned policy goes to the arm only if it beats `pushed` on the second try, pooled, with p < 0.05.
- Otherwise the simplest rule that is not beaten stays.

## Result
(pending)
