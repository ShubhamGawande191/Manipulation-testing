---
id: so101-lab/command-pick-place/002
status: closed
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
**`pushed` is not proven (p = 0.065) and does not become the default. Regression beats it and may go to the arm; RL may not.**
Twin only, 400 paired commands, 152 with a failed first try, `runs/retry_v2/test2`.

| arm | second try after a miss | vs `searching` | vs `pushed` | within 3 tries |
|---|---|---|---|---|
| `searching` | 109/152 = 72 % [64-78] | | +2 -9 | 380/400 = 95 % |
| `pushed` | 116/152 = 76 % [69-82] | +9 -2, p = 0.065 | | 380/400 = 95 % |
| RL | 122/152 = 80 % [73-86] | +21 -8, p = 0.02 | +16 -10, p = 0.33 | 381/400 = 95 % |
| regression | 127/152 = 84 % [77-89] | +24 -6, p = 0.001 | +17 -6, p = 0.035 | 385/400 = 96 % |

- The hypothesis holds only for empty closes: `searching` 10/23, `pushed` 17, RL 16, regression 17. After a blocked descent the
  networks do better (6/14 vs 2/14) and after a misplacement regression does (100/111 vs 95), for reasons not found yet.
- Two learned policies were compared with `pushed`; corrected for that, p = 0.07 for regression. Its lead over
  `searching` held in both tests (issue 001: +29 -6).
- In practice the gain is small: 95 vs 96 % within 3 tries and 0.6 s per command. `searching` stays the default of
  `rig cube --tries`, since it can be read and checked by hand; `--aim <file>` runs the regression.
- Full runner with photos, regression, camera about 2 cm off: 8/8 within 3 tries (hand-picked offsets, not a rate).
- Not tested: a real camera offset. If it is a few mm, the first try works and none of this matters.
