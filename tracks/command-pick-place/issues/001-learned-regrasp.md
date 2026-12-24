---
id: so101-lab/command-pick-place/001
status: closed
track: command-pick-place
opened: 2026-12-24
---
# After a miss, does a learned choice of the next aim beat a simple rule?

The camera may be off by a constant, unknown offset. After a failed try the arm takes a new photo and aims again
(`rig/retry.py`). A misplaced cube shows the offset directly. An empty close or a finger on top of the cube shows only the
line it lies on, not the side.

- Hypothesis: the new photo and the encoders say more than the rule uses (a pushed cube moves away from the finger, a
  blocked tip lags), so RL finds the right side more often on the second try.
- Strongest alternatives: the side is not observable, and RL can at best match the rule; or any learner would do, and RL
  adds nothing over regression of the true offset, which the simulator knows.

## Seen before writing the gates
Seeds 43000-43179, exploratory. Of 80 commands, success within 3 tries: rule 77 on `wide` and 77 on `far`. Same try repeated:
24/32 and 14/24. Second try after a failed first one: rule about 18/22 and 38/49. The rule was improved on these seeds.

## Gates (written before any training)
Arms: `searching` (rule), RL (batch Q-learning, `sim/train_retry.py`), regression on the same data. Low-level motion: the
script, the same for all. Twins: `wide` (10 mm std offset per axis, training physics) and `far` (18 mm offset, physics never
trained on). Seeds 60000-60199 per twin, paired, used once. Training: `ring` twin, seeds from 1 000 000.
Unit: command. Primary: success on the second try among commands whose first try failed (the same ones for all arms).

- Keep RL if, both twins pooled, it is at least 10 points above the rule with McNemar p < 0.05, it is not below the rule on
  either twin, and success within 3 tries is not lower on either twin.
- Remove it if it is not above the rule. In between: pending, and the rule goes to the arm.
- "RL was needed" only if RL also beats regression with p < 0.05.
- Report time per command, and results split by what the first try showed.

## Change before the test (2026-12-24, no test seed used)
After an empty close the rule's first side was right 13 of 13 times on validation. Cause: the script aimed at the tip point,
but along the fingers a cube is caught from about -13 to +23 mm around it (567 grasps with a wrong camera), so nearly all
misses fell on one side. The script now aims 5 mm further along the fingers. All arms use it, and the training data were
collected again. The `turning` rule (jaws turned by 90 deg after a miss) lost to searching (72 vs 77 of 80 on `far`) and
was removed. Added to the final test, outside the gates: `blind` (same try again, new photo) and the script before centring
(`once` only). Gates unchanged.

## Result
**Pending by the gates: RL gains 9.95 points on the second try where 10 were required. The rule goes to the arm.** RL was
not needed either: regression on the same data does as well (6 vs 10 discordant, p = 0.45). Twin only, 400 paired commands,
191 with a failed first try, `runs/retry_v2`; 7249 corrections of training data, about 2 core-hours.

| arm | second try after a miss | vs rule | within 3 tries |
|---|---|---|---|
| same try again | 70/191 = 37 % [30-44] | +13 -91 | 294/400 = 74 % [69-78] |
| rule `searching` | 148/191 = 77 % [71-83] | | 381/400 = 95 % [93-97] |
| RL | 167/191 = 87 % [82-91] | +27 -8, p = 0.002 | 392/400 = 98 % [96-99] |
| regression | 171/191 = 90 % [84-93] | +29 -6, p = 0.0001 | 391/400 = 98 % [96-99] |

- By twin, second try: `wide` rule 45, RL 53, regression 54 of 68; `far` 103, 114, 117 of 123.
- My prediction that regression would aim between the two sides was wrong, because the side is observable. Fingers that
  close on nothing push the cube away; if it moved more than 3 mm along them, it lay on that side 95-97 % of the time. After an
  empty close: rule 9/27, RL 22/27, regression 22/27. After a blocked descent no single signal tells the side (below 62 %).
- Most of the gain over "same try again" comes from subtracting the misplacement the photo shows.
- Centring the grasp: 130 vs 124 of 200 first tries on `wide`, 77 vs 75 on `far` (+27 -19, p = 0.30): no gain shown.
- Next: the push signal as one line in the rule, issue 002.
