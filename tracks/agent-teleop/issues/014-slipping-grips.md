---
id: agent-teleop/014
status: open
opened: 2026-12-25
waits_for: told against measured height on the real arm
---
# Small stones slip out of the jaws: choose the grip better, or hold them better?

User, 2026-12-25: slipping grips next. And would something like GG-CNN or AnyGrasp help, without depth, at least to filter grips? It has to be fast.

## What goes wrong
Third test of issue 012: 23 of 27 failures were closed on and slipped out, 16 of 27 gems and pebbles. First guess: `grips` sees only the outline from above, so it cannot
avoid sloping sides. Looked at contact by contact, it is something else first (twin with a perfect camera, seeds 48900-48905):
- Told 3 mm above the table, the script stops at 4 to 10 mm (training twin) and 11 to 13 mm (shifted). It stays there: friction, not lag. It says "arrived".
- The MPC takes the error out, but keeps the fingers 3 mm clear of the table in its lowest pose and calls 5 mm near enough: 8 to 13 mm.
- A stone 14 mm high is then met on its upper half, whose sides look up. Squeezing pushes it down and the hand up.
The encoders know all this. No camera is needed.

## Change
`Session.close_low` (`{"do": "grip", "close": true, "low": true}`): go down until the encoders put the fingers 2 mm above the table, close there, never more than
`LAG_STOP` (12 mm, as before) below the hand. It does not feel for the table: in the twin the push goes from 0 to 25-50 N within 2 mm. Twin only; the real arm refuses it.

## Tried on tuning seeds and dropped
- Fingers 1 mm above the table or pressed on it: holds more, but presses up to 37 N.
- Low closing in `pick` (issue 012: several tries from one look), 48340-48379, gems and pebbles, 4 tries: 22 against 24 of 40 (shifted), 33 against 33 (training). The first try
  gets better, the later ones worse, because the stone has moved and nobody looks again. `Chain` looks again.
- Another grip after a slip, same scenes: 26 against 24 and 35 against 33. Too small to tell; `Chain` does it already.
- `Chain` with the MPC, 48420-48443: 14 against 14 (shifted), 19 against 19 (training) of 24. With the script: 4 to 15 and 19 to 21. So this is for the script, the mover
  that is allowed on the real arm.

## Strongest objection
It repairs one mover in a twin whose friction we made up. On the real arm the script may stop closer, and then there is nothing to win. Measure that first: told against
measured height of a slow descent, which costs one minute with the user beside the arm.

## Gates (written before any run on these scenes)
`Chain`, script as mover, nobody interferes, `low` against `watch`, paired, 95 % interval of the difference by bootstrap over scenes.
1. Stones (gem, pebble), shifted twin, 85200-85299: interval above 0.
2. All ten families, shifted twin, 85000-85099: interval above 0.
3. All ten families, training twin, 85100-85199: interval above -3 points.
4. In 2 and 3 together not more than 5 runs more that press the table with over 5 N.
Only if all four pass does `low` become the chain's normal way for the script.

## Results of the first test (`low` for every small thing), placed of 100
| scenes | before | low | difference | press over 5 N |
|---|---|---|---|---|
| 1. stones, shifted | 11 | 46 | +35 [25, 45], 36 won, 1 lost | 2, 10 |
| 2. ten families, shifted | 59 | 66 | +7 [-2, 16], 14 won, 7 lost | 0, 3 |
| 3. ten families, training | 91 | 94 | +3 [-2, 8], 5 won, 2 lost | 10, 5 |

Gate 1 **pass**, gate 2 **fail**, gates 3 and 4 **pass**. So not the normal way as it is. Sorted by height afterwards (2, shifted): under 28 mm 31 to 43 of 62, above
28 to 23 of 38, mostly mugs. That fits the cause: a hand that stops 12 mm up meets the lower half of a thing over 28 mm anyway.

## Second test (written before it ran): low only for things under 28 mm
Same comparison, new scenes. 5. Ten families, shifted twin, 85300-85499: interval above 0. 6. Ten families, training twin, 85500-85599: interval above -3 points.
7. Not more than 5 runs more over 5 N in 5 and 6 together. If all pass, `low` becomes the chain's normal way for the script in the twin.

| scenes | before | low | difference | press over 5 N |
|---|---|---|---|---|
| 5. ten families, shifted, n 200 | 104 | 120 | +8 [2.5, 14], 26 won, 10 lost | 0, 6 |
| 6. ten families, training, n 100 | 93 | 92 | -1 [-5, 3], 2 won, 3 lost | 8, 11 |

Gate 5 **pass**, gate 6 **fail**, gate 7 **fail** (9 more). So `low` stays an option and is not the default. Gate 6 was also too tight for 100 scenes: one with
no difference at all but five changed results would hardly pass. That is a fault of the plan, not a reason to pass it.

## Would better sight of the shape help? (the GG-CNN and AnyGrasp question)
Every grip tried by brute force: 32 gems (48600-48631), 18 grips each, shifted twin with a perfect camera, fingers low. 191 of 571 grips hold, and
31 of 32 gems have at least one that does. The grip ranked first holds: at random 34 %, by outline (`grips`) 59 %, by a rule with perfect depth from above 62 %, by a rule with the
whole true shape 59 %. Depth against outline: +3 points [-9, 16]. So our rule loses little by not having depth: the half that cradles a stone faces the table, and no camera
above sees it. Limits: tuning scenes, gems only, and the depth rules are ours (slope of the sides under the pads). The step from 59 to 97 % is there to be won, by
a learned score or simply by trying the next grip.

What others did, from the papers:
| | needs | size, time | on a real arm | but |
|---|---|---|---|---|
| GG-CNN, 1804.05172 | depth | 62 k weights, 6 ms (GTX 1070) | 84 % and 92 % | nothing lower than 15 mm |
| GR-ConvNet, 1909.04810 | RGB-D, or RGB alone | 1.9 M, 20 ms | 95 % and 93 %, with depth | RGB alone only on the data set, where a grip counts when its rectangle overlaps |
| AnyGrasp, 2212.08333 | depth points | 100 + 80 ms (RTX 2060) | 93 % | table tennis rubber on the fingers; a compiled library with a key per machine, no licence file |
| OptiGrasp, 2409.19494 | RGB | ViT-B | 82 % | suction, not jaws |
| MG-Grasp, 2603.16270 | RGB, 4 views, known cameras | 2.1 s (RTX 4090) | 35 of 40 | slow; round and shiny things fail |

Their percentages cannot be compared with each other or with ours: other things, other grippers. Taken from them: nothing new to run now. `grips` already centres the jaws,
prefers the middle and checks room for the fingers, which is what AnyGrasp does after its network. GR-ConvNet's size with RGB alone is the one to try when things
lie close together or the outline misleads; it must beat `grips` on held things, not on overlap.

## What stays
- `Session.close_low`, `Chain(low=True)` and the driver `low` in `reactive.py`: optional, twin only, refused on the real arm.
- Next: measure the real height error. If the hand stops within about 3 mm of what it was told, delete all of this. If it stops 10 mm high, tune the
  hover height against the scale readings and test again.
- Larger than slipping in the shifted twin now: "closed on nothing" again and again, also on bottles (10 of 25 placed), which the height does not explain.
