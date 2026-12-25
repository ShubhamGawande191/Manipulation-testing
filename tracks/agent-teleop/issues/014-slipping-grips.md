---
id: agent-teleop/014
status: open
opened: 2026-12-25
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
