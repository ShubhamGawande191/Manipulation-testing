---
id: so101-lab/minilab/002
status: closed
track: minilab
opened: 2026-12-23
---
# Does putting sounds on every other key make mispresses inaudible, at a price worth paying?

When keys trigger samples, we choose which key carries which sound. With a silent key between any two
sounds, a grazed neighbour cannot be heard. The cost is longer travel.

- Hypothesis: spaced keys remove audible wrong sounds on a misplaced keyboard before any practice.
- Strongest alternative: practice from MIDI already removes the grazes, so spacing only costs time.
- Prediction from `minilab-sim remix-layout` (100 bpm): at 1 rad/s the spaced layout is short of time on
  13 transitions (4.1 s in all), packed on 4 (0.13 s).

## Gates (written before the run)
Song `oncall`, 100 bpm, 60 notes. Unit: keyboard pose, 10 poses (`perturb_pose` 2 mm, 1 deg, seed 0), the
same for both layouts, each layout optimised by `remix-layout` at that speed cap. Learn on the nominal
keyboard (6 passes), then on each misplaced one (3 passes). Caps 1 and 2 rad/s. Clean = every note
within 30 ms and no audible extra.

- Keep spaced as the default at a cap if, after practice, it is clean on more poses than packed with a
  two-sided sign test p < 0.05.
- Otherwise keep packed. Report first-play audible extras for both either way.

## Result
Keep packed; the hypothesis is wrong in the twin (draft keyboard geometry).

Two runs of `tracks/minilab/spacing_study.py`, 10 poses each. The gates were written for the first. The
song was then changed to remove moves that were too fast, and the study repeated on the final song (58
notes, 120 bpm); that repeat is a replication on a second song, not a new test.

After practice on the misplaced keyboard:

| song | cap | layout | clean poses | on time | audible extras |
|---|---|---|---|---|---|
| draft, 100 bpm | 1 rad/s | packed / spaced | 0 / 0 of 10 | 578 / 349 of 600 | 4 / 101 |
| draft, 100 bpm | 2 rad/s | packed / spaced | 0 / 0 of 10 | 590 / 543 of 600 | 24 / 51 |
| final, 120 bpm | 1 rad/s | packed / spaced | 9 / 0 of 10 | 580 / 252 of 580 | 1 / 71 |
| final, 120 bpm | 2 rad/s | packed / spaced | 5 / 0 of 10 | 579 / 555 of 580 | 9 / 34 |

- On time: spaced worse on 10/10 poses in every row (sign test p 0.002).
- Why: longer moves are still under way when the plunge starts, so the finger lands on a key between
  two sounds or on another sound. Spacing hides grazes but creates misses.
- 2 rad/s is not better than 1 rad/s for packed (5 against 9 clean of 10): the final song already has
  time for every move at 1 rad/s, so extra speed buys nothing and adds grazes.
- First play, before practice, final song at 1 rad/s: packed 31 audible extras, spaced 66.
