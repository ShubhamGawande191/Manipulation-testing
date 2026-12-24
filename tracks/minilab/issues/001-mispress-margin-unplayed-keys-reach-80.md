---
id: so101-lab/minilab/001
status: open
track: minilab
opened: 2026-12-15
---
# Mispress margin: unplayed keys reach 80 % of trigger in a MIDI-clean play

Opened from a number, not a hunch.

- Measured: max unplayed-key depression / trigger = 0.80 (60 bpm, 1 rad/s, nominal pose)
- Target: < 0.50 on nominal and on 10 misplaced poses (2 mm / 1 deg)
- Stage it blocks:
- Evidence (run folders, frames, logs):

## Diagnosis (2026-12-24, twin, draft keyboard geometry)
- Per note, 60 bpm, nominal pose: the push comes while the played key is near or at its stop, and it is
  always the key just below (62 under 64, 65 under 67), never the one above. Worst 0.80 (65, playing 67).
- The fingertip is domed, not an 18 mm block: in the gripper mesh it is 10 mm wide at the tip, 14.8 mm
  at 2 mm up and 18.5 mm at 5 mm up. Clearance to a neighbour at rest therefore shrinks with depth.
- Measurement defect: the audit's "42 s on neighbouring keys" counted every contact point. The time with
  at least one finger on an unplayed key is 16.8 s of 61.8 s. The 80 % figure is not affected.

## Candidate explanations (each with the cheapest distinguishing observation)
| # | explanation | predicts | cheapest check | status |
|---|---|---|---|---|
| 1 | aim off-centre towards the low notes at depth | one-sided push; moving the aim up the keyboard fixes it | shift the aim | true at the nominal pose only |
| 2 | commanded depth (4 mm past the stop) presses the wide part between the keys | shallower press fixes it | overpress 2 mm | partly; costs notes |
| 3 | fingertip too wide whatever the aim | centred aim pushes both neighbours; only a narrower tip helps | what is left after 1 and 2 | supported: `tip8` removes it |

## Gates (written before the run)
`tracks/minilab/press_margin_study.py`. Jingle Bells, 60 bpm, 1 rad/s, 6 practice passes on each keyboard.
Unit: keyboard pose, nominal + 10 misplaced (`perturb_pose` 2 mm, 1 deg, seed 0), same poses for all.
Variants: baseline (aim 0, overpress 4 mm), aim +1 mm, aim +2 mm, overpress 2 mm, aim +1 mm with
overpress 2 mm. Primary: deepest push of any unplayed key / its trigger, per pose.

- Close the issue if a variant is below 0.50 on all 11 poses with 51/51 on time and no extra note.
- Otherwise keep a variant as the default only if its push is lower than baseline on at least 9 of the 10
  misplaced poses (two-sided sign test p <= 0.02) and it loses no on-time note and adds no extra in total.
- If no variant closes the issue, explanation 3 stands and a removable slide-on tip is worth designing.

## Result, round 1: nothing kept
Per-pose push / trigger (11 keyboards; "lower / higher" pairs the 10 misplaced ones with baseline).

| variant | nominal | misplaced median (max) | below 0.50 | lower / higher | on time | extra |
|---|---|---|---|---|---|---|
| baseline | 0.80 | 0.90 (0.99) | 0/11 | - | 561/561 | 0 |
| aim +1 mm | 0.48 | 0.84 (0.96) | 1/11 | 5 / 5 | 561/561 | 0 |
| aim +2 mm | 0.74 | 0.77 (0.97) | 1/11 | 7 / 3 | 561/561 | 0 |
| overpress 2 mm | 0.56 | 0.63 (0.99) | 3/11 | 9 / 1 | 555/561 | 0 |
| aim +1, overpress 2 mm | 0.20 | 0.64 (0.99) | 4/11 | 6 / 4 | 559/561 | 0 |

- A shallower press lowers the push but misses notes, so it fails the gate. (The gate asked p <= 0.02 of a
  9/10 sign test, whose p is 0.021; the lost notes decide it either way.)
- Explanation 1 holds for the nominal keyboard only: +1 mm halves the push there. On misplaced
  keyboards the push changes side with the placement. Practice does not correct it, because a push below
  the trigger sends no MIDI.

## Gates, round 2 (written before the run)
What would remove it: knowing the keyboard's place, or a narrower tip? Same poses, song and metric.
- `registered`: the plan is given the true keyboard pose (an upper bound no real calibration reaches),
  aim +1 mm; once with overpress 4 mm and once with 2 mm.
- `tip8`: a removable tip, 8 mm wide, round, reaching 12 mm past the fingers, on the centreline of the
  closed pair. The plan does not know the misplacement. Overpress 4 mm.
- A tip is worth designing if `tip8` is below 0.50 on 11/11 with 561/561 on time and no extra, and
  `registered` is not. If both are, better registration comes first because it needs no part.

## Result, round 2: a removable tip is worth designing
| variant | nominal | misplaced median (max) | below 0.50 | on time | extra |
|---|---|---|---|---|---|
| true pose known, aim +1 mm | 0.48 | 0.47 (0.53) | 10/11 | 561/561 | 0 |
| true pose known, aim +1, overpress 2 mm | 0.20 | 0.20 (0.34) | 11/11 | 552/561 | 0 |
| `tip8`, misplacement unknown | 0.00 | 0.00 (0.00) | 11/11 | 561/561 | 0 |

- Known-input check, because 0.00 looked too good: by hand, contact should start about 10.7 - 4 = 6.7 mm off
  centre. Aimed off on purpose the tip pushes nothing at 0, +4 and +6 mm, 23 % at -4, 91 % at -6, and plays the
  neighbour at -8 and +8. So the tip is in the model and the clean window is about 1 mm off-centre.
- Limits: the simulated tip is rigid and perfectly centred. A printed one flexes, can slip, and moves the
  contact 12 mm further out. Keyboard sizes are drafts. One song, one tempo.
- Before drawing it: caliper the real fingertips (width at the tip, 2, 5 and 10 mm up; closed thickness),
  the white key width and pitch, and find the depth at which the note sounds.
- Runs: `runs/minilab_sim/press-margin-20261224.json`, `press-margin2-20261224.json`.
