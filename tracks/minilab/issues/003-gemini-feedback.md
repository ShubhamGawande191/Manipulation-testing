---
id: so101-lab/minilab/003
status: closed
track: minilab
opened: 2026-12-23
---
# Does timing feedback let Gemini write songs the arm can play?

One earlier reply (`gemini-4-helium`, no feedback) had 61 beats instead of 64 and 7 moves too fast; the same
7 notes came out late on the twin. That reply is not part of this study.

- Hypothesis: told which moves are too fast, the model repairs them within 3 feedback rounds.
- Strongest alternatives: it fixes the listed faults and makes new ones; or it passes by writing dull
  songs (few sounds, mostly repeats), which the pass rate alone would not show.

## Gates (written before the run)
`gemini_study.py`: 5 compositions, up to 4 attempts each, at most 20 requests, 120 bpm, 64 beats, 1 rad/s.
Pass = right format and no slow move. Unit: composition.

- Keep `remix-compose` if at least 4 of 5 pass within 4 attempts and every passing song plays with all
  notes on time and no extra note on the nominal twin.
- Remove it if at most 1 of 5 passes. In between: pending, more compositions on another day.
- A composition cut off by the quota does not count for or against.
- Report first-attempt passes, faults per attempt, and for dullness: number of different sounds and share
  of repeated notes, next to the hand-written On-Call. n = 5 cannot give a narrow interval; say so.

## Result
**Keep `remix-compose`: 5 of 5 pass within 3 attempts [57-100 %], and all five play with every note on time and no extra
note on the nominal twin** (2026-12-24, `gemini-4-helium`, 12 requests, `runs/minilab_sim/gemini-20261224b`).

| song | attempts | faults per attempt | passing song on time | sounds | repeats |
|---|---|---|---|---|---|
| 0 | 3 | 63 beats and 8 slow / 8 slow / none | 60/60 | 7 | 61 % |
| 1 | 3 | 63 beats and 8 slow / 8 slow / none | 53/53 | 7 | 50 % |
| 2 | 2 | 64.5 beats / none | 64/64 | 7 | 56 % |
| 3 | 1 | none | 59/59 | 7 | 59 % |
| 4 | 3 | 60 beats and 5 slow / 5 slow / none | 57/57 | 7 | 59 % |
| On-Call, by hand | | | 58/58 | 7 | 42 % |

- First-attempt passes: 1 of 5. The feedback did the work.
- "It passes by getting dull" is not what happened: in songs 0, 1 and 4 the last repair kept every sound in order and only
  moved time from slow places to fast ones. But all five repeat a sound more often than the hand-written song (50-61 % vs
  42 %), from the first attempt on. Whether they are good songs was not measured; that needs a listener.
- Our loop wasted a round: with a wrong beat count, the slow moves were found but not reported (`compose` checks them
  only once the format is right). Songs 0, 1 and 4 each spent attempt 2 on that. Report both next time.
- Not clean: a first run died on its first reply, which was not JSON, and lost the text. Nothing was scored. The reader was
  fixed, "no JSON = failed attempt" was fixed as a rule, and the study restarted. No such reply came again, so the cause
  is unknown.
- n = 5, one model, one tempo, one theme, one day; nominal keyboard geometry, not measured on the bench. Issue 002 found
  the clean songs fragile to a misplaced keyboard; that was not tested here.
