---
id: so101-lab/minilab/003
status: open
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
(pending)
