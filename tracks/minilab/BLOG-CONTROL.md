# Blog plan: which control method keeps time on a cheap, springy arm?

Status: plan, 2026-12-24. No result here yet. Scope set by the user: control under mixed fast and slow
timing, wall-clock compute inside the loop, and how accurate the SO-101 can be pushed to be, twin
against real. The MiniLab is the instrument: MIDI gives a time for every note, not just pass or fail.

## The question
A note is on time if the finger arrives when it should. The time available must cover four things:

    look-ahead  >=  compute  +  command delay and servo lag  +  travel  +  spread we cannot predict

- Look-ahead is how early the controller learns the next note. With the whole score known, compute and
  constant lag can be paid in advance. With a note revealed late, they cannot.
- So the methods should separate by look-ahead, not by "classical" against "learned".

**Hypothesis.** With the score known, a timed trajectory corrected by practice is as good as any method,
and what remains is the arm's own repeatability. Feedback or learned methods win only when notes are
revealed late or the arm is disturbed, and only if their compute fits in the look-ahead.
**Strongest alternative.** Backlash and friction depend on the previous move, so the error is not
repeatable. Practice on one song then fails on another, and feedback wins even with the score known.
**What would change our mind.** Practice learned on one rhythm does not carry to a held-out rhythm with
the same key-to-key moves, while a feedback method holds up.

## What is already known (read 2026-12-24; key pages, not every appendix)
| paper | finding | what it leaves open for us |
|---|---|---|
| VLALagBench, arXiv 2611.03103 | 100 ms of latency cut one moving-target task from 71.5 % to 40.5 % (sim, n = 200); staleness hurts precision, pauses hurt continuous motion | its real SO-101 test has 5 rollouts per cell and scores success, not timing error |
| Chronos Policy, arXiv 2610.13929 | giving a policy the capture and execution times makes it robust to delay (76.4 % against 1.8 % on one sim task at up to 200 ms) | compares diffusion policies; no practised-trajectory baseline |
| Diff-ILC, arXiv 2611.01220 | on a position-commanded arm, practice cut tracking error from about 17 mm to about 1 mm by trial 3-5 (3 repeats) | an industrial arm on 0.1 Hz paths; backlash not studied |

## Step 1: what is the arm's floor? (before comparing any method)
Each rung removes one cause, so the remainder can be blamed on the next one.
| rung | measurement | separates |
|---|---|---|
| a | same command, 20 repeats, same key: spread of the MIDI onset | repeatability: no open-loop method can beat it |
| b | the same key approached from the left and from the right | backlash and friction (depends on history) |
| c | step commands at 0.5, 1.0 and (if a and b are clean) higher caps | lag and real top speed; the twin above 1 rad/s is extrapolation |
| d | first note against the 200th, with motor temperature | drift |
| e | hand presses next to the arm's, same logger | MIDI and logging jitter, so it is not blamed on the arm |

Rungs a and e come first: they are the cheapest and they bound everything after.

## Step 2: test pieces
Same few white keys throughout, so placement is not the variable. Each has a held-out variant.
1. Even notes on one key, tempo rising until notes are lost.
2. Even notes between two keys (travel added).
3. Mixed: long and short notes shuffled, same moves as 2.
4. Late reveal: piece 3 with each note revealed 1000, 500, 250 and 125 ms ahead.
5. Jingle Bells, as the readable demo.

## Step 3: methods, cheapest first
| method | corrects from | compute paid |
|---|---|---|
| timed trajectory | nothing | before playing |
| + constant lag compensation | step 1 | before playing |
| + practice from MIDI (iterative learning) | last play | between plays |
| + joint feedback trim | encoders | every tick |
| MPC on the twin | encoders and MIDI | every tick, large |
| RL (MIDI reward), ManiFlow | training | every chunk |

IK solvers are a separate small table (time per solve, error). They matter to timing only if solved live.
A learned method enters only if it is trained on data the timed trajectory also had.

## Step 4: charge wall-clock time honestly
- `SimBackend` does not advance while a policy computes, so in the twin a slow method thinks for free.
  Needed: measure each method's compute (median, p95, p99) on the bench machine, replay it as delay in
  the twin, and check against the arm.
- Fixed 2026-12-24: late ticks after a slow `act` run back to back, and the speed cap was per tick, not
  per second (150 ms of compute gave 7 times the cap). `MotionBudget` now caps by the time that has passed.
- So blocking compute costs speed. Constant far target, 50 Hz, 8-step chunk (160 ms), 1 rad/s cap,
  `FakeBackend`: average speed 0.94 at 20 ms of compute, 0.76 at 50 ms, 0.44 at 100 ms, 0.19 at 150 ms.
  This is the case for computing the next chunk while the current one plays.
- Report each method blocking and overlapped (compute the next chunk while playing this one).

## Metrics
Primary: onset error in ms, as bias (can be compensated) and spread (cannot), per play. Also notes
missed and extra, compute p95, and the push on unplayed keys in the twin (issue 001).
Unit of analysis: the play, not the note, because notes within a play share drift and placement.
Twin and arm run the same command files, paired. The sim2real result is whether the twin predicts the
**ranking** and the spread, not only the average.

## Gates
- No method comparison until rung a is measured. If two methods differ by less than that spread, the
  answer is "cannot tell".
- n is chosen from rung a's spread, before the comparison, and written in the issue.
- Live: operator present, dry run first, 1 rad/s cap, stop after any abort.
- Everything in the twin stays a hypothesis while `measured: false` in `config/minilab.yaml`.
