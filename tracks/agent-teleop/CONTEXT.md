---
track: agent-teleop
status: draft
stage: 03_sim-experiment
updated: 2026-12-25
---
# agent-teleop - an agent picks the strategy, tries it in the twin, and a fast controller does it

One job (user, 2026-12-24): an agent that can operate the arm for any task. One part reasons about how to grasp or move
an object, another executes quickly. It tries in simulation first, then on the real arm, works on objects it was not
trained on, and learns most from its failures.

## Now (user, 2026-12-24)
Pick this, place it here, on the real arm with the user beside it. The agent drives step by step over the same commands as
the web page: `issues/003-drive-by-looking.md`, `src/robot_manipulator/assistant/teleop.py`. Every episode is logged with
pictures, failures included, for the IL + RL work in `command-pick-place`. Pushing, stacking and the
strategy-or-search test (issue 001) wait.

Memory helps by keeping what the agent found out (a camera offset), not by better driving: `issues/004-does-memory-help.md`.
Which camera moved, by turning the wrist: `camera_check.py`, `issues/005-which-camera-lies.md`.

Planned motion instead of waypoints (twin only): `robot-assistant --teleop --mpc`, `issues/006-mpc-mover.md`.
Targets that move while the arm moves (twin only): looking again helps, planning does not. `moving_targets.py`, `issues/007-moving-targets.md`.
Things that somebody moves, takes away or wants elsewhere: a chain of small skills that looks again after each (`chain.py`, `reactive.py`,
`issues/009-reactive-pick-and-place.md`). How hard to squeeze and what not to touch: `issues/010-handle-with-care.md`.
A finger that lands on the thing: open the jaws fully and try the same spot again; cleverer ways did not help (`feel.py`, `issues/012-feel-shift-retry.md`).
Plans take 2 ms instead of 7 (`issues/013-faster-planning.md`).
Small stones slip because the hand stops too high, not because the grip is badly chosen: an optional low close, twin only (`issues/014-slipping-grips.md`).
Then: handing it over to a person (after pick and place holds on the real arm).

## Parts (the longer plan)
1. **Strategist** (slow, seconds): gets the photo and the outlines found in it, names a skill from a fixed list and its
   numbers (where, which side, which way to push). It writes a plan as data. It never sends joint commands.
2. **Rehearsal**: rebuild the scene in the bench twin, run each plan under several guesses of friction, mass and camera
   error, rank by how often it works. A judge the strategist cannot read decides success.
3. **Executor** (fast, 10-50 Hz): the scripts or policies behind each skill, with the limits of `src/robot_manipulator/rig/arm.py`.
   The strategist is called again only when a check fails (closed on nothing, blocked, not moved).
4. **Failure memory**: every try, sim and real: object outline, skill, numbers, what happened, what the twin had
   predicted. Used to pick the next plan, to train a scorer (chance of success for outline + skill), and to find where
   the twin is wrong. A plan that works in the twin and fails on the arm is the most valuable row.

Real arm: a plan goes there only through `rig` commands, operator present, ENABLE typed, an abort stops it (AGENTS.md rule 1).

## What others found (read 2026-12-24)
- **PyRUA-DataFarm** (arXiv 2611.05320): a coding agent builds the task in simulation and writes the expert. Policies trained
  on its data: 93 of 100 real trials, 84 with human teleoperation; 20 trials per task, one robot type. The same data
  with plain simulator images: 26. So their gain came from the realistic video, which our position-based control does not use.
  Worth copying: the agent cannot read the judge, and failed attempts are kept.
- **Harness design study** (arXiv 2611.34778, main text to section 5.3, conclusion and appendix J read): language models that
  output gripper poses fail (17 %), naming sub-goals for a policy works better (52 %, one benchmark). Code that runs alone and
  calls the model only after a failure is about as good as calling it at every step. Their real-robot check is mostly
  replay of recordings, so it says little about real success.
- **ASPIRE**: `docs/RESEARCH-deployment-harness.md` section 5. Act only through registered tools; a closed gripper is no proof.
- Neither paper asks what we need to know: does the language model add anything over trying many plans in a fast twin?

## What we already know
- One object on a clear table does not need this: scripts place unseen shapes at 90 % (other chat, branch magical-tesla-daasr6).
- "Best of K tries" needs a control with K tries at random, or luck looks like skill. Same try again is a baseline.
- Failures carry a signal: fingers that close on nothing push the object to the side it was on (command-pick-place 002).

## First experiment
`issues/001-strategy-or-search.md`: objects that cannot be picked straight away, so a strategy is needed.

## Knowing where things are
No large pose model: a dot, an outline, the calibrated camera and the table (`issues/002-one-dot-to-pose.md`, script
`dot_pose.py`). Works to 2.4 mm median in simulation, 76 % within 5 mm; open: which mask, and height (next: by touch).

## Not here
Grasp shapes, clutter and location on the open table: `command-pick-place`. The leader is not needed for this; its use here
is a person taking over after a failure, once it works again (`_shared/conventions.md`: currently broken).
