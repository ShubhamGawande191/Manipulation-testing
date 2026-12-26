---
id: agent-teleop/006
status: closed
opened: 2026-12-25
---
# Does an MPC move the arm better than the waypoint rule for "pick this, place it here"?

The rule already places 99 of 100, so on an empty table an MPC can hardly win on success. What it could add: joint speed and
acceleration limits kept by construction, the sag taken out by feedback, and going around things that stand in the way.

Only the mover differs (`Session.move` against `MpcSession.move`); the pick and place steps, pictures and seeds are the same.
Strongest rival for the obstacle case: no MPC at all, the rule just carries everything higher than the obstacle.

## Gates (written before the runs, twin with calibration errors)
1. Empty table, seeds 75000-75099, paired: MPC at least 95 of 100. Report error, time and joint acceleration, better or worse.
2. At the live cap of 0.1 rad/s, seeds 75100-75119: at least 19 of 20.
3. A fixed post (20 mm wide, 70 mm high) between cube and ring, seeds 75200-75239, cube and ring at least 130 mm apart. "Clean" = placed and
   the post never touched. MPC at least 36 of 40, compared paired with the rule and with the rule that carries high.
4. One planning step below 10 ms at the 95th percentile (a control tick is 20 ms).
Tuning only on seeds 48600-48699. Changed during tuning, before any gate scene ran: the post was 100 mm high, but then the arm touched it
in its starting pose, whatever the mover. The rival carries at 100 mm.

## Result (2026-12-25, twin only)
| gate | rule | carry at 100 mm | MPC | |
|---|---|---|---|---|
| 1 empty table | 99/100 [95-100] | | 99/100 [95-100] | pass |
| 2 at 0.1 rad/s | 20/20 [84-100] | | 20/20 [84-100] | pass |
| 3 post, placed and not touched | 0/40 [0-9] | 36/40 [77-96] | 35/40 [74-95] | **fail** by one (needed 36) |
| 4 planning step, 95 % | | | 8.6 ms alone, up to 24 ms on a busy machine | pass, only when quiet |

Paired, median differences, 95 % intervals, scenes where both placed:
- Empty table, MPC minus rule: error -0.9 mm [-1.8, -0.2], time +3.9 s [3.1, 4.7], joint acceleration 15 instead of 47 rad/s^2.
- At 0.1 rad/s: time -11 s of 130 [-16, -4], error not different.
- Post, MPC minus "carry higher": no difference shown in success (1 against 2 scenes) or error, +1.9 s.

**So: an MPC is not needed for this task.** For one low post a single number (carry height) does as well as the planner. What it does buy is
smoother motion, a little accuracy, and that nobody has to choose the height.
Its five failures: 3 touch the post while closing or opening beside it (the hand is a disc to the planner, really it is wide in one direction),
1 hit it on the way to the first hover and stopped (not examined further), 1 missed the cube, as the rival did there.

Limits: the post's place is given, not seen; one post; no contact in the model; not run on the arm (`--mpc` refuses `--live`).
Where it should matter, untested: things too tall to carry over, and a cube or a "here" that moves while the arm is moving.
