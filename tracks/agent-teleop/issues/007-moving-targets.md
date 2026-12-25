---
id: agent-teleop/007
status: open
opened: 2026-12-25
---
# Does the MPC pay off when the target moves while the arm moves?

Two cases, both on a circle of 40 mm radius at 20 mm/s (it stays on the table, and a straight prediction goes wrong by about 20 mm in 2 s):
- **"here" moves**: the point to place on moves until the cube is let go. The driver gets it as a pointed pixel, 10 times a second, 0.1 s late.
- **"this" moves**: the cube slides until a finger touches it. The driver only has the camera pictures.

Three movers with the same information, speeds and steps:
1. `ahead`: the waypoint rule, sent to where the target should be on arrival (constant velocity).
2. `servo`: chases the target 12.5 times a second with plain inverse kinematics. No planning, no limits known in advance.
3. `mpc`: chases the same reference with the planner of issue 006.

Hypothesis: 2 and 3 beat 1. Strongest objection to the MPC: 2 does as well, so what helps is looking again, not planning.

## Gates (written before the runs, twin with calibration errors)
- "here" moves, seeds 76000-76039: MPC places at least 36 of 40, and its error is below that of `ahead` (paired, 95 % interval of the median
  difference excludes 0).
- "this" moves, seeds 76100-76139: MPC picks and places at least 32 of 40, more scenes than `ahead` (paired).
- The planner itself earns its place only if it beats `servo` in success or error (paired). Joint acceleration is reported, not a gate.
- Secondary, where planning should have its best chance, no gate, `servo` against `mpc` on "here" moves: at 40 mm/s (seeds 76200-76239), and
  at 10 mm/s with the live cap of 0.1 rad/s (seeds 76240-76279). There also `servo_slow`, the servo sinking at 10 instead of 30 mm/s: in tuning the servo failed because sinking used up
  the joint speed it needed to follow, and one hand-set number may cure that (the lesson of issue 006).

Tuning only on seeds 48700-48799.

## Second attempt at "this" moves (written before it ran, 2026-12-25)
The first run (76100-76139) failed: `servo` and `mpc` 0 of 40. A change made after the last practice run on this case kept the chase going until the
gripper reached "closed", which lies outside the joint limit, so the arm followed the cube in its own hand. Fixed, with a test. Same gate and
movers, new seeds 76300-76339. Both runs are reported.
