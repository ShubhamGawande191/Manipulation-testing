---
id: agent-teleop/008
status: open
opened: 2026-12-25
---
# Which demonstrations teach a small policy better, the MPC's or the script's, and which transfers?

User, 2026-12-25: explore the MPC for control and for data collection, compare it with the scripted expert, find out which transfers to
the real arm; any random objects; pick and place may be separate small policies whose generalisation is tested later.

## What others found (read 2026-12-25)
- Zhu et al. 2024 (arXiv 2412.09743, full text): demonstrations from a consistent planner teach a policy 99 % with 100 demos, from a random
  tree planner 44 % (84 % with 5000). 100 test scenes, one training run each, no intervals. The teacher's consistency mattered, not its own success.
  On hardware 18 of 20. No scripted teacher in the comparison.
- Guegan and Teo 2026 (arXiv 2606.00383, summary only): a network copying an MPC for reaching ends 2.9 cm off, because it loses the feedback at the
  end. Simulation only, no other teacher.
- Open: MPC against a plain script, same grips, on a cheap arm with lag and play.

## Set-up
- `sim/objects.py`: endless random objects. Data from five families (block, can, pebble, stick, pile), five others only for testing (gem, hammer,
  mug, bottle, letter).
- `collect.py`: both movers get the same scene, outline (with the camera's error) and grip choice. Pick and place are separate episodes; a place starts
  anywhere above the table with the thing in the jaws. Only scenes where both succeed are used, so both data sets hold the same scenes.
- `learn.py`: a small network (no pictures yet: joints, outline of the thing, goal) that predicts the next 1.6 s of commands. Same training for both.

Hypothesis: the MPC's data teach better, since it is smooth and has no waiting times that depend on something the policy cannot see.
Against it: both are equally consistent, so there is nothing to gain; or smoothness alone does it, and a filtered script would do as well.

## Gates (written before any training on this data)
Training scenes 90000-90999. Test scenes 77000-77099 (new objects of the five families) and 77100-77199 (new families), each in the training twin and
in the `shifted` twin (friction, grip force, motor lag, play and camera error outside the training range: a stand-in for the real arm, no proof).
400 demonstrations, 3 training runs each.
1. MPC data are better for a skill if the policy's success, pooled over the four test sets, is higher by at least 5 points and the paired 95 %
   interval (scenes resampled) excludes 0. Same rule for the script.
2. Transfer is only settled on the arm: the same comparison there, 20 placements per teacher, order shuffled, user beside it.
Tuning only on seeds 48800-48999.

## Pilot (seeds 48800-48819)
Pick: script 17/20, MPC 17/20. Place: 15/15 and 15/15. MPC slower (8.4 against 7.5 s, 10.4 against 6.6 s) and smoother (13 against 17, 7 against 15 rad/s^2).

## Also measured on the way: how wrong may the arm's height be? (pilot, cube, 6 scenes per step, seeds 48760-48765)
Elbow off by up to 1 deg (2 mm at the fingertip): 6/6, no contact with the table. -2 deg (4.5 mm too low): 6/6, up to 20 N on the table. -3 to -4 deg:
9/12, up to 42 N. +2 deg: 5/6, +3: 2/6, +4 (9 mm too high): 0/6. So the table check should bring the height error under about 3 mm before a real pick.
