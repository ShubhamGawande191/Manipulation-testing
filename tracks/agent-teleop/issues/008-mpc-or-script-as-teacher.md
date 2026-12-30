---
id: agent-teleop/008
status: twin answered, arm open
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

### Added before any test scene was run
- Also reported, no gate: how hard the policy presses the table (`press_n`, share of runs over 20 N), since a real gripper motor pays for it; and
  both teachers themselves on the same test scenes.
- Interval: scenes are drawn again with replacement (10 000 times), each scene bringing both teachers' three policies with it. A place scene without a
  start (the script did not get the thing up) is left out for both.
- Time limits 16 s (pick) and 18 s (place), a little over the longest recording of either teacher.

## Tuning (seeds 48800-48889)
- Teachers, first version, 30 scenes: pick 29/30 both, place 28/28 script, 27/28 MPC.
- First four policies (one per skill and teacher, 40 scenes): pick 31/40 script, 34/40 MPC; place 34/35 both. The MPC's policies pressed on the table
  with up to 71 N, the script's with 0 to 1 N.
- Cause, in the teacher: the MPC measures how far the fingertip is from its command and takes it out of the next goal. When the held thing already
  stands on the table the fingertip stays above its command, the MPC took that for sag and went on lowering the command by 4 to 6 mm, and the
  hand dropped on the table when the jaws opened (integral windup). Fixed: near the table that correction may only raise the command. In the first
  439 recordings 41 % of the MPC's placements pressed with over 1 N and 13 % with over 20 N; after the fix, on 52 others, 21 % and 2 %.
- All MPC data were recorded again after the fix and every policy trained again.
- The first recording stopped at 959 of 960 episodes: simulators were not freed, a worker was killed for memory and the pool waited for it for ever.
  Now memory is cleared per episode and a dead worker is an error.

## Also measured on the way: how wrong may the arm's height be? (pilot, cube, 6 scenes per step, seeds 48760-48765)
Elbow off by up to 1 deg (2 mm at the fingertip): 6/6, no contact with the table. -2 deg (4.5 mm too low): 6/6, up to 20 N on the table. -3 to -4 deg:
9/12, up to 42 N. +2 deg: 5/6, +3: 2/6, +4 (9 mm too high): 0/6. So the table check should bring the height error under about 3 mm before a real pick.

## Result (seeds 77000-77199, run 2026-12-25)
Success of the policies, 3 per teacher, on the same scenes. "Shifted": more friction, slower motors, camera error.

| skill, objects, twin | taught by script | taught by MPC |
|---|---|---|
| pick, known kinds | 67 % | 69 % |
| pick, new kinds | 53 % | 42 % |
| pick, known kinds, shifted | 27 % | 14 % |
| pick, new kinds, shifted | 25 % | 16 % |
| place, known kinds | 100 % | 97 % |
| place, new kinds | 93 % | 89 % |
| place, known kinds, shifted | 94 % | 77 % |
| place, new kinds, shifted | 80 % | 64 % |

**Gate 1: the script teaches better, for both skills.** MPC minus script: pick -7.8 points [-11.4, -4.2] (1200 runs per teacher, 200 scenes), place
-6.8 [-9.3, -4.4] (666 runs, 171 scenes). The hypothesis (smoother data teach better) was wrong here.
Pressing over 20 N: pick 36 % MPC-taught against 3 %, place 6 % against 1 %.
**Gate 2 (transfer): open.** Nothing here ran on the arm.

The teachers themselves on the same scenes, picked of 200: training twin script 178, MPC 184; shifted script 60, MPC 117. So the MPC is the better
*controller* under wrong conditions and the worse *teacher*. Likely reason, not tested: what makes it robust is the feedback it computes at every step (measured sag,
taken out of the next goal), which is a hidden state the policy does not see.

Limits: 3 training runs per teacher, and the interval covers scenes, not training runs. Place scenes start with the script's pick, so few exist in the
shifted twin (51), and only those the script could pick. The MPC used here pressed on the table (issue 011); a better one may teach better.
On the way one MPC pick (77098) never ended; fixed in `2f7babc` before the rest ran. It concerned only a teacher's run; the other 199 were unchanged.
