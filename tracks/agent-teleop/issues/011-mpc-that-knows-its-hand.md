---
id: agent-teleop/011
status: closed
opened: 2026-12-25
---
# Does the MPC stop pressing on the table once its model holds the hand, not one point?

User, 2026-12-25: improve our own MPC.

## What is wrong (tuning seeds 48820-48829, sticks and hammers)
The MPC pressed on the table in 8 of 10 placements, the script in 2 of 10, although both command the same fingertip height. It happens while the
jaws open after the placement. The jaws of this gripper swing on an arc: half open, their ends hang about 5 mm lower than the point the planner
knows, up to 10.6 mm with the hand tilted by 10 deg. The planner only kept that point 1 mm above the table. The script escapes by luck: joint play
leaves it 1 to 3 mm too high. A calibrated, stiffer arm would lose that luck, so the script needs the same cure.

## What others do (read 2026-12-25)
CoPRE (arXiv 2609.27381, full text): contact felt from motor signals alone, by comparing them with what contact-free motion would give. On a real ARX arm it finds 74 % of
pushes, 90 % from 3.5 N on; two simpler detectors found none. Book pushing only, 45 trials per arm, not our servo. It tells after the touch; knowing the hand's shape avoids it.

## Change
1. The table limit holds for the lowest point of both fingers, at the present jaw opening.
2. Jaws and height move together: the hand rises while they open and sinks while they close, so the finger ends stay just above the table.

3. The margin under the fingers is 3 mm: over 95 poses in two twins the arm stood up to 3.1 mm lower than its encoders said (1st percentile).
4. Opening waits until the hand is up, and near the table the measured sag is no longer forgotten.

Strongest objection: the hand ends higher, so low things are missed. Success must therefore hold.

## Gates (written before any run of the changed code)
New scenes 79000-79099 (five training families) and 79100-79199 (five others), MPC before against after, pick and place, training twin, paired.
1. Runs pressing over 5 N: at least halved, pick and place pooled, 95 % interval of the paired difference excludes 0.
2. Success, pick and place pooled: the 95 % interval of the paired difference stays above -5 points.
Tuning only on seeds 48800-48899. Reported without gate: seconds, time per plan, the script on the same scenes.

A place run starts with the script's pick, so it can press before the MPC takes over. That is the same in both versions.

## Tuning (seeds 48830-48889)
Sticks and hammers, 30 scenes: pressing over 5 N in place 13 of 28 before, 3 of 28 after (one of them the script's pick); pick 1 and 0 of 30. Success the
same, 57 of 58. The training families, 30 other scenes: over 5 N 3 of 59 before, 1 of 59 after, success the same. Two presses are left that none of this
explains: the hand springs back as the thing lets go.
Also checked, seeds 48800-48819 in the shifted twin: all six "resistance" stops were real contact, four of them a finger landing on the thing. The guess that slow motors
raise false alarms was wrong. Next step there: feel, shift, try again.

## Result (seeds 79000-79199, code `4f4e8c5` against `3f0dafa`)
| | script | MPC before | MPC after |
|---|---|---|---|
| picked, of 200 | 183 | 188 | 184 |
| placed, of 168 | 164 | 161 | 161 |
| pick runs pressing over 5 N | 10 | 19 | 1 |
| place runs pressing over 5 N | 10 | 30 | 11 |
| median seconds, pick / place | 7.6 / 6.4 | 9.7 / 10.6 | 9.6 / 10.2 |

1. **Pressing: pass.** 49 of 368 runs before, 12 after: -10.1 points [-13.6, -6.9]. Over 20 N: 17 before, 5 after.
2. **Success: pass.** -1.1 points [-2.8, 0.5], above the limit of -5.
- Most of the 11 place runs left press just as hard under the script (same force in 6 of them), so they probably come from the script's pick at the start.
- The price: seven picks were lost and three won. Five of the lost ones are gems (sloping stones), where the hand now closes too high.
- Against the script the MPC is no better on success (-0.5 points [-2.7, 1.6]) and slower. Its gain is in wrong conditions (issue 008, shifted twin), not measured again
  here.
- Twin only. The MPC still may not drive the arm: planning has to fit in 20 ms first.
