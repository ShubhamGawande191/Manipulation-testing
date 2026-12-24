---
id: so101-lab/agent-teleop/005
status: closed
track: agent-teleop
opened: 2026-12-24
---
# The two cameras disagree. Which one has moved?

In issue 004 every agent trusted the wrist camera, and was right only because the workspace camera was the one we moved.

- Idea: look at the same cube from several wrist turns. An error of the workspace camera stays fixed to the table; an error of the
  wrist camera turns with the gripper. So wrist estimate minus workspace estimate = a + R(turn) b, linear in a (workspace) and b
  (wrist): least squares over the turns.
- Strongest objection: the arm's own error (sag, joint offsets) also enters, and looks like either one.

## Gate (written before the runs)
`camera_check.py`, twin with motor and joint errors, new scenes 74000-74019, each with nothing moved, the workspace camera moved
28 mm, and the wrist camera moved 28 mm, in random directions. Four turns. An error counts as "moved" above 10 mm.
Right culprit (or "none") in at least 90 % of the 60, and the size and direction found within 6 mm (median) when one has moved.

## Result (2026-12-24, twin only)
**Turning the wrist tells which camera moved: 97 % [89-99] (n=60). Gate passed.**

| moved | right answer | offset found, error (median) |
|---|---|---|
| nothing | 90 % [70-97] (n=20) | |
| workspace camera, 28 mm | 100 % [84-100] (n=20) | 4.7 mm |
| wrist camera, 28 mm | 100 % [84-100] (n=20) | 1.6 mm |

- Both misses are scenes where nothing was moved but the ordinary calibration error is 11 to 13 mm: a real offset, only not ours.
- What it cannot do: the part fixed to the table is "workspace camera against arm". A wrong base joint offset or a shifted arm gives
  the same reading. To split those two, touch a known mark on the table with the fingertip.
- Before the test, on tuning scenes: cube search widened by 40 mm and the aim kept within easy reach, because a moved camera can
  show the cube where the arm cannot go. In 1 of 6 tuning scenes the cube then left the wrist view and there was no answer.
- Only sideways moves of 28 mm, no rotation of a camera, one height, clean pictures. A knocked bracket mostly rotates: a rotation looks like
  a shift at one height, so the offset found here should be used only near that height. Not tested.

Real arm: put the cube mid-table, four hovers at 75 mm, no grasp. A cheap check before every session once live moves are allowed.
