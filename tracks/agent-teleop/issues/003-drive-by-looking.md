---
id: so101-lab/agent-teleop/003
status: closed
track: agent-teleop
opened: 2026-12-24
---
# Drive the arm step by step: pick this, place it here

User, 2026-12-24: an agent should teleoperate the robot, for pick and place, on the real arm with the user beside it.

`uv run --extra sim robot-assistant --teleop`, then http://127.0.0.1:8787/teleop. A person clicks, an agent sends the same
commands (`src/robot_manipulator/assistant/teleop.py`). Look, one short move, read the reply, correct.

## Gates (written before the runs; twin with motor, friction and camera errors)
A plain rule sends the commands from the photo (`assistant/teleop_check.py`), so this tests the controls, not an agent.
- 100 new scenes, seeds 72000-72099: success at least 90 %.
- 12 scenes at the live session's cap of 0.1 rad/s, seeds 72100-72111: at least 10.
Both must pass before the controls are proposed for a supervised real trial.

## Result (2026-12-24, twin only)
- 100 of 100 [96-100], median error 2.8 mm. At 0.1 rad/s: 12 of 12 [76-100], 3.8 mm. Both gates pass.
- An agent (this chat, from the pictures and replies only) placed one cube, 3.6 mm off, first try. One scene shows that the
  controls can be driven, not how often an agent succeeds.
- The rule already gets 100 % here, so on one cube on a clear table an agent cannot show a gain. What it can add is
  correction where the twin is wrong: that needs the real arm.
- Found on the way: the first move of a session was read as resistance, because the arm sags when it takes over its
  own measured pose (now it holds still for 0.5 s first); pressing into the table stops, 40 of 40; free moves pass, 200 of 200.

## Before the first real move
`robot-assistant --live --teleop` uses `follower.supervised_session` unchanged. It refuses to start until stages 01-03 hold a
pass and the trial protocol names embodied-assistant. On the desktop, stage 02 says fail: the wrist camera bracket sits 8-10 px
from where the model draws it, and its clearance over the table is not measured. A person has to measure that.

## Correction (2026-12-24, later the same day)
The gates above say "camera errors", but the driving session never received the twin's camera and joint errors: it had perfect
calibration. Fixed (`SimScene`), with a test. Rerun on new scenes with both errors: 99 of 100 [95-100], 4.7 mm (seeds 72200-72299, one miss); at
0.1 rad/s 12 of 12 [76-100], 4.1 mm (seeds 72300-72311). Issue 004 was run before the fix: its only error was the 28 mm nudge.
