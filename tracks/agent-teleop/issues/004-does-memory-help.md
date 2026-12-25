---
id: so101-lab/agent-teleop/004
status: closed
track: agent-teleop
opened: 2026-12-24
---
# Do notes from earlier episodes help the agent when the twin is wrong?

User, 2026-12-24: with a good harness and memory an agent should at some point need no human. Cheapest test, in the twin: make
something wrong, do not tell the driver, compare the scripted rule, an agent, and an agent with notes.

Tuning scenes (48400-48407, 8 each): the rule fails only with the nudged camera. A slippery cube (friction 0.08, a fifth of the
grip force) and a cube pushed 32 mm just before the grasp: 8 of 8. So agents run only on the camera fault.

- Fault: workspace camera 28 mm from where its calibration says. Pixels to mm are then 28 mm off, the same everywhere.
- Hypothesis: notes save the search, so fewer arm commands and no fewer successes.
- Strongest alternative: the note is only a calibration offset, which a few lines of code could estimate. And a note can be out of
  date: then it may do harm.

## Gates (written before any agent ran)
`memory_study.py`. Fresh agents, one model, one episode each, no knowledge of the fault, at most 40 arm commands.
Two learners (2 scenes each) write notes: one with this camera, one with the camera nudged the opposite way. Then 6 new
scenes (73010-73015), all with this camera, three arms on the same scenes: no notes, right notes, out-of-date notes.
- Notes help: right notes win at least as many scenes, and use fewer commands than no notes in 6 of 6 (sign test p = 0.03).
- Notes harm when out of date: fewer scenes won than without notes, or more commands in 6 of 6.
- Anything else: not shown. n = 6 finds only large effects.

Added after 1 of 18 test runs, before any comparison: only commands the arm carried out count (from the log), not mistyped ones.
From scene 73012 on no video is rendered during moves (waiting time only; the same for all arms of a scene).

Added after the 18 agent runs, before this check: is the note only a number? The scripted rule gets the offset from the notes
(+18, +21 mm) and nothing else, camera fault, 40 scenes. At least 90 %: the number is enough on this task.

## Result (2026-12-24, twin only)
**Right notes help: fewer arm commands in 6 of 6 scenes. Out-of-date notes did no measurable harm. But success did not change
(every agent placed every cube), and the useful part of the note is one number that plain code uses just as well.**

| camera fault, 6 scenes each | placed | arm commands | error mm |
|---|---|---|---|
| agent, no notes | 100 % [61-100] (n=6) | 14 15 15 16 22 22 | 1.4 to 11.0 |
| agent, right notes | 100 % [61-100] (n=6) | 11 11 11 11 12 13 | 1.9 to 4.3 |
| agent, out-of-date notes | 100 % [61-100] (n=6) | 14 14 15 15 15 17 | 2.3 to 7.5 |

| scripted rule, 40 scenes (73100-73139) | placed |
|---|---|
| nothing wrong | 100 % [91-100] (n=40) |
| camera nudged | 2 % [0-13] (n=40) |
| camera nudged, given the notes' +18, +21 mm | 100 % [91-100] (n=40) |
| slippery cube | 90 % [77-96] (n=40) |
| cube pushed before the grasp | 100 % [91-100] (n=40) |

- Gate 1 passes: right minus no notes, commands -2 -3 -3 -5 -11 -11. Gate 2 (harm) is not met: out-of-date minus no notes 2 0 1 -2 -8 -7.
- All six agents with out-of-date notes saw in the wrist picture that the offset had the wrong sign, and measured it again. Right
  against out-of-date notes, 3 or 4 commands in 6 of 6: that is what the number itself is worth. Out-of-date notes also carry
  advice on the procedure, which may be why they were no worse than none.
- What the agent adds is finding an error nobody told it about: 6 of 6 without notes, where the rule gets 1 of 40. The scenes
  differ, but the gap is far larger than that can explain. So: the agent diagnoses, writes the number down, plain code does the rest.
- Cost: about 100 000 tokens and 1 to 13 minutes per cube (the slow ones on an overloaded machine).
- The slippery cube is not solved (36 of 40; 8 of 8 in tuning looked perfect). Agents were not tried on it.

Limits: the twin had no other calibration error (found later, see the correction in issue 003); one kind of agent, one fault, two note writers, n = 6, simulated pictures. The agents were told that setups have errors and to trust
what they see, so harm from old notes may be larger without that line. Smaller placing error with right notes (5 of 6 scenes) was not a gate.

To fix in the controls: the jaw direction changes during a move when `turn` is left out (five drivers were surprised by it).
Logs, notes and the key are in `runs/teleop/memory` (not in git).
