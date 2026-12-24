---
id: so101-lab/agent-teleop/001
status: open
track: agent-teleop
opened: 2026-12-24
---
# Does a reasoning agent beat trying random plans in a fast twin?

- Hypothesis: with few rehearsals an agent that looks at the object proposes better plans than chance.
- Strongest alternative: the twin runs a try in under a second, so blind search over a short skill list is as good and
  the language model is decoration.
- Second doubt: a plan that wins in the twin may win only there.

## Scenes (each defeats a straight top grasp)
A flat card (slide it to the table edge); a box wider than the jaws (push it to the goal); a tall box, too wide lying down
(topple it); a cube against a wall (pull it out first); a mug-like ring (grip the rim). Three are for development, and
new sizes and two new objects are for the test.

## Arms, same skill list, same executor, same K rehearsals
1. straight grasp; 2. random plans + rehearsal; 3. agent, no rehearsal; 4. agent + rehearsal;
5. agent + rehearsal + failure memory; 6. best plan found with many tries (ceiling).
"Real" is a twin with friction, mass, servo and camera errors the rehearsal does not know.

## Gates (draft; fixed before the first test run)
Paired, n = 200 commands, new seeds, unit: command.
- Keep the strategist if arm 4 beats arm 2 at K = 4 by at least 10 points, McNemar p < 0.05. If only blind search with
  larger K is needed to catch up, report that K and its seconds.
- Keep the failure memory if arm 5 beats arm 4 by at least 5 points, p < 0.05, on objects not in the memory.
- Remove the idea of rehearsal if arm 4 does not beat arm 3.
- Before any of this: the ceiling must reach 70 % and the straight grasp stay under 30 %, or the scenes are wrong.

## Result
(pending)
