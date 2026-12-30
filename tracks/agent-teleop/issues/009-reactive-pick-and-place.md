---
id: agent-teleop/009
status: open
opened: 2026-12-25
---
# Pick this, place it here, while somebody moves things: does a chain of small skills with checks do it?

User, 2026-12-25: more kinds of objects; if they move the object the arm should still pick it up; pick and place is the first milestone, handing
it over comes after. End to end or a behaviour-tree-like chain of small policies: left to the agent.

## Choice: a small chain, skills replaceable
`src/robot_manipulator/assistant/chain.py`. No memory of "step 3 of 5": after every skill it looks and takes the skill that fits (in the jaws -> place; not
at the goal -> pick; at the goal -> done), and a guard breaks a running skill off when its reason has gone. A skill is a script now, the MPC or a
learned policy later (issue 008). Reasons: pick and place data stay useful on their own; a failure has a name; limits stay in ordinary code.

## What others found (read 2026-12-25)
- LIBERO-MAX (arXiv 2609.36518; abstract and limitations read): something changes in the middle of the task. All 14 end-to-end policies lose 11 to 26 points, and
  asking the policy more often does not close the gap. Simulation only, one change per run.
- CALVIN-MAX (arXiv 2611.31868; abstract and limitations read): ten policies lose 4 to 10 points on the step concerned. Simulation only.
- Gap: neither has a chain with checks as a baseline.

## Set-up (`tracks/agent-teleop/reactive.py`)
Objects: the ten families of issue 008 and four wider ones: tall (to 13 cm), flat (from 5 mm), ring, and 47 scans of real household things (Google Scanned
Objects, CC-BY 4.0). Camera 10 times a second, 0.1 s late, with the scene's error; it does not see the thing while the arm hides over 40 % of it.
A person takes the thing for 0.8 s and puts it down elsewhere, at one of three moments (`approach`, `descend`, `snatch` = out of the jaws), or points
at another place while it is carried (`goal`). Drivers with the same skills: `once` (looks once), `again` (looks after every skill), `watch` (also
breaks a running skill off).

Hypothesis: `watch` keeps its success under every event. Strongest alternative: looking again after each skill is enough, and watching only saves time.

## Gates (written before the test scenes ran)
Scenes 78000-78029, all 14 families, each event with each driver.
1. Reactive: `watch` with an event loses at most 10 points against `watch` without one, pooled over the four events.
2. `watch` earns its place over `again` only with more success (paired over scenes, 95 % interval excludes 0) or at least 5 s less (median, scenes both win).
3. Milestone "pick this, place it here" in the twin: at least 90 % without an event. Real arm: not claimed.
Tuning only on seeds 48900-48999.

## Limits of this test
The person never touches the arm and the twin has no hand in it. On the bench rule 1 (AGENTS.md) still says torque off while the scene changes, so moving the
object by hand while the arm runs is not allowed yet. That is the user's decision, and needs a hand check and a speed limit first.

## Result (seeds 78000-78029, code `e66906e`)
| picked and placed, of 30 | nobody interferes | taken while it comes | taken as it closes in | taken out of the jaws | place moved |
|---|---|---|---|---|---|
| `once` | 20 | 0 | 0 | 0 | 0 |
| `again` | 25 | 24 | 25 | 24 | 23 |
| `watch` | 25 | 23 | 23 | 24 | 26 |

1. **Reactive: pass.** `watch` loses 3.3 points to the events (80.0 against 83.3 %). The interval, -15.8 to +10.0, does not exclude a loss over 10.
2. **Watching: pass, by time only.** Success is the same as `again` (difference 0.0 points [-4.2, 4.2]); it is 7.0 s faster [5.7, 10.1]. So the strongest
   alternative was right about success: looking again after each skill is what makes it reactive.
3. **Milestone: fail.** 83 % [66-93] without interference, 90 % asked.

- `once` cannot win once something moves; that column only shows that the events are real. In 6 scenes it lost the thing before the person came.
- 23 of the 29 failures of `watch` are gems (stones with sloping faces), 23 of 35 gem runs. Everything else together: 109 of 115. This split was made after
  seeing the data, and gems came up more often (7 of 30 scenes) than their share.
- Only one scene had a scanned thing, so this says nothing about real household shapes.

## Follow-up: scanned household things only (no gate; seeds 78100-78129, `watch`, same code)
17 of 30 [39-73 %] without interference, 17 of 30 when the thing is taken out of the jaws. So the 83 % above flatters the chain: it holds for simple shapes.
Read from the logs of the 13 failures without interference (sorted after seeing them, causes not tested one by one):
- 3 were placed standing, then fell over; 3 were put down more than 38 mm off and then lay where no grip was in reach.
- 7 never got to the goal: jaws closed on nothing, or no grip in reach. Mostly ink cartridges and boxes over 90 mm wide and 95 mm high.
- Small bottles and most toy animals and vehicles worked.

## Follow-up: grip height on the gems (tuning, seeds 48900-48914, same 15 scenes)
As now (0.42 of the height, 3 to 14 mm) 9 of 15, at 3 mm above the table 13 of 15, at 0.6 of the height 5 of 15. Low looks better, but the intervals overlap
and it is untried on the other families; the chain is unchanged until it has been tested on new scenes.
