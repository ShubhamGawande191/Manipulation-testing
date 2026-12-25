---
track: command-pick-place
status: draft
stage: 03_sim-experiment
updated: 2026-12-24
---
# command-pick-place - "pick this, place it here" for objects the arm has never seen

One job: find which stage of command-driven pick and place fails (choose, localise, grasp, carry, place), and
whether learning (IL, then IL + RL) fixes that stage better than a fair scripted baseline.

## Files
- `BLOG-NOTES.md`: gates, results and mistakes, from the first day.
- `grasp_headroom.py`: paired evaluation of the existing grasp policies against scripted baselines.
- `contact_check.py`: the same grasp comparison with soft (as shipped) and rigid finger contacts.
- `bench.py`: open-table command transfer in the twin; one switch per factor (`why`, `check`, `contact`, `ladder`).
- `real_logs.py`: lag, resting error and lost grips in public SO-101 recordings, and the same measures on the twin.
- `panel_probe.py`: where the browser panel's simulated transfer works, and what a click on a tall object costs.
- Panel: `src/robot_manipulator/assistant/` (`tracks/embodied-assistant`); grasp: `tracks/rig-autoreset`.

## Current state (sim only, n = 200, 2026-12-24)
- Learned grasp `runs/rig_grasp/ppo_2M_s0` (desktop): 73 % [66-79] on seen shapes, 30 % [24-37] on unseen ones.
- Fair scripted baseline `servo` in `grasp_headroom.py`: 42 % [36-49] / 12 % [8-17]. The older 22 % script aimed wrong.
- `ppo_tilt_ft1M_s0` failed its gate; dropped.

- Finger contacts in the twin are soft: median 8 mm of sinking. With rigid ones PPO keeps 77 %, `servo` drops to 39 %.

## Black cube on the open table (sim only, 2026-12-24)
- `src/robot_manipulator/sim/envs/cube_place.py` (twin, observation, script), `src/robot_manipulator/sim/train_cube.py` (`uv run sim-cube`: demos,
  dagger, ppo, paired eval), `src/robot_manipulator/vision/cube.py` (finds the cube in one photo), `src/robot_manipulator/rig/cube.py` (one attempt, twin or real arm).
- After a miss: `src/robot_manipulator/rig/retry.py` (rules), `src/robot_manipulator/sim/train_retry.py` (`uv run sim-retry`), `rig cube --tries 3`.
- Look without moving: `uv run rig cube --place 0.25,0.05`. Live: add `--live`; it needs stages 01-03 passed and ENABLE.
- n = 200: script 96 % / 88 % (training / shifted twin), imitation 97 / 89, imitation + RL 96-97 / 80-87 and about 10 %
  faster: RL failed its gate, so the script goes to the arm first.
- Results and gates: `BLOG-NOTES.md`, from "2026-12-24: one black cube".

## Next (cube to the real arm)
0. On the desktop: `rig cube` without `--live` (does the real camera find the cube, how far off?), then read the real jaw
   angle while it holds the 24 mm cube (twin: -0.59) before any live policy.

## Next (unknown objects)
1. Scene: open table (user, 2026-12-24). Held-out set: the user's own object list, still open; the six shapes named
   `HELD_OUT` in `bench.py` were used for debugging and no longer count as a clean test.
2. Done: factor study. A narrow jaw opening plus rigid fingers is the main loss (`BLOG-NOTES.md`). The bench script with
   the true position places 86/100 seen shapes (development seeds 41000-41099, stiff fingers, friction 0.5-1.0).
3. Done: oracle ladder on eight fresh shapes, n = 200. Script 80 %, perfect location 80 %, best of 8 grips 96 %, retries
   alone 86 %. Choosing the grip is worth +9 over luck, under the 15-point gate: no training on this scene.
4. Measure the real camera's error on the table (needs the user and the camera). Above about 8 mm per axis,
   location becomes the weak stage.
5. Done: `bench.py twice`, eight new shapes, n = 200. Level jaws + flat-edge grip + second photo: 60 -> 90 %. Blind retries
   on the jaw encoder lower the rate. No training on single objects.
6. Done: `bench.py clutter`, 4 neighbours 4-30 mm away, random shapes, n = 200. Placed with no neighbour moved: 62 % unaware, 87 %
   planning jaw angle and opening around them, 91 % with neighbours removed. No training on this scene.
7. Done: `bench.py pixels` (`eyes.py`: one click, a photo, a photo of the empty table), n = 200. Placed with no neighbour moved: 86 % with perfect
   outlines, 76 % with SAM 2.1 tiny, 62 % with plain subtraction. Losses are spread over stages, none above 9 of 200: no training here.
8. The user stays in simulation for now (2026-12-24; their objects are simple). Next: a scene where scripts have no answer, so that learning has
   room. Real photos remain untested. Objects that need a strategy: `tracks/agent-teleop`.
9. Done: `bench.py touching` (`clear.py`: neighbours flush against the target), n = 100. Success 98 % without neighbours, 42 % gripping straight in, 67 %
   with a scripted push, 77 % setting neighbours aside; one of the two rules works in 89 of 100 scenes. A 5 N instead of 15 N stop costs 26 points.
   No training yet. The 89 was mostly luck (step 10).
10. Done: `bench.py both`, n = 199. A script that switches between push and set aside: 77 against 76 %, not kept as default. With 12 instead of 6 actions
    (exploratory, same scenes): 91 against 87 %, 7 points under the ceiling. No training here.
11. Done: `bench.py camera`, n = 150, new shapes, 12 actions. Switch 93 % with perfect outlines, 77 % from one click and photos (35 % if touching neighbours
    are one patch). 13 of the 30 lost scenes: the wrong object was taken for the target, mostly right after a grip. No training.
12. Done: `bench.py ask`, n = 200, new shapes. A second click from the person: 73 % never, 76 % at random moments, 80 % when unsure (0.47 clicks per scene),
    84 % at every photo, 92 % with perfect outlines. Asking helps (+7 [3.5, 11]); that the script knows when is not shown (+3.5 [-0.5, 7.5] over
    random). No training. Next: the outline itself, which is still wrong in 8 % of photos after a right click; and real photos.
