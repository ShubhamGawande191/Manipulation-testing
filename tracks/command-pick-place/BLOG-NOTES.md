# Notes, newest last (raw material for the blog, failures included)

## 2026-12-24: what do we have? Gates written before the run

Seen while reading the code: the scripted grasp in `sim/train_grasp.py` lifts once the *commanded* gripper angle
passes -0.3 rad. The command moves 0.25 rad per step, the jaw at most 0.2, so it lags. In a trace of one T-piece
episode the tip was 22 mm up while the jaws were still closing on air. The published 72 % vs 22 % (learned vs
scripted) may therefore compare PPO with a handicapped opponent.

Setup: rig twin with DR, start 70 mm above the detected object, success = object held 30 mm up. n = 200 seeds per
arm (10000..10199), paired, exact McNemar. CPU only. Seen objects = the five PPO trained on.

| question | arms | decision rule, fixed now | my prediction |
|---|---|---|---|
| Is the scripted baseline fair? | scripted vs the same script that waits for the jaws to stop | wait version >= +10 points and p < 0.05: it becomes the baseline everywhere | 22 % -> 50 % |
| Is the tilt candidate better? | `ppo_tilt_ft1M_s0` vs `ppo_2M_s0`, pitch cap none / 70 / 60 deg | >= +10 points at 60 deg and no worse than -5 without a cap: new incumbent; otherwise drop | passes |
| Is localisation the bottleneck? | each policy with and without detection error | >= +10 points without error: work on perception; otherwise on the grasp | +5 to +10 |
| Does the grasp transfer to new shapes? | same policies on five shapes never trained on | exploratory, no gate | PPO drops, script does not |

Strongest alternative explanation for a small PPO gain: PPO's advantage is only that it waits for contact, which one
line of script also does. Limits: one training seed per policy, a single twin, primitives only.

## 2026-12-24: results. My explanation was wrong, the baseline was still unfair

Added after the smoke run and before reading any result below: a third script, `servo`. It aims the finger pads
instead of the IK tip, cancels the arm's sag using the encoder feedback PPO also sees, and settles before closing.
Tuned with one revision on seeds 20000-20049, then frozen and run once on the registered seeds.

Success out of 200 (Wilson 95 %):

| condition | published script | + waits for jaws | + aims and settles (`servo`) | `ppo_2M_s0` | `ppo_tilt_ft1M_s0` |
|---|---|---|---|---|---|
| seen shapes | 46, 23 % [18-29] | 43, 22 % [16-28] | 85, 42 % [36-49] | 146, 73 % [66-79] | 132, 66 % [59-72] |
| pitch cap 70 deg | - | 35, 18 % [13-23] | 65, 32 % [26-39] | 126, 63 % [56-69] | 128, 64 % [57-70] |
| pitch cap 60 deg | - | 28, 14 % [10-19] | 40, 20 % [15-26] | 81, 40 % [34-47] | 91, 46 % [39-52] |
| exact detection | - | 82, 41 % [34-48] | 124, 62 % [55-68] | 159, 80 % [73-85] | 140, 70 % [63-76] |
| unseen shapes | 23, 12 % [8-17] | 22, 11 % [7-16] | 24, 12 % [8-17] | 60, 30 % [24-37] | 51, 26 % [20-32] |

Paired (only first vs only second succeeded): wait vs published 2 vs 5, p = 0.45. Servo vs wait 56 vs 14,
p = 4e-7. PPO vs servo 81 vs 20, p = 7e-10 (exact detection 56 vs 21, p = 8e-5; unseen 47 vs 11, p = 2e-6).
Tilt vs base: no cap 13 vs 27, p = 0.04; 70 deg 22 vs 20; 60 deg 29 vs 19, p = 0.19.

Gates:
- Waiting for the jaws: **failed, my hypothesis is refuted.** The early lift is real but costs nothing measurable.
  Aim and sag were the handicap. `servo` is the scripted baseline from now on; PPO's fair lead is about 30 points, not 50.
- Tilt candidate: **failed** (+5 at 60 deg, -7 without a cap). Dropped; `ppo_2M_s0` stays.
- Localisation: +20 points for the script (61 vs 22, p = 2e-5), +6 for PPO (32 vs 19, p = 0.09, under the gate). PPO
  has already learned to absorb much of the detection error. (Same target object in only 139 of 200 pairs.)
- Unseen shapes: PPO keeps less than half its rate, and gets 0/55 on a 12 mm thick stick. Part of this is not
  "generalisation": the grasp height is fixed at 12 mm above the floor, the top of the stick and slab (also 12 mm).
  Object height is not in the observation.

Not explained yet: the panel places its cube 99 % of the time, `servo` with exact detection lifts a cube 22/42. The panel
opens the jaws fully, moves slowly, has no randomisation, tray or neighbours. Until this is understood `servo` is
**not** an oracle, and "headroom for learning" is not measured. MuJoCo-unstable episodes count as failures: 12-15 of 200
on seen shapes, 40-46 on unseen ones, so the unseen column needs a rerun at the 1 ms step.
Checks: the `wait` arms rerun on a second machine gave the same outcome in 999 of 1000 episodes. One training seed per policy.

Panel (`panel_probe.py`, n = 200 marker pairs): plan 99 %, placed 99 % [96-100], median error 1 mm, but its cube is
created exactly at the marker. Geometry of a real click: the ray is intersected with the table, so clicking the top of a
24 mm object lands 6-16 mm off, 50 mm 13-36 mm, 100 mm 28-80 mm. The physical planner corrects this for its known cube
only. **For unknown objects, height is a perception output, not a detail.**
Bug fixed: the page script died at load (`stopped` read before its declaration), so the simulation controls, find-cube,
recording, encoder reads and the on-screen Stop motion button had no handlers. The Python tests never loaded the page.

## Benchmark proposal (draft, waiting for the user)

**Command** (one JSON for panel, sim and policies): `camera`, `frame_id`, `pick_px` or `pick_mask`, `place_px`, optional
`text`. Pixels, not object names or poses: it is the only input that exists for an unknown object.

**Scene:** open table (option: the tray), 1-6 objects, target and destination drawn per seed, rendered through the
calibrated workspace camera with its lens distortion. Factors changed one at a time: clutter count, spacing, lighting.
**Objects:** train and held-out sets split by shape family, not by size of the same shape, frozen before any training.

**Score each stage given that the previous one passed:** chosen (the object under the command) -> localised (centre
within 10 mm, height within 5 mm) -> grasped (30 mm lift) -> carried -> placed (within 20 mm, released, at rest);
plus neighbours moved > 10 mm. n = 200 paired seeds per arm.

**Oracle ladder:** replace one stage at a time with the true state. The gap each swap closes is the most that stage
can give, whatever we train.

| arm | choose | localise | grasp |
|---|---|---|---|
| panel as it is | click | ray to table | fixed cube |
| scripted | mask | mask + height | `servo` |
| + true pose | mask | truth | `servo` |
| + learned grasp | mask | mask + height | `ppo_2M_s0` |
| oracle | truth | truth | best grasp found by search in sim |

Go to IL when the oracle beats the scripted arm by >= 15 points on held-out objects; go to IL + RL only if IL also leaves
>= 10. If the largest gap is choose or localise, work on perception instead.

## 2026-12-24, later: the user chose the open table. The twin's fingers are soft

Looking for why the panel's cube works and the rig's does not, single episodes showed the fingers **inside** the
objects: 4-5 mm per side on a 35 mm cube, 7-8 mm on a 24 mm cube, 12 mm on a 30 mm ball. The finger geoms use
`solref 0.01` with contact `priority 1`. In MuJoCo stiffness from `solref` scales with the effective mass, and these
objects weigh 10-30 g, so the contact is a soft spring. We log penetration in the insertion study and never did here.
Priority 1 also means the finger's friction (1.0) replaces the object's: over 10 rig episodes with randomised object
friction, every grip contact used exactly 1.0. So the friction randomisation, and the "slippery objects" row of the
fake-real study, never changed the grip.

Development seeds (40000-40039, true object pose, seen shapes), stiff (`solref 0.002`) vs soft: placed 29/40 vs 13/40
(17 vs 1, p = 1e-4), median deepest contact 0.3 vs 8.4 mm.

Our own bugs on the way: (1) unused objects had contacts switched off, `mj_setConst` cached that, and later objects fell
through the table; every open-table number from before that fix is invalid and not listed. (2) I aimed at the nominal
tip height; the fingertips rise as they close, so a ball was pinched above its middle.

**Gate, written before the run** (`contact_check.py`, rig env, registered seeds 10000-10199, 1 ms step, soft vs stiff):
if `ppo_2M_s0` leads `servo` by < 10 points with stiff contacts, its lead was mostly the soft twin, and it is not the
learned grasp of the benchmark. My prediction: PPO drops by 10-20 points, `servo` rises, PPO still ahead.
Alternative explanation for a drop: PPO is simply out of its training distribution, not exploiting anything.

**Result: my prediction was wrong.** n = 200 paired, 1 ms step, PPO run on the desktop CPU, scripts in the cloud.

| | seen, soft | seen, stiff | unseen, soft | unseen, stiff |
|---|---|---|---|---|
| `ppo_2M_s0` | 154 (77 %) | 154 (77 %) | 71 (36 %) | 82 (41 %) |
| `servo` | 102 (51 %) | 78 (39 %) | 30 (15 %) | 25 (12 %) |
| `wait` | 55 (28 %) | 70 (35 %) | 31 (16 %) | 21 (10 %) |

PPO does not depend on the soft fingers (17 seeds won, 17 lost); the hand-written `servo` does (11 won, 35 lost,
p = 5e-4). PPO leads `servo` by 38 points on seen and 28 on unseen shapes with stiff fingers, so the gate keeps it.
Unstable episodes count as failures (PPO unseen stiff: 22/200), so the unseen rates are a lower bound. One training seed.
Still open: finger friction was 1.0 in all of these.

**Held-out shapes are no longer clean.** I debugged the open-table script on the slab and the can and looked at failures
of all six. They stay useful as unseen for a *trained* policy, but the script's rate on them is a development number.
The confirmatory set has to be new: the user's own object list.

Another bug of ours: the script released to a fixed 46 mm gap, so a T-piece held wider than that stayed in the jaws.

## Factor study: why 99 % on the panel and about half that on the rig? Gate before the run

`bench.py why --n 100 --seed 30000`, new seeds, true position known, one change at a time from the panel setup and from
the rig-like setup, both with the original soft fingers. A factor counts as a cause if it moves the paired rate by at
least 15 points **and** Holm-corrected p < 0.05 over the 12 comparisons. My prediction: the narrow jaw opening is the
largest single cause. Strongest alternative: no single factor does it and only the combination does (small errors that add up).

**Result: the prediction was half right, and the main cause is an interaction I had not predicted.** Placed out of 100,
paired seeds, true position known, Holm-corrected over 12 comparisons:

| change | from | to | p |
|---|---|---|---|
| panel: narrow opening | 99 | 70 | 4e-8 (passes the gate) |
| panel: randomised physics | 99 | 86 | 0.002 (under 15 points) |
| panel: 6 mm detection noise | 99 | 90 | 0.04 (under 15 points) |
| panel: size, yaw, aligned jaws, real speed, stiff fingers | 99 | 96-99 | 1 |
| rig-like: stiff fingers | 92 | 41 | 1e-14 (passes the gate) |
| rig-like: wide opening | 92 | 97 | 0.4 |

After seeing this (exploratory, same seeds): rig-like with stiff fingers **and** a wide opening places 97. So a narrow
opening costs 5 points with soft fingers and 56 with rigid ones. Mechanism: opening only 11 mm wider than the object per
side, a small aiming error lands a finger on its top edge; a soft finger sinks through and still grips, a rigid one stops.
The soft twin hid a grasp-planning error. A cheap rule follows: open wide unless neighbours forbid it.

**What this does not explain:** the rig-like arm reaches 92 here, while the real rig environment gives the script about
half. The remaining difference (tray, episode time limit, that environment's control) was not in the factor list.
All of it assumes a finger friction of 1.0 and a perfect position. My pads + trim code added 14 unreachable aborts;
most came from a sag correction asking for a point out of reach. Fixed after this run, so the row is not reported as a gain.

Bench script after the fixes, true position, stiff fingers, friction 0.5-1.0: 86/100 [78-91] on seen shapes, fresh
development seeds 41000-41099. This is a starting point for the ladder, not a result on unseen objects.
