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
opening costs 5 points with soft fingers and 56 with rigid ones. Mechanism (corrected 2026-12-24: 1.6 mm per side, not 11): opening only
slightly wider than the object, a small aiming error lands a finger on its top edge; a soft finger sinks through and still grips, a rigid one stops.
The soft twin hid a grasp-planning error. A cheap rule follows: open wide unless neighbours forbid it.

**What this does not explain:** the rig-like arm reaches 92 here, while the real rig environment gives the script about
half. The remaining difference (tray, episode time limit, that environment's control) was not in the factor list.
All of it assumes a finger friction of 1.0 and a perfect position. My pads + trim code added 14 unreachable aborts;
most came from a sag correction asking for a point out of reach. Fixed after this run, so the row is not reported as a gain.

Bench script after the fixes, true position, stiff fingers, friction 0.5-1.0: 86/100 [78-91] on seen shapes, fresh
development seeds 41000-41099. This is a starting point for the ladder, not a result on unseen objects.

## 2026-12-24: one black cube on the open table. Gates written before training

The user chose: start with the black cube, get to the real arm soon, include RL. Scene: open table, 24 mm cube, any
yaw, destination anywhere in 11 x 24 cm at least 60 mm away. The policy sees one camera estimate of both points plus
its encoders (`sim/envs/cube_place.py`). Success: lifted 30 mm, put down within 15 mm, released, arm clear, in 14 s.

**Simulator faults found first, each of which would have been learned as if real:**
1. Pads sank 8 mm into a held cube: the jaw read "closed", and the cube crept out in about 4 s of carrying.
2. MuJoCo ignored the object's friction in the grip (the pads have contact priority), so earlier "slippery object"
   randomisation in `rig_grasp` never reached the grip.
3. Open question, not settled: `GRIP_TABLE` (`rig/scripted.py`) gives a 33 mm opening at -0.4 rad, the finger meshes are
   14.5 mm apart there. The one real reading (rig cube of about 35 mm, jaw -0.75) lies between them: meshes 28 mm,
   table 47 mm. Measure on the arm: close on a 24 mm and a 35 mm object and read the encoder.
4. My own loop commanded faster than the joints can move, and the sag correction wound up on the difference.
The published PPO grasp numbers above were trained with faults 1 and 2, so they need a rerun.

Script after the fixes, n = 30 each (used for tuning, not for claims): clean 30, randomised 29, shifted 25.
So on success rate there is little for learning to win on this task. What is left: time and robustness.

Arms, same network, same 600k-step interaction budget after the first 100k demo steps:
| arm | training |
|---|---|
| script | none |
| IL | 100k steps of demos |
| IL + data | 100k + 600k steps of demos (the control: is it RL, or just more experience?) |
| IL + RL | IL, then 600k steps of PPO, 3 seeds |
| RL alone | 600k steps of PPO from nothing |

Eval: seeds 50000-50199, paired, on the training twin and on `SHIFTED` (all shifts at or past the training edge).
- Use IL + RL if, in at least 2 of 3 seeds, on `SHIFTED`: +5 points over IL + data with p < 0.05, **or** 20 % less time per
  success while losing at most 3 points on both twins, against IL + data **and** against the script.
- Otherwise the simplest arm within 3 points of the best goes to the real arm first.
My prediction: IL is worse than the script (it cannot see the script's phase), more data helps a little, RL wins on
time, RL alone fails.

### Public deployment data worth downloading (found 2026-12-24, cards and paper read, episodes NOT yet opened)

| Source | What | Why for us |
|---|---|---|
| ArmnetBench rollouts ([arXiv 2611.03168](https://arxiv.org/abs/2611.03168), paper CC BY 4.0; check the dataset's own licence), `armnet/armnetbench_v01_lerobot_so101` | 3,118 rollouts of 7 policies + 600 demos on SO-101, 20 fps, 73 % failures; includes `transfer_cube` | joint targets **and** measured joints: what does a real jaw read while holding, how far does the arm lag its command |
| [so101-bowls-policy-rollouts](https://huggingface.co/datasets/ravediamond/so101-bowls-policy-rollouts), CC BY 4.0 | 69 rollouts, 9 policies, failure category and note | failure types on one arm; within-policy counts are tiny |
| [so101-bolt-insert-hil](https://huggingface.co/datasets/EdenYeager/so101-bolt-insert-hil), CC BY 4.0 | 50 demos + 100 rollouts with takeovers; policy action kept beside the human's | on-the-fly IL |
| [so101-stack-blocks-failure-correction](https://huggingface.co/datasets/vasco281204/so101-stack-blocks-failure-correction), Apache 2.0 | 126 episodes, 329 pauses | labels are model-made and unreviewed: use the recordings, not the labels |

Traps already visible: ArmnetBench successes are cut at completion and failures are not, so episode length gives the
label away; joint values are normalised per arm, so compare shapes and lags, not angles; no object positions.

### Finding: a teacher with hidden state cannot be imitated (2026-12-24)

First run, seeds 50000-50199: script 195/200 on the training twin and 167/200 on `SHIFTED`; its imitation **0/200 on both**,
although its error on the demo data looked small (mean 0.03 of full action). The script had a phase counter, timers
and an integrated sag correction. Above the cube, the same observation meant "wait" in one frame and "go down" in the
next, so the network learned the average and hovered until time ran out. More demos could not have helped: the missing
information was not in the input.

Change: the script became a pure function of the observation (a funnel: the closer to above the target, the lower the
tip may go), and the observation gained jaw speed and "has held something", both available on the real arm. A test checks
that a fresh script gives the same answer to any recorded observation. **The gates above are unchanged; the first run was
seen on the test seeds, so choices from here on use seeds 40000+, and 50000-50199 are used once more, at the end.**

What would generalise: before blaming the policy or the amount of data, ask whether the teacher's choice can be read from
the student's input at all. Human teleoperators have hidden state too; that is one reason for action chunks and history.

### Finding 2: with a teachable teacher, plain imitation still scored 0/100 (validation seeds)

It now lifted the cube in about half the tries and then froze. Same input, teacher -0.5, student 0: the input contains
the student's own last action, and in the demos the next action nearly always equals the last one. Copying it gives a
small training error; one zero output then repeats for ever, and a good demo never contains that state. Low error on
demo data says little about behaviour once the student drives.

**Amendment, written before any DAgger final score, IL + data or RL result:** both IL arms use corrections (DAgger):
the student drives, the teacher labels every state it reaches. This is possible because the teacher is a function of
the observation. Budgets stay the same: IL = 40k demo steps + 60k corrected steps; IL + data = 600k more corrected
steps; IL + RL = 600k PPO steps from the same IL policy, 3 seeds. Gates, twins and test seeds are unchanged.

Result on validation seeds 40000-40099 (tuning, not the claim), same 100k env steps in total:

| | training twin | `SHIFTED` |
|---|---|---|
| script (teacher) | 98/100 | 88/100 |
| demos only | 0/100 | 0/100 |
| 40k demo steps + 60k corrected steps | 98/100 | 90/100 (4 vs 2 against the script, p 0.69) |

By round, successes of the student alone: 0/72, 0/72, 90/107, 100/109, 101/111, 117/117.

### Final comparison (2026-12-24): RL is faster, not better, and does not pass the gate

Seeds 50000-50199, paired, n = 200 per cell, sim only. Success [95 %], median time per success, median placement error:

| arm | training twin | `SHIFTED` |
|---|---|---|
| script | 96 % [92-98], 8.8 s, 4.8 mm | 88 % [83-92], 10.5 s, 7.7 mm |
| IL (100k steps) | 97 % [94-99], 8.9 s, 4.5 mm | 89 % [84-93], 10.1 s, 8.2 mm |
| IL + data (700k) | 96 % [93-98], 8.8 s, 4.8 mm | 88 % [82-91], 10.1 s, 7.6 mm |
| IL + RL, seed 0 | 97 % [94-99], 7.7 s, 6.5 mm | **80 % [73-85]**, 9.1 s, 8.4 mm |
| IL + RL, seed 1 | 96 % [92-98], 7.7 s, 6.0 mm | 87 % [82-91], 9.1 s, 9.0 mm |
| IL + RL, seed 2 | 96 % [93-98], 7.9 s, 5.5 mm | 86 % [81-91], 9.2 s, 8.9 mm |
| RL alone (600k) | 0 % [0-2] | 0 % [0-2] |

- Gate: at least 20 % less time, or +5 points on `SHIFTED`, in 2 of 3 seeds. Got 8-13 % less time against IL + data and
  no seed better on `SHIFTED` (seed 0 worse than the script, 12 vs 30, p = 0.008). **Not passed.** By the rule the
  simplest arm within 3 points of the best goes to the real arm first: the script.
- My predictions: RL wins on time (direction right, size wrong), more data helps a little (wrong, no difference),
  RL alone fails (right), IL worse than the script (wrong once it was corrected in the loop).
- Why there was so little to win: the reward paid for speed, and the training twin was already at 96 %. RL bought speed
  with accuracy (placement error 4.8 -> 5.5-6.5 mm), and that margin is what a shifted world uses up.
- The question left for RL is where the script and its imitator **fail**: the 11 % on `SHIFTED` (a cube that slips or is
  missed, with no second look) and objects of unknown shape. Neither is reachable without new information (a second
  photo, a regrasp) or a harder training distribution. More PPO steps on this task are not the next experiment.
- Limits: one demo seed, one IL seed, 3 RL seeds, one fixed reward; the twin has never been compared with the real arm
  on this task. RL alone at 600k steps says little about RL with ten times more.
- Full runner in the twin (photo -> detection -> motion -> photo), IL policy: 8/8 at full speed, 6/6 at 40 % speed.

### What 2,499 real SO-101 recordings say about the twin (2026-12-24)

ArmnetBench v0.1 single-arm, Apache 2.0, revision 1db69c8, joints only (58 MB, no video), 20 Hz, degrees. Script:
`real_logs.py`. Other people's arms with the stock gripper and a different recording loop: lag and shape compare, jaw
angles do not. `transfer_cube` is in the bimanual release and was not used.

| target to measurement, median lag (ms) | pan | lift | elbow | wrist flex | wrist roll |
|---|---|---|---|---|---|
| real, 2,099 policy episodes | 162 | 175 | 175 | 162 | 162 |
| real, 5-95 % of episodes | 138-188 | 162-212 | 162-188 | 138-175 | 138-188 |
| training twin (n = 40) | 75 | 112 | 131 | 125 | 56 |
| training twin, 5-95 % | 38-125 | 49-175 | 49-189 | 49-188 | 25-311 |
| `SHIFTED` twin | 212 | 275 | 288 | 312 | 388 |

- **The training twin reacts too fast**, most of all in the base, where real arms lie outside its range.
- **It does not matter for this task.** New twin `fleet_lag` (4-5 delay steps; median lags 175-225 ms, so at or a little
  past the real ones), seeds 41000-41099: script 95/100, imitation 94/100, imitation + RL 95/100. No retraining for lag.
- Resting error of the arm joints, 0.25-1.4 deg median, is of the size the twin has (0.2-0.9).
- A real jaw stops dead on an object: median drift 0.2 deg over a hold in the policy episodes. The old soft twin, where
  the jaw read closed and the cube crept out, was wrong in kind, not only in degree.
- Block stacking: of 218 failed policy episodes only 81 contain a hold of 1 s or more, and 1 of those loses its grip.
  On real arms the grasp is where it fails, not the carrying. (Holds are inferred from the jaw being stopped at least
  4 deg short of its target, so thin objects can be missed.) This points the next RL question at grasping and trying again.

## Oracle ladder on fresh shapes: gate and predictions, written before the run

**Question:** on shapes never used for debugging, what holds the script back: knowing where the object is, or how to grip it?
**User's prediction:** perfect location helps more. **Mine:** perfect grasp, because a wide opening forgives a few millimetres
while the script only ever tries the short side at one height.

`bench.py ladder --n 200 --seed 60000`, paired, rigid fingers, friction 0.5-1.0, one object, eight new shape families
(`FRESH`: spool, plus, hexnut, egg, dumbbell, step, bottle, channel), frozen in the commit that adds this text.

| arm | location | grasp |
|---|---|---|
| script | image outline, height assumed 24 mm, 4 mm calibration error per axis | short side, one height |
| + perfect location | true centre and height, outline still from the image | same |
| + perfect grasp | as script | best of 8 (4 jaw angles x 2 heights), aimed at the **estimated** centre |
| + both | true | best of 8 |
| + retries only | as script | the script's grasp, 8 tries jittered by 1 mm and 2 deg |
| + location + outline | true centre, height and outline | same as script |

- **Who was right:** compare "+ perfect location" with "+ perfect grasp" on the same seeds, McNemar p < 0.05; else undecided.
- **Strongest alternative for a grasp gain:** best of 8 wins by luck. So the grasp stage counts as learnable only for what
  "+ perfect grasp" gains **over "+ retries only"**.
- **What it decides:** work on the stage that gains at least 15 points (grasp: over retries). Both: the larger first.
  Neither: no learning on this scene. Learned grasps start only if the grasp stage passes, and only with the user's go.
- **Limits known now:** the 4 mm is assumed, not measured on this camera; the mask is the simulator's, so segmentation
  mistakes are left out, and both favour the script; the best of 8 is a lower bound on a perfect grasp.

### Result: the grip, not the location; but the gate for learning is not passed

n = 200 paired, seeds 60000-60199, sim only.

| arm | placed | against the script |
|---|---|---|
| script | 80 % [73-85] | |
| + perfect location | 80 % [74-85] | +0.5 points, 13 won 12 lost, p = 1 |
| + perfect grasp (best of 8) | 96 % [92-98] | +16 [11, 21], 32 won 0 lost |
| + both | 96 % [92-98] | +16 [11, 22] |
| + retries only (luck) | 86 % [81-91] | +7 [4, 11], 14 won 0 lost |
| + location + outline | 82 % [77-87] | +3, not separable from perfect location (p = 0.2) |

- **Perfect grasp beats perfect location** by 15.5 points [10, 21], 34 vs 3 seeds, p = 1e-7. The user predicted location; the
  data say grasp. Both can still be right at a larger camera error, see below.
- **Luck is worth 7 of the 16 points.** Choosing the grip gives +9 [5, 13.5] over retries (19 vs 1, p = 4e-5): real, but under
  the 15 points set before the run. By the rule: **no training on this scene.** Without the retry arm we would have
  reported 16 points of "headroom" and started training.
- Where it is lost: `plus` 13/26 and `dumbbell` 19/32 for the script, 25/26 and 29/32 with the best grip. The other six
  shapes: 127/142. Per-shape counts are small. 159 of the 191 wins use the script's own grasp, 26 the next one tried
  (jaws turned by 45 deg); the order of trying favours that one.
- Next, cheaper than learning: a rule that picks the jaw angle from the outline, and looking again after a miss.
  It must be tested on new shapes: these eight have now been seen.

**When would location matter?** (exploratory, `bench.py blur`, script only, first 100 of the same seeds)

| camera error, sd per axis | 4 mm | 8 mm | 12 mm | 16 mm |
|---|---|---|---|---|
| script placed, of 100 | 80 | 68 | 51 | 36 |
| gain from perfect location | 0 | +12 (p = 0.01) | +29 (p = 1e-6) | +44 (p = 8e-12) |

At about 8-9 mm per axis, perfect location is worth as much as the best grip was at 4 mm (the best grip was not rerun at
the larger errors). So the answer turns on one number we have not measured: the real camera's error on the table.

**Pipeline lesson:** any "best of K" oracle needs a control with K tries of the same action, or luck is read as headroom.

## Smarter grip: level jaws, flat edges, a second look. Gate written before the run

The user chose this over measuring the camera. No learning involved. Developed only on the 20 shapes already used up
(seeds 43000-43099); the test uses eight new ones (`FRESH2`: key, tee, zigzag, tri, mushroom, pear, drum, handle), frozen in
the commit that adds this text. The only thing run on them so far is a check that they rest on the table.

**What single episodes showed first**
1. *The planner tilted the wrist for no reason.* It asked for one tool angle at the table and at the 90 mm hover. Straight
   down is reachable at the table almost everywhere, at the hover it is not. A tilted wrist puts one fingertip 12-16 mm
   above the other, so a 14 mm marker passes under it (0 of 6 in every arm). Now it approaches tilted and straightens.
2. *The jaw encoder cannot tell a thin object from nothing.* With a marker in the jaws it read -0.05 to -0.12 rad, empty -0.05.
   A second-look rule based on it let go of markers it was holding (5 of 6). Now the photo decides.
3. The camera error is one offset per episode, the same in both photos. A fresh random error per photo would have made the
   second look better for free.

**Arms:** `script`; `level` (straighten the wrist); `level + flat grip` (slide a pad pair over the outline, take the flattest
opposite edges, may grip off centre); `level + second look` (up to 3 tries, new photo after each); `level + blind retry` (up to
3 tries, only the jaw encoder, no new photo); `level + flat + second look`.

`bench.py twice --n 200 --seed 61000`, paired, 4 mm camera error, rigid fingers, one object.
- **Main question:** does the full version beat the script by at least 10 points, p < 0.05?
- **Each part is kept** if it adds at least 5 points with Holm-corrected p < 0.05: level over script, flat over level, second look over
  level. The photo is worth its time only if it also beats the blind retry.
- **What it decides:** with the full version at 90 % or more, single objects on a clear table leave too little for learning, and
  the next scene is clutter. Below 80 %, the failures are looked at as a learning problem.
- **My prediction:** level helps most, flat grip adds a little, second look adds under 5 points because most misses repeat.
- **Strongest alternative for a gain:** the rule was fitted to the development shapes. That is what the new set tests.
- Development, for reference: script 81, level 86, + flat 93, + flat + second look 95 of 100.

### Result on the eight new shapes: 60 % to 90 %, without learning

n = 200 paired, seeds 61000-61199, sim only, 4 mm camera error.

| arm | placed | median time per success |
|---|---|---|
| script | 60 % [54-67] | 18 s |
| level | 79 % [73-84] | 16 s |
| level + flat grip | 79 % [73-84] | 17 s |
| level + second look | 84 % [79-89] | 21 s |
| level + blind retry | 74 % [67-79] | 16 s |
| level + flat + second look | **90 % [86-94]** | 22 s |

- **Main gate passed:** full version over script +30 points [23, 38], 66 won 6 lost, p = 7e-14. At 90 % the rule written before
  the run says: go to clutter, not to training, on this scene.
- **Level jaws: kept.** +18.5 [12, 26], p = 1e-6. A planner fix, not a cleverer grip.
- **Second look: kept.** +5.5 [2, 9.5], p = 0.015, and +11 over blind retries. Costs about 5 s per median success.
- **Flat grip alone: fails its gate,** 16 won 16 lost. It helped in development (+7), so that part was fitted to those
  shapes. Together with the second look it does score higher than the second look alone (181 vs 169, 23 won 11 lost, p = 0.06), but
  that comparison was not planned. The full version was tested as one piece and passed as one piece.
- **Blind retries hurt:** -5.5 [-9.5, -2], p = 0.007. The jaw encoder takes a thin key for nothing and the robot lets it go
  (key 7/18 with one try, 0/18 with blind retries). Trying again without looking is worse than not trying again.
- My predictions: level helps most (right), flat adds a little (wrong), second look under 5 points (just wrong).
- Weakest shapes for the full version: tee 13/21, key 15/18. Simulated mask, one object, friction assumed.

### After a miss: look again, aim again (2026-12-24)

Full tables: `issues/001-learned-regrasp.md`, `issues/002-pushed-cube-rule.md`. Twin only.

- A camera that is 18 mm off makes the script fail 6 times in 10. The error is constant, so the first miss measures it.
- Two kinds of miss: the cube lands beside the goal (the photo shows the offset, subtract it), or the fingers catch nothing
  (only the line is known, not the side). The second kind is where learning had something to find.
- It found that empty fingers push the cube away: moved more than 3 mm along them, it was on that side 95-97 % of the time.
- RL 87 and 80 % on the second try, regression 90 and 84 %, rule 77 and 72 % (two tests, 191 and 152 misses). The simulator knows
  the true offset, so regression has a label; RL has to find it by trial. RL would be the tool where no such label exists.

## Clutter: gate written before the run

**Correction first.** I wrote that the "narrow" opening left 11 mm per side. That number came from `GRIP_TABLE` in
`rig/scripted.py`. The finger meshes, which the simulator uses, leave **1.6 mm** per side (24 mm and 35 mm cubes). The
conclusion stands and is easier to understand now; which of the two tables fits the real gripper is still not measured.

**What is known.** GRAB ([arXiv 2602.18835](https://arxiv.org/abs/2602.18835), 1,750 real grasps, UR10, planner with collision checks):
over 70 % of failures are physical contact, collisions with neighbours under 10 %. Their planner already avoids neighbours
and they score picks, so it does not say what a wide-opening gripper loses, or what it does to the things around.

**Scene:** target plus 4 neighbours, 4-30 mm free between their bounding circles, objects drawn by a generator (`random_shapes`,
1-3 parts each). Every arm has the same layout, target, destination and camera error; "alone" is that layout without neighbours.
**Already settled in development:** neighbours do not hide anything from the overhead camera (100 layouts, at least 99 % of
the target visible), so there is no "hidden" arm. This holds for objects side by side, not for piles.

| arm | |
|---|---|
| alone | the 90 % method, neighbours removed |
| 4 near | same method, does not know about neighbours |
| 4 near, true position | same, without camera error |
| plan around | also picks jaw angle and opening so that the fingers come down on free table |
| plan around, true position | same, without camera error |

`bench.py clutter --objects random:2 --n 200 --seed 62000`; development was `random:1`, seeds 44000-44059.
**Main measure: placed and no neighbour moved by more than 10 mm** (a pick that scatters the table is not a success at home).
- Plan around is kept if it beats "4 near" by at least 10 points on the main measure, p < 0.05.
- Clutter is called solved for this scene if plan around is within 5 points of "alone" (upper end of the 95 % interval of the
  loss under 10). If it loses more, the rest is the first real candidate for learning.
- Does camera error matter more once the jaws open less? Yes if true position adds at least 5 points to plan around, p < 0.05.
- My predictions: neighbours cost little on "placed" and a lot on "placed and clean"; planning recovers most of it; true
  position now helps a little (3-5 points).
- Strongest alternative for a planning gain: it only avoids damage by picking worse grips; then "placed" must fall.
- Development (n = 60): placed 87 / 83 / 80 / 90 / 88 %, placed and clean 52 / 34 / 32 / 52 / 52 of 60.
- Known fault: in 5-12 % of runs the simulator blows up while an object is pinched. Half the time step, more solver iterations,
  other cones and added inertia did not cure it. They count as failures; the comparison is repeated without those seeds.

### Result: clutter costs 29 points unseen by a plain success rate; planning around it wins back 25

n = 200 paired, seeds 62000-62199, shapes `random:2`, sim only.

| arm | placed | placed, no neighbour moved | runs that moved a neighbour (blow-ups left out) |
|---|---|---|---|
| alone | 91 % [86-94] | 91 % [86-94] | 0/189 |
| 4 near | 80 % [74-85] | **62 %** [55-68] | 45/175 |
| 4 near, true position | 86 % [81-90] | 68 % [61-74] | 47/183 |
| plan around | 88 % [83-92] | **87 %** [82-91] | 9/191 |
| plan around, true position | 91 % [86-94] | 90 % [86-94] | 3/188 |

- **Plan around: kept.** +25 points [18, 32] over "4 near", 57 won 7 lost, p = 8e-11; +19 [12, 26] without the blow-up seeds (n = 163).
  "Placed" did not fall (+8.5), so it does not avoid damage by choosing worse grips.
- **Solved for this scene by the rule set before:** 4 points under "alone", 95 % interval of the loss -0.5 to 8.5 (limit 10). No training.
- **Camera error (4 mm) still not the weak stage:** +3.5 [-1.5, 8.5], p = 0.23. Without blow-up seeds +4.3, p = 0.04: a hint, and
  under the 5 points asked for.
- Predictions: all three right this time.
- Of the 11 points lost on "placed", 7 are simulator blow-ups (25 against 11 runs). Without them the loss is 4 [1, 9].
- **What scripts now cover in simulation:** one unseen object, alone or with neighbours beside it. Not covered: piles and
  touching objects, objects that cannot be gripped as they lie, real outlines (these masks are perfect), a real camera, real friction.

## From pixels: gate written before the run

**Question.** Everything above used perfect outlines and a simulator that knows which object is which. What is left with one
click, a photo, and nothing else? The user keeps this in simulation; their own objects are simple.

**Photo** (`eyes.py`): random object colours (half of them white to black), light from a random side so that shadows fall, 6 %
brightness drift between photos, pixel noise, table just below white. The scene's own lights clip a white table and every light
object to pure white; my first numbers with that light were too low and are not used.

**Known.** `agent-teleop` issue 002: from one click SAM 2.1 tiny has a good outline among its three, but picks badly. Same here, 120
development scenes: one of the three overlaps the truth by more than 0.8 in 88-93 %, SAM's own favourite in 55-63 %. It often
takes the top face only. Rule "widest that is one solid piece and not bare table": 85 % on the 60 scenes it was tuned on, 75 %
on the 60 others.

**Found on the way: the first outline was not the weak stage, the second look was.** First version: 24 of 40 placed, against 37 with
perfect outlines. In the four cases looked at the object had been put down correctly; the script then looked for "the thing with that
colour", took a neighbour and dropped it on top. New rule, from what must be true instead of from looks: the destination was free in
the first photo, so something new there is the object; if its old place has not changed it is still there; only things that changed
are candidates. 35 of 40 on the same development scenes.

| arm | target outline | everything else |
|---|---|---|
| perfect outlines | simulator | simulator |
| empty-table difference | changed patch under the click | what changed since the empty table |
| SAM | SAM's favourite | same |
| SAM + pick | the rule above | same |

`bench.py pixels --objects random:3 --n 200 --seed 63000` (development: `random:1`, seeds 44000-44119). Main measure as before: placed
and no neighbour moved by more than 10 mm. All arms plan around neighbours, 4 mm camera error, up to 3 looks.
- **Pixels are good enough** if SAM + pick loses at most 5 points against perfect outlines and the 95 % interval of the loss ends
  below 10. If it loses more, sort the failures by stage; that stage is the candidate for learning.
- **SAM is worth its 4 seconds** if SAM + pick beats the plain difference by at least 10 points, p < 0.05.
- **The pick rule is kept** if it beats SAM's favourite by at least 5 points, p < 0.05.
- Said beforehand, not a gate: results for one-part objects (box, can, ball) apart from two- and three-part ones.
- My predictions: loss 5-8 points (so the first gate fails narrowly), SAM beats difference by 15, pick beats favourite by 5-8.
- Strongest alternative for a good result: the renders are too clean (flat colours, sharp shadows, no texture, no reflections). This
  test cannot rule that out. A bad result here would be bad news; a good one is only a permission to try real photos.

### First run: not valid, and why (random:3, seeds 63000-63199, n = 200)

Placed and no neighbour moved: perfect outlines 54 %, difference 47 %, SAM 49 %, SAM + pick 50 %. The gates are not read from this run:
even the perfect arm fell from 87 % (random:2) to 54 %. Two faults in my setup, found by asking why the *control* was bad:
- **Objects that fall over by themselves.** Two of the 16 shapes (`r3_0`, `r3_1`) are eggs standing on their tip. With the arm standing still, a
  neighbour moved more than 10 mm in 11 of 40 scenes. Sets 1 and 2 had none (0 of 40 each), so the clutter result stands.
  `stands_still` now nudges each new shape by 3 degrees in four directions and drops it if it does not come back; sets 1 and 2 are unchanged by it.
- **The arm stood in its own picture.** Parked at 1.2 rad the gripper hides 5 % of the work area; SAM then outlines the gripper. Parked at 1.7
  rad it hides nothing. (`agent-teleop` issue 002 had already said so. I should have read it as a warning for this bench.)
- In the 94 scenes without those two shapes: perfect 83 %, SAM + pick 72 % (2 won, 12 lost, p = 0.01). That loss is mostly the gripper in the picture:
  in 27 of 200 runs a later photo led to the wrong thing.
- Lesson: look at the control before the comparison. SAM + pick was "only 4 points worse" in the broken run, which passes one half of a gate.

**Second run, same arms, same gates:** `bench.py pixels --objects random:4 --n 200 --seed 65000`, arm parked at 1.7 rad. Development on `random:3`,
40 scenes: perfect 29, SAM + pick 30 clean. New prediction: loss under 5 points; the difference method 8-10 behind SAM + pick.
Validity check first: perfect outlines at least 75 %, and no scene in which something moves with the arm still.

### Second run: valid. One click and a photo cost 10 points; SAM earns its time; my pick rule does not

n = 200 paired, `random:4`, seeds 65000-65199, simulation only. Validity: control at 86 % (75 % asked), nothing drifts with the arm still (0 of 40).

| outline from | placed | placed, no neighbour moved | one-part objects | first outline good |
|---|---|---|---|---|
| simulator | 88 % [82-91] | **86 %** [80-90] | 82/89 | - |
| empty-table difference | 64 % [57-70] | 62 % [56-69] | 51/89 | 48 % |
| SAM, its favourite | 78 % [71-83] | **76 %** [69-81] | 75/89 | 79 % |
| SAM + pick rule | 78 % [72-83] | 76 % [70-81] | 71/89 | 89 % |

- **"Pixels are good enough": failed.** SAM + pick loses 9.5 points [3.5, 16] to perfect outlines, 11 won 30 lost, p = 0.004.
- **SAM over the plain difference: passed.** +13.5 [6.5, 20.5], p = 0.0003. Shadows join neighbours into one patch.
- **Pick rule: removed.** +0.5 [-4, 5.5] over SAM's favourite. It does give better outlines (89 against 79 % good) and that bought nothing: a top
  face alone is often enough to grip by. Overlap with the true outline was the wrong thing to improve. (Code: commit cae6352.)
- The 30 lost scenes: 9 simulator blow-ups, 6 a wrong object at a later look, 5 put down 20-33 mm from the goal and accepted, 3 a neighbour
  moved, 7 three missed grips with mostly good outlines. **No stage holds more than 9 of 200**, so there is nothing here worth training for.
- Predictions: loss under 5 points was wrong (9.5); difference 8-10 behind was too kind (13.5). Development on 40 seen scenes said "no loss".
- My guess that tall objects cause the near misses is not supported: median location error 5.8 mm below 25 mm height, 5.2 mm above.
- Blow-ups are 11-16 of 200 in every arm. They now cost more than any perception stage and are a fault of the simulation, not of the method.

## Touching neighbours: the plan, written before the test run

**Question.** Four boxes or cans stand flush (about 1 mm) against the target's sides, so no finger
fits. Does the arm have to make room first, and is a fixed rule enough to do it?

**What others found.** VPG (1803.09956): learned pushing + grasping clears 83 % of 11 hand-made packed
scenes, grasping alone 41 %. GAPG (2603.21195): 100 % in 30 tries per scene type in simulation, 95 to
100 % on a real arm with five tries per scene. Neither compares with a *scripted* push, neither gives an
interval, and VPG notes that its own baseline pushes objects off the table. So the gap we can fill is
the missing baseline: how far does a rule get?

**What went wrong while building it (development shapes `simple:1`, 14 scenes).**

1. Gripping straight into the cluster "worked" in 12 of 14. The tapered fingertips do slip between light
   objects, but in 3 of 9 traced scenes the arm also leaned on a neighbour with 36 to 61 N. The motors
   allow about 17 N at mid reach. Simulated success, not real success.
2. The same pressing caused the simulator blow-ups: an object pinched at its edge shoots out like a
   tiddlywink. Half the time step and stiffer objects helped; stopping the arm at 15 N helped more.
3. I nearly lowered the motor stiffness to the measured 18 N m/rad. The runbook already says why that
   is wrong: it is gear play, and an arm that soft cannot follow its own motion.
4. My first scripted push scored 3 of 14, no better than gripping straight away. Three faults of mine,
   not of pushing: it used the flared side of the gripper, which presses the object into the table and
   locks; it refused any push that touches a third object; and it only pushed at the centre, where a
   52 mm gripper always hits the target too. Off-centre pushes with the flat side: 9 of 14.

**Rules.** At most 6 actions, a new outline after each. The arm stops at 15 N on a neighbour (an ideal
guard; the real arm would have to infer it). *Grip only*; *random push* (any allowed push, for luck);
*scripted push* (the one that should free the target most if only the pushed object moves); *set
aside* (pick up a neighbour and put it on free table). Success = target within 2 cm of the
goal and no neighbour lost (off the table or > 30 cm away). The old "nobody moves > 10 mm" cannot apply.

**Test.** New shapes `simple:2`, seeds 66000 to 66099, n = 100, same scenes for all arms.

- *Valid scene:* neighbours removed >= 90 %, grip only <= 50 %. Otherwise nothing below counts.
- *Making room helps:* scripted push and set aside each >= 20 points over grip only, interval above 0.
- *The choice of push matters:* scripted >= 15 points over random push, interval above 0.
- *Room for learning:* neighbours removed minus the best rule >= 15 points, interval above 5. That only
  opens the next question (is the ceiling reachable at all?), it does not justify training yet.
- *Guard:* with 5 N instead of 15 N the order grip only < set aside must hold.

**Strongest other explanation.** More actions and more looks, not better ones. Random push has the
same budget and should then do as well. Second: the ideal guard decides everything (5 N arms).

**My predictions.** Removed 97, grip only 25, random push 15, scripted push 60, set aside 78 %.

### Result: a rule makes room well enough that training is not justified yet

n = 100 paired, `simple:2`, seeds 66000-66099, simulation only, exact outlines. Nothing drifts with the arm still (0 of 40).

| rule | success | typical time |
|---|---|---|
| neighbours removed | 98 % [93-99] | 22 s |
| grip only | 42 % [33-52] | 26 s |
| random push | 29 % [21-39] | 75 s |
| scripted push | **67 %** [57-75] | 60 s |
| set aside | **77 %** [68-84] | 62 s |
| grip only, stop at 5 N | 24 % [17-33] | 25 s |
| set aside, stop at 5 N | 51 % [41-61] | 55 s |

- **Valid scene: passed** (98 and 42 %), though gripping straight in did twice as well as on the development shapes.
- **Making room helps: passed.** Push +25 [13, 37], set aside +35 [24, 46] over grip only.
- **The choice of push matters: passed.** +38 [27, 49] over random pushes with the same budget. More tries and looks alone do
  not explain it: random pushes are below gripping straight in.
- **Room above the best rule: passed as written**, 21 points [13, 29]. But that ceiling has no cluster in it. In 89 of 100 scenes at least one
  of the two rules succeeded (hindsight, and two tries are luckier than one), so at least 12 of the 21 points are reachable by scripts.
- **Set aside against push: not settled**, +10 [-1, 21], p = 0.12.
- **Guard: the order holds, the level does not.** Stopping at 5 N instead of 15 N costs set aside 26 points [16, 36]. That is more than the whole gap to
  the ceiling. The force the real arm can sense and tolerate matters more here than which policy picks the push.
- Failures of the push rule: 20 of 33 ran out of actions with the target still in the cluster, 11 ended pressing on something. Blow-ups 1 to 6 of 100
  per clustered arm, counted as failures.
- Predictions: removed 97 (98), set aside 78 (77), push 60 (67) close; grip only 25 (42) and random 15 (29) too low.
- Not shown: real friction, real force sensing, camera outlines of touching objects (the last study lost 10 points without any contact), tall or
  heavy neighbours.

## One script that can push and lift: the plan, written before the test run

**Why.** One of the two rules worked in 89 of 100 scenes, the better one alone in 77. Is that a decision worth making, or just two tries?

**What the failures said.** Set aside: 15 of 23 failures gripped three or more times into the same spot after deciding there was room. Push:
18 of 33 never got to a grip. So a combined script can win in two ways, by *switching* tools or by *clearing again after a missed grip*.
They are separate arms, or a win would not tell which.

**Arms.** Neighbours removed; set aside (as before); set aside + clear again; coin flip between push and lift + clear again; switch + clear again.
The switch: lift if one lift should free the target or helps at least as much as the best push, else push; after a stopped action
the other kind goes first. Still 6 actions, 15 N stop, exact outlines.

**Test.** New shapes `simple:3`, seeds 67000 to 67199, n = 200, same scenes for all arms.

- *Valid:* neighbours removed >= 90 %.
- *Main question, switch is worth keeping:* >= 8 points over set aside, interval above 0. If not, set aside stays (it is simpler).
- *Persistence:* set aside + clear again over set aside, interval above 0.
- *The decision matters:* switch over coin flip, interval above 0. If not, having two tools helps and choosing between them does not,
  so there is no decision for a policy to learn here.
- *Room for learning:* neighbours removed minus the best script >= 15 points, interval above 5. Below that: no training on this scene.

**Strongest other explanation.** Any second kind of action breaks a deadlock, however it is chosen. The coin flip tests that.

**My predictions.** Removed 98, set aside 75, + clear again 80, coin flip 84, switch 86 %. So I expect the choice not to be shown to matter.

**Slip on the way.** I named the new option `again`, which the settings class already had for something else. Python accepts that silently. The
"unchanged" arm changed, and two old failures became successes. Only the replay of old scenes showed it. Development results so far (`simple:2`,
scenes picked because set aside had failed there) say nothing about the rate.

**First launch crashed; nothing about the scripts was seen.** Seed 67194 has no layout that fits, and one such scene stopped the study and threw away
the finished work. Now an impossible scene is left out of every arm, chunks are saved as they finish, and a restart continues. All
layouts checked beforehand: 199 of 200 exist, so n = 199. Arms, gates and seeds are unchanged.

### Result: the clever switch is not worth it; patience is

n = 199 paired, `simple:3`, seeds 67000-67199, simulation only, exact outlines, 6 actions.

| script | success |
|---|---|
| neighbours removed | 98 % [96-99] |
| set aside | 76 % [69-81] |
| set aside, clear again | 75 % [69-81] |
| coin flip, clear again | 73 % [67-79] |
| switch, clear again | 77 % [71-83] |

- **Switch: failed its gate.** +2 points [-5, 8] over set aside (21 won, 18 lost), 8 asked. Set aside stays the default.
- **Clearing again: no gain**, -1 [-5, 4]. My reading of the earlier failures (it grips too stubbornly) was a symptom, not the cause.
- **Choosing well over a coin flip: not shown**, +4 [-2, 10], p = 0.27.
- **"89 % if we pick the right tool" was mostly luck.** Here at least one of four scripts succeeded in 182 of 199 scenes although each manages about 75 %.
  Several tries at a chancy task look like complementary skills. Hindsight-best is not a ceiling for a chooser.
- **Room above the best script: passed as written**, 21 points [16, 27]. Taken alone this gate would have opened the door to training.

**Why it did not (looked at after the result, so exploratory).** 40 of the switch's 45 failures had used all 6 actions, a number I had picked without a
reason. Those scenes were replayed with 12 (the first six actions were identical in 77 of 77):

| script | 6 actions | 12 actions | time per success, median / slowest tenth |
|---|---|---|---|
| set aside | 76 % | 87 % [82-91] | 66 / 135 s |
| switch, clear again | 77 % | **91 %** [87-95] | 73 / 136 s |

- Room above the switch with 12 actions: 7 points [3.5, 10.6], under the 15 asked. **No training on this scene.** Most of the "gap a policy could
  fill" was my turn limit.
- Switch against set aside with 12 actions: +4.5 [0, 9.5], p = 0.09. Not settled, and not a planned test.
- Two of set aside's 22 rescues needed no extra action: the 15 N stop had hit while it was putting the target down, and only a later step let go.
- Predictions: removed 98 (98) and set aside 75 (76) right; clear again 80 (75), coin 84 (73), switch 86 (77) all too hopeful.
- For papers: ask how many actions the baseline was allowed, and whether more of them closes the gap.

## Touching objects from the camera: the plan, written before the test run

**Question.** So far the script was given every outline. What does it lose when it gets one click, a photo, and a photo of the empty table?

**What building it showed (seen shapes `simple:2`).**

1. *Neighbours.* The old method sees everything beside the target as one patch: 2 of 96 neighbours outlined. Clicking SAM on the middle of
   what is left, again and again, finds 89 of 96.
2. *Shadows become objects.* 41 of 137 outlines were shadows. A shadow dims the table evenly, in all colours, and here always to 0.43-0.54 of its
   brightness. That band belongs to one simulated lamp. A real room needs its own, and soft shadows may not have one.
3. *Which one is mine?* The first version failed in 4 of 16 scenes, always because a later photo gave the wrong object as the target. My old rule assumed
   that only the target ever moves. Now it uses what the arm just did: after a push or lift the target is still near its old place.
4. *Errors that feed themselves.* The script refreshed its memory of the target after each photo, so one wrong pick was permanent (eight grips of
   the wrong thing). Colour and size now stay those of the first photo, the only one a person vouched for.
5. *White on white.* One finished job was undone because SAM answered "the whole table" for a white box at its goal. Now an answer
   far bigger than the object is refused.

Development ended at about 18 of 24 with the camera against 21 of 24 with perfect outlines, on scenes used for these fixes, so the test should be lower.

**Test.** New shapes `simple:4`, seeds 68000 to 68149, n = 150, 12 actions, same scenes for all arms: neighbours removed; set aside, perfect
outlines; switch, perfect outlines; switch, camera, neighbours as connected lumps; switch, camera, neighbours one by one.

- *Valid:* neighbours removed >= 90 %.
- *12 actions confirmed:* switch with perfect outlines >= 85 %. (It was 91 %, found after the fact.)
- *Switch over set aside, perfect outlines:* interval above 0, else set aside stays the default.
- *Camera good enough:* one by one loses <= 10 points to perfect outlines.
- *Outlining neighbours one by one is worth it:* >= 10 points over lumps, interval above 0. If not, remove it.
- *Something to learn:* only if the camera loses >= 15 points and one seeing stage (target outline, neighbours, which object is the target) accounts for
  at least half of the lost scenes. Then that stage is the candidate, not the arm's motion.

**Strongest other explanation for a loss.** Not seeing but luck: every script fails about one scene in ten for reasons of contact. So lost scenes are only
blamed on seeing if the target outline was wrong (overlap under 0.3) in some photo.

**My predictions.** Removed 98, set aside 86, switch 90, lumps 55, one by one 72 %, and "which object is the target" as the largest single cause.

### Result: seeing costs 15 points, and no single part of it costs half

n = 150 paired, `simple:4`, seeds 68000-68149, simulation only, 12 actions.

| script | success | median time |
|---|---|---|
| neighbours removed, perfect outlines | 99 % [96-100] | 22 s |
| set aside, perfect outlines | 89 % [83-93] | 64 s |
| switch, perfect outlines | 93 % [87-96] | 68 s |
| switch, camera, neighbours as lumps | 35 % [28-43] | 86 s |
| switch, camera, neighbours one by one | 77 % [70-83] | 81 s |

- *Valid:* passed, 99 %.
- *12 actions confirmed:* passed, 93 % on new shapes (85 asked).
- *Switch over set aside:* **failed**, +4.0 [-1.3, 9.3], p = 0.21. Set aside stays the default. Not tested: set aside from the camera.
- *Camera good enough:* **failed**, -15.3 [-23.3, -8.0], 10 allowed.
- *Neighbours one by one:* passed, +42 [33, 51] over lumps. Kept.
- *Something to learn:* **failed**. The loss (15.3) is just over the 15 asked, but the largest stage explains 13 of 30 lost scenes, not half. No training.

**Where the 30 lost scenes went.** Lost the target in a later photo 13, never had it (first outline wrong) 3, neighbours badly outlined 3, nothing wrong with the
seeing 11. The first 13 are the ones to fix: in the 17 scenes where this happened the camera script succeeded 4 times, perfect outlines 16 times.
In the 121 scenes that were seen properly it was 106 against 112.

**When the target gets lost (looked at afterwards).** In 12 of 17 scenes right after an attempt to grip it. That is when it may be anywhere: at the goal, dropped,
or still in place, so the "it did not move far" clue is weakest. In 12 scenes the script stopped early, sure that it was done, and was wrong;
in 10 of these it was looking at another thing. With perfect outlines this happened once. A robot that is wrong and satisfied is worse than one that fails and knows it.

**A crash worth telling.** The first launch died on a photo whose outline fitted no grip: "some grip always fits" had held in every test with perfect outlines.
My runner then computed the remaining scenes and threw them away. Both are fixed; 430 of 750 runs were kept (8 of 8 replayed identically).

**Predictions.** Removed 98 (99), set aside 86 (89), switch 90 (93), lumps 55 (35), one by one 72 (77). "Which object is the target" as the largest single cause: right,
though smaller than I thought.

**Limits.** One simulated lamp with hard shadows, plain colours, a photo of the empty table. The object's height is still given, not seen.

## A second click: the plan, written before the test run

**Question.** The camera version loses 15 points, and the largest single part is taking another object for the target. How much comes back if the script may
ask the person to click again, and does it know when to ask?

**What building it showed (practice: 40 of the `simple:4` scenes, all 17 in which the target was lost and 23 others).**

1. *An idea dropped for free.* I hoped the closed jaw would tell whether the arm holds something. In the 40 grips up to the first loss it never closed on
   nothing, so it has nothing to say. Checked from a log, before building anything.
2. *Logging changed the result.* Reading the jaw one extra time drew from the simulated sensor noise, and only 7 of 40 scenes replayed the same. 7 of 40 outcomes
   flipped (24 against 27 successes). That is how much luck is in one episode, and why the arms below share everything until the first click.
3. *When to ask.* Nothing in the photo matches the target well (score above 1.5), or the jaws carried something and yet its old place looks unchanged.
   That asks at 19 of 141 photos and catches 12 of 15 losses. Asking after every grip: 40 photos, 8 caught.

On these scenes: 28 of 36 with it, 22 without (6 won, 0 lost). They chose the rule, so this proves nothing.

**Earlier work** (titles and abstracts only, not read in depth): KnowNo (arXiv 2307.01928) calibrates when a language planner asks; 2602.10289 does it for
which module of a failed robot policy to ask about.

**Test.** New shapes `simple:5`, seeds 69000 to 69199, n = 200, 12 actions, switch script, same scenes: perfect outlines; camera that never asks; asks at random
(13 % of later photos, the rate measured in practice); asks when unsure; asks at every photo.

- *Valid:* perfect outlines >= 85 %.
- *Asking helps:* unsure beats never by >= 5 points, interval above 0. Otherwise remove it.
- *It knows when:* unsure beats random, interval above 0. Otherwise any click helps and the rule is not worth its code.
- *Good enough:* unsure within 5 points of asking every time, with at most 1 extra click per scene on average.
- *Something to learn:* if asking every time is still >= 10 points under perfect outlines, the gap is the outline itself, not which object.

**Strongest other explanation.** A click helps not by naming the object but by giving SAM a new pixel, and so a better outline. The random arm shares that benefit.

**Limits known before.** The simulated person always clicks the right object, at once, and never tires.

**My predictions.** Perfect 92, never 77, random 80, unsure 85, every time 88 %; 0.6 extra clicks per scene.

### Result: a second click gives back 7 points; that the script knows when to ask is not shown

n = 200 paired, `simple:5`, seeds 69000-69199, simulation only, 12 actions.

| script | success | extra clicks per scene | stopped satisfied but wrong |
|---|---|---|---|
| perfect outlines | 92 % [88-95] | 0 | 2 |
| camera, never asks | 73 % [66-79] | 0 | 20 |
| camera, asks at random | 76 % [70-82] | 0.57 | 12 |
| camera, asks when unsure | 80 % [74-85] | 0.47 | 7 |
| camera, asks at every photo | 84 % [78-88] | 5.03 | 3 |

- *Valid:* passed, 92 %.
- *Asking helps:* passed, +7.0 [3.5, 11.0] over never, 15 won, 1 lost.
- *It knows when:* **failed**, +3.5 [-0.5, 7.5] over random, 12 won, 5 lost, p = 0.14.
- *Good enough:* passed as written: 3.5 points under asking every time, 0.47 clicks. The interval [-1.5, 8.5] does not exclude a gap above 5.
- *Something to learn:* **failed**, asking every time is 9.0 [3.5, 14.5] points under perfect outlines, 10 asked. No training.

**What the plan says and what I do.** The plan said that without a win over random the timing rule is not worth its code. So it is not the default and I claim
nothing for it. The option stays in `bench.py`, because random asking did not clearly beat never asking either (+3.5 [0.0, 7.0]) and the next test needs a comparison.

**Why the timing test was weak (looked at afterwards).** Only 21 of 200 scenes lose the target in a later photo without asking, so only there can timing matter.
In those the rule asked in 19 and 13 succeeded; random asked in 11 and 8 succeeded; never asking 4; perfect outlines 18. In the other 179 scenes the rule asked in 31, random
in 71, and success is about the same (147 and 145). This looks like good timing, but these scenes were picked by the result of one arm. With the disagreement seen here a
3.5-point difference would need about 550 scenes to show.

**A right click is not a right outline.** Asked at every photo, the script still outlined something wrong in 82 of 1005 photos, in 38 scenes (never asking: 118 of 981,
37 scenes). The person says *which* object; SAM still decides where it ends. A click does stop the script from being wrong and satisfied: 20 scenes down to 3.

**Predictions.** Perfect 92 (92), never 77 (73), random 80 (76), unsure 85 (80), every time 88 (84); 0.6 clicks (0.47). Order right, camera arms about 4 too high.

**Limits.** The person always clicks the right object and never tires; one simulated lamp; the height is given. No real photo has been tried.
