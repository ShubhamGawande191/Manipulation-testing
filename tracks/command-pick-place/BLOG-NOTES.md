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
