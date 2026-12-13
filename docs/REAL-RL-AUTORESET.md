# Real-world RL on the auto-reset rig (log)

## 2026-11-01 status

- Bench: follower and leader on their udev links, both cameras present (exposure locked).
  Follower torque off, 20-23 C, 12.0 V, calibration matches.
- Rig (workspace camera, `runs/rig/`):
  - White square tray with sloped walls in front of the arm.
  - Objects: grey pear, grey dome with a knob, ball, black T-piece.
  - Tall white cylinder on the arm's right (about x 0.30, y -0.12 m at table height), with a slot
    facing the tray. Objects dropped in come back to the tray, which is the auto-reset.
- The scene changed between 11:30 and 11:38 (cylinder moved, cube removed). The arm has not been
  moved since, and won't be until the scene has been still for 10 minutes.
- New: `vision/workspace.py`. Calibrated overhead camera with pixel-to-plane and point-to-pixel
  conversions in the follower base frame. Frames must be grabbed at 640x480 (the calibrated size).
  The 5 cm grid overlay looks plausible (`runs/rig/ws640_grid.jpg`).
- SGS (arXiv 2610.12465): success-guided sampling of reset configurations, sampling those near
  50 % success, with PPO in simulation. The real UR5e results are zero-shot with no real-world
  RL: 18/48, 30/49 and 47/50 on three tasks. Useful for us as a sampler idea, not as real-world
  training.

## 2026-11-01 afternoon: geometry, perception, papers

- Live motion stack `rig/arm.py`:
  - 0.5 rad/s cap, IK per waypoint.
  - Guards: temperature/voltage need 3 consecutive bad reads, because a single corrupted 118 C
    read stopped the first hover test; sustained load is also a guard.
  - Parking always goes through HOME.
- Tray floor probe (`runs/rig/20261101-122601_probe`):
  - The closed fingertip touched down at z about -0.026/-0.027 (table -0.0275).
  - The arm is compliant, so contact is not a stall. The encoder tip keeps moving at about 75 %
    of the command after contact.
  - Play at the reversal gave a false "stall" at the start of one descent.
  - Contact detection needs load or lag onset after the first 8 mm, not the stall rule.
- Cylinder from the overhead image (rim ellipse + base, perspective):
  - centre (0.267, -0.110), rim about 0.11 m above the table (+-2 cm), inner radius about 3.8 cm;
  - drops at z 0.16 need tool pitch <= 50 deg;
  - grasps at the far tray wall (x 0.355) need pitch <= 70 deg.
- Observation pose (`RigArm.observe`):
  - At HOME and at rest the gripper sits over the tray (it hid a black cube).
  - The arm swings to pan 1.5 rad, right of the cylinder, with the wrist raised during the swing
    (nothing below ~0.25 m over the rim). Then the tray is fully visible.
  - `close()` leaves the pose the same way: a direct HOME swing would pass about 1.5 cm over the
    rim.
- Tray objects (`rig/perception.py`):
  - The tray is not neutral under sunlight (HSV saturation median 74), so global
    brightness/saturation thresholds marked the whole floor.
  - Now: CIELAB difference to a 61 px median background (darker by 35 or a*b* distance > 15).
  - Finds cube, T-piece, ball, dome, pear. The lit sides of grey objects are partly missed; a
    wall-shadow strip is filtered by shape.
  - Next: a temporal-median background over many snapshots (objects move between cycles), then
    SAM3/YOLO-E if that is not enough.
- ENPIRE (NVIDIA, arXiv 2606.19980) read for the reset/verify design:
  - EN stage: freeze safety limits, autonomous reset (perception + planner + verified grasps +
    retries) and verification (segmentation geometry + proprioception).
  - PIRE stage: real-world RL from pixels (frozen pretrained visual backbone, SERL-style async
    actor/learner, RLPD 50/50 demo/online buffers, BC regulariser, +10.8 pp in their ablation).
  - Caveats: their "99 %" is pass@8, and a sim-solved Push-T failed on real hardware for 2 of 3
    agents.

### Recipe we are following (user decision: planners only for reset/data, never the task policy)

1. EN (done/doing):
   - guards;
   - observation pose;
   - tray-count verifier (count before == count after the return time, picked spot vacated,
     gripper aperture said "holding");
   - scripted pick-and-drop (`rig pick`) as the reset and demo generator, and as the baseline
     to beat.
2. Demos: scripted attempts are logged with frames and joint traces. Successes are the demo
   buffer, and failures are kept (negatives for a success classifier).
3. Policy:
   - a learned grasp policy on the wrist and overhead images with a frozen visual encoder, BC on
     the demos first;
   - then real-world off-policy RL (RLPD-style 50/50 demo/online sampling + BC term) with the
     tray verifier as the sparse reward;
   - SGS-style choice of which object or pose to attempt (prefer those near 50 % success).
4. Sim2real side:
   - MuJoCo twin of the rig (tray, cylinder, primitive objects) with the measured actuator model
     and play/quantisation DR;
   - pretrain there and compare against the real-only recipe on the same verifier (paired, n,
     Wilson CI).

## 2026-11-01 evening: first live pick (failed), rig twin, learned grasp

### Live attempt 1 (`runs/rig/20261101-124900_pick`)

- What happened: the jaws closed on the tray's side wall and dragged the tray off the table edge;
  the ball rolled onto the floor.
- The count-based verifier still called it a success.
- Live runs are paused until the tray is put back (board: `rig-reset-tray`).
- Fixes:
  - `jaw_plan`: the open fingers must clear the walls, using the MJCF opening table. Open only as
    wide as the object needs.
  - Slow first lift with a lag-growth drag abort.
  - `rig_changed` stops the run if the walls or cylinder pixels change: 0.3 % undisturbed vs 39 %
    for this attempt.
  - Non-finite joint targets are refused in `_check_q`, which every backend uses. A failed IK
    could have reached the real arm as NaN.

### Rig twin (`sim/rig.py`)

- Geometry from `config/rig.yaml`:
  - loose tray (0.3 kg free body, so grasps can drag it);
  - drop cylinder;
  - five primitive objects (cube, T-piece, ball, dome, pear).
- The chute is not modelled: an object below the rim inside the tube is teleported back onto the
  tray.
- The overhead render matches the *undistorted* real frame. The real lens has k1 = -0.44, so any
  image-based policy needs the distortion applied to sim renders.
- Fake detector: top-view silhouette -> min-area rectangle + 5 mm / 5 deg noise, same output as
  `rig.perception.find_objects`. The first version used the quaternion yaw, which is wrong for
  tilted/symmetric objects and caused a cascade of misses.
- Physics settings that mattered:
  - 2 ms step: at 5 ms the fingers sink through a held cube and the aperture reads "closed".
  - condim 6 rolling friction: with condim 4 a sphere never stops rolling.
  - Object contacts solref 0.01.
  - Object-mass DR >= x0.8: at x0.5, objects squeezed by the fingers go unstable.
- Scripted pick-and-drop in the twin (`scripted_episodes`, n=37 attempts on a self-resetting
  tray): **22 % [11-37]**.
  - By object: cube 8/14; ball 0/10, T 0/10, dome 0/2, pear 0/1.
  - Failed grasps push objects into clutter, and the next grasps get harder.

### Learned grasp (`sim/envs/rig_grasp.py`, `sim/train_grasp.py`, `rig/grasp_policy.py`)

- Episode:
  - starts where the scripted approach leaves the arm: hover above the *detected* object, jaws
    turned, gripper opened for its size;
  - policy at 10 Hz: d tip xyz, d roll, d gripper, through the same IK and rate limit as the real
    arm;
  - observation: detection-relative command, tip lag (contact), aperture, size, last action;
  - transit and drop stay scripted.
- DR: actuator (kp/damping/friction/delay/payload), measured play x U(0.5, 1.5), object friction
  and mass, detection noise + per-episode bias.
- Unstable sim episodes are truncated with zero reward and counted.
- Scripted grasp inside the same env: 38 % [24-53] (n=40).
- Evaluation: `uv run sim-train-grasp eval --run <dir> --n 200` gives the learned and scripted
  policies the same seeds (same scatter, DR draws, noise); exact McNemar on discordant pairs.
- Deploy: `uv run rig pick --live --policy runs/rig_grasp/<run>`. The runner reuses `build_obs`
  / `integrate` from the env and keeps the drag abort as a safety layer.

## Plan (original, superseded by the recipe above)

1. Tray floor and cylinder rim heights. Use slow contact probing with encoder stall detection
   (same detector as the insertion search) or wrist-camera triangulation.
2. Scripted baseline pick:
   - find objects in the tray (workspace camera, tray-floor plane);
   - top-down IK grasp, descend to contact, close;
   - holding check from gripper aperture;
   - move above the cylinder at a safe height, drop;
   - success = the object comes back.
   - Report n and a Wilson interval.
3. Real-world RL. A bandit over grasp offsets (dx, dy, yaw, depth) per object. Configurations are
   picked SGS-style, preferring those near 50 % success.
4. Unattended-run guards: 0.5 rad/s cap, workspace box above the tray and cylinder, servo temp
   < 55 C, voltage > 11 V, sustained load stops the run and parks, rest breaks, phone updates.

## Uncommitted code from 2026-10-20 (tests were running at the cut-off)

- Insertion spiral and peck search, with results in `runs/insertion/search_sweeps.log`.
- Play and quantisation DR in the reach env, plus training CLI flags.
- `eval/stats.py` and `eval/smoothness.py`. SPARC and LDJ were checked on real runs first.
- The chamfer-1 search sweep and the fit^0.75 + play policy training (`pinc_a075play_3M`) still
  need re-running.

## 2026-11-01 late: training speed, an actuator gap, the post-training study

### Env reset was the training bottleneck

- The first PPO run reached 103 fps with workers at ~16 % CPU. A synchronous vector env waits for
  its slowest worker, and one reset took 1.5 s (~190 env steps).
- Profile: `plan` -> `roll_for` did 241 polished IK solves, each running FK ~60 times, and FK
  looked up joint addresses by name on every call.
- Fixes, all giving identical plans (same rolls on 10 test seeds):
  1. joint addresses cached in `TipFK`;
  2. roll search on an unpolished 49-point grid, then a polished fine grid around the best 4;
  3. `IK.polish` reuses the base FK for the finite-difference Jacobian;
  4. `JointCouplings`, a vectorised `apply_joint_couplings` (test: equal to 1e-12).
- Reset 1.5 s -> 0.058 s; training 103 -> 481 fps. The 1M-step run at 200k was stopped and
  restarted as `runs/rig_grasp/ppo_2M_s0` (archive: `ppo_s0_slow_partial`).

### The grasp policy was training on nominal actuators

- `sim-train-grasp` built the env without an actuator fit. The closed-loop-matching twin of the
  real arm (`config/actuator_fit_a075.yaml`) has kp x0.12-0.14: the real arm is much softer.
- Scripted grasp, same 30 seeds per twin:

| twin | success | median / p90 tip lag (mm) |
|---|---|---|
| nominal + DR | 23 % [12-41] | 5.5 / 11.2 |
| a075 fit + DR | 37 % [22-54] | 7.2 / 14.4 |
| fake real (below) | 10 % [3-26] | 12.1 / 18.4 |

- `--actuator-fit` added to training; a second base `runs/rig_grasp/ppo_a075_2M_s0` is training.

### Post-training study (`sim/post_train.py`, `uv run sim-post-train`)

- Question: given a real-world budget of ~300 grasp attempts, which works better against an
  unmodelled gap: post-training (residual RL) or system ID before training? And does mixing
  sim data into the replay buffer, RLPD-style, help the post-training?
- "Fake real" twin, values outside the training DR:
  - a075 actuators;
  - encoder quantisation 0.088 deg;
  - play x1.8-2.2 (training: x0.5-1.5);
  - object friction x0.4-0.5 (training: 0.6-1.4);
  - fixed 1 cm camera bias (training: 4 mm random per episode).
- Learning signal: only what the real rig can measure. +10 for a held lift (aperture + overhead
  camera), -5 for a disturbed tray (`rig_changed`). No shaping from true object poses.
- Method:
  - frozen PPO base;
  - SAC learns a residual a = clip(a_base + 0.5 d) on [normalised obs, a_base];
  - the actor mean is initialised to zero, so episode 0 is exactly the base;
  - UTD 4.
- `--prior`: half of each batch comes from 500 base-policy episodes in the training twin
  (residual noise 0.3, same sparse reward). This is RLPD's symmetric sampling, with sim rollouts
  as the offline data.
- Arms, each evaluated on the same 200 fake-real seeds (paired):
  - nominal base, zero-shot;
  - + residual SAC, online only;
  - + residual SAC with prior mixing;
  - a075 base (system ID), zero-shot and with residual SAC.
- 3 seeds per arm.

### Real-rig post-training protocol (ready, not run: the tray is still displaced)

```bash
uv run rig pick --live --n 20 --policy runs/rig_grasp/<base>                      # zero-shot
uv run rig pick --live --n 50 --policy runs/rig_grasp/<base> --learn              # online residual
uv run rig pick --live --n 50 --policy runs/rig_grasp/<base> --residual runs/rig/<ts>_pick/residual_sac.zip --learn
uv run rig pick --live --n 20 --policy runs/rig_grasp/<base> --residual <zip>     # frozen eval
```

- Same `ResidualLearner` as the sim study (`sim/post_train.py`). Reward from the verifier only:
  success +10, rig disturbed or drag abort -5, otherwise 0.
- A policy timeout (never lifted) is an ordinary miss and the run continues. A drag abort or a
  moved rig stops the run, because the reset no longer works.
- Updates: 4 x T gradient steps after each attempt, while the arm is parked at the observation
  pose. The residual is saved after every attempt, so a stopped run resumes with `--residual`.
- The online buffer is saved next to the weights (`residual_sac_buffer.pkl`) and comes back with
  `--residual`.
- Tested on the twin backend (`tests/test_post_train.py`): one RigArm + `grasp_drop` attempt
  with learning; T steps stored, 4T gradient steps, checkpoint written, and resume restores the
  weights and the buffer.

### Base policies (2M PPO steps each, 1 training seed each), paired evals, n = 200

- Results:

| policy | own training twin | fake real |
|---|---|---|
| PPO, nominal actuators (`ppo_2M_s0`) | 72 % [65-77] | 60 % [53-67] |
| PPO, a075 fit (`ppo_a075_2M_s0`) | 62 % [55-68] | 48 % [41-55] |
| scripted grasp | 22 % [17-29] / 30 % [25-37] | 6 % [3-10] |

- Learned vs scripted is McNemar p < 1e-4 in every column.
- Per object, learned/scripted out of n (nominal twin): cube 39/12/44, T 34/7/45, ball 40/10/56,
  dome 18/6/36, pear 12/10/19.
- On fake real, the nominal base beats the a075 base on the same 200 seeds: 31 vs 7 discordant
  pairs, p = 1e-4. System ID before training did *not* help here.
- Caveat: one PPO seed per base. The a075 twin is also harder to learn in (training success 66 %
  vs 71 % at 2M), so "less converged" and "system ID hurts" are not separated yet. Next: seed 1
  of both.
- Wall time per 2M-step run: 6600-7000 s, with both runs sharing the 16 cores.

### Study 1 result: residual SAC made the base worse (negative result)

- Setup: 300 fake-real episodes per run, UTD 4, updates between episodes, sparse reward. Each
  run took ~27-31 min. Successes out of the same 200 eval seeds:

| arm | 0 | 100 | 200 | 300 episodes | paired vs zero-shot at 300 |
|---|---|---|---|---|---|
| nominal + online, s0 | 120 | 102 | 103 | 102 | 8 vs 26, p = 0.003 |
| nominal + online, s1 | 120 | 111 | 109 | 108 | 7 vs 19, p = 0.03 |
| nominal + online, s2 | 120 | 107 | 107 | 102 | 8 vs 26, p = 0.003 |
| nominal + prior 50/50, s0 | 120 | 103 | 107 | 93 | 7 vs 34, p < 1e-4 |
| nominal + prior 50/50, s1 | 120 | 107 | 104 | 109 | 10 vs 21, p = 0.07 |
| nominal + prior 50/50, s2 | 120 | 104 | 98 | 111 | 13 vs 22, p = 0.18 |
| a075 + online, s0 | 96 | 91 | 88 | 95 | 10 vs 11, p = 1 |
| a075 + online, s1 | 96 | 98 | 85 | 100 | 15 vs 11, p = 0.56 |
| a075 + online, s2 | 96 | 90 | 90 | 84 | 8 vs 20, p = 0.04 |

- 0/9 runs improved. The drop happens in the first 100 episodes and doesn't recover by 300.
- Prior mixing (RLPD-style, sim rollouts at 69-71 % success) did not prevent it.
- Training-episode success (stochastic policy) stayed at 0.5-0.63, about the base level. The
  data was fine. The *mean* residual drifted into worse actions.
- Diagnosis: the actor follows a randomly initialised critic from the first update. With a
  sparse reward, Q is noise for many episodes.
- Next (study 2): critic-only warm-up for the first 100 episodes (actor restored after each
  update), with and without a lower target entropy (-10).
- Also seen: 16-31 unstable training episodes per run (5-10 %); see the 1 ms timestep result
  below.

### Sim instability: 1 ms physics step removes it

- Scripted grasps, 150 paired episodes per variant (`train_starts`). Counts are
  unstable/success:

| variant | scripted | random actions |
|---|---|---|
| base (2 ms) | 11/56 | 6/3 |
| softer object contacts (solref 0.02) | 9/58 | 4/3 |
| 50 solver iterations | 11/56 | 6/3 |
| **1 ms step** | **0/56** | **1/1** |

- The "elliptic cone" variant was a no-op: the vendored MJCF already uses `cone="elliptic"`
  `impratio="10"`.
- `RigSim(timestep=...)`, `RigGraspEnv(timestep=...)` and `sim-train-grasp --timestep` added.
  Default still 2 ms so study 1 stays reproducible; v2 bases train at 1 ms.

### Study 2: critic warm-up delays the drop, does not prevent it

- Nominal base; the first 100 episodes are critic-only (actor restored after each update).
- Every episode-100 eval equals the base exactly (120/200, all 6 runs), which checks the
  warm-up mechanics. Then:

| arm | 100 | 200 | 300 | paired vs zero-shot at 300 |
|---|---|---|---|---|
| warm-up, s0 | 120 | 91 | 88 | 4 vs 36, p < 1e-6 |
| warm-up, s1 | 120 | 95 | 103 | 14 vs 31, p = 0.02 |
| warm-up, s2 | 120 | 114 | 107 | 16 vs 29, p = 0.07 |
| warm-up + target entropy -10, s0 | 120 | 92 | 106 | 9 vs 23, p = 0.02 |
| warm-up + target entropy -10, s1 | 120 | 110 | 104 | 9 vs 25, p = 0.009 |
| warm-up + target entropy -10, s2 | 120 | 102 | 107 | 8 vs 21, p = 0.02 |

- Reading: it is not (only) a cold critic. After 100 episodes (~6000 transitions, ~60 % with a
  terminal +10) Q still cannot rank residuals: the exploration noise is small and the reward
  sparse. SAC's actor ascends Q's errors (off-policy extrapolation).
- Cost of exploration: training-episode success with the stochastic policy was 0.51-0.56, below
  the 0.60 deterministic base. On the real rig that is ~5 pp of attempts lost to exploration.
- Added after this:
  - n-step TD returns (`--n-step`, `MixedReplayBuffer` on SB3's `NStepReplayBuffer`; every
    episode end is now marked done, with `TimeLimit.truncated` for time limits; test: returns do
    not cross episodes);
  - an AWR residual learner (`--algo awr`): advantage-weighted regression on Monte-Carlo returns
    of the sparse outcome. It is conservative and has no Q to extrapolate.

### Study 3: AWR is the least bad, n-step SAC collapses

- Results, successes out of the same 200 seeds:

| arm | 100 | 200 | 300 | paired vs zero-shot (120) at 300 |
|---|---|---|---|---|
| AWR beta 1, s0 | 105 | 109 | 114 | 8 vs 14, p = 0.29 |
| AWR beta 1, s1 | 115 | 109 | 118 | 13 vs 15, p = 0.85 |
| AWR beta 1, s2 | 108 | 114 | 114 | 11 vs 17, p = 0.35 |
| AWR beta 3, s0 | 105 | 109 | 110 | 13 vs 23, p = 0.13 |
| AWR beta 3, s1 | 114 | 111 | 105 | 8 vs 23, p = 0.01 |
| AWR beta 3, s2 | 109 | 106 | 111 | 7 vs 16, p = 0.09 |
| SAC warm-up + 5-step, s0 | 120 | 111 | 107 | 10 vs 23, p = 0.04 |
| SAC warm-up + 5-step, s1 | 120 | 105 | 62 | 8 vs 66, p < 1e-11 |
| SAC warm-up + 5-step, s2 | 120 | 101 | 52 | 6 vs 74, p < 1e-15 |

- AWR (beta 1): small dip by episode 100 (the exploration noise is in the data), then back to
  the base level. Not better than the base in any seed.
- n-step returns with off-policy data (no correction) made SAC collapse in 2/3 seeds.
- After 27 post-training runs, none improved on the zero-shot base within 300 episodes.
- Open question before more tuning: is there any headroom on fake real? Oracle: PPO continued
  on fake real with the dense reward for 1M steps (`runs/rig_grasp/oracle_fake_real_1M`), which
  is ~17,000 episodes, 55x the real budget.

### Which fake-real shift costs what (nominal base, same 200 seeds)

| shift alone | success | paired vs none |
|---|---|---|
| none (training twin) | 72 % [65-77] | - |
| a075 actuators + quantisation | 72 % [65-77] | 13 vs 13, p = 1 |
| play x1.8-2.2 | 72 % [65-78] | 13 vs 12, p = 1 |
| slippery objects (friction x0.4-0.5) | 67 % [60-73] | 21 vs 30, p = 0.26 |
| 1 cm fixed camera bias | 64 % [57-70] | 23 vs 39, p = 0.056 |
| all except the bias | 62 % [56-69] | 23 vs 41, p = 0.03 |
| all (fake real) | 60 % [53-67] | |

- The policy is already robust to 8x softer actuators and 2x play, so system ID of the
  actuators had nothing to fix (and its base trained worse).
- The camera bias is the largest single cost. It is a 2-parameter, identifiable error, which
  points to calibration rather than policy RL as the post-training step.
- Online calibration from rollouts (`sim-post-train calibrate`):
  - after a successful grasp the object sits between the closed fingers, so the encoder
    fingertip gives the true position;
  - sample = detection - fingertip - the training twin's reference offset for that object.
- The reference offset is not zero. Detections are exact at reset (0.0 mm), but closing and
  lifting fingers drag the object ~12 mm toward the robot (4 mm ball ... 16 mm T, n = 51). I
  first misread this as camera parallax. The twin detector is orthographic and the real one
  projects at floor + 1.5 cm, so it is not parallax.
- No exploration: the deterministic base keeps acting, so calibration costs no success during
  data collection.

### Study 4: online camera calibration, estimate confounded (negative)

- Correction estimates in mm (true bias 8, -6); successes out of 200:

| run | 0 | 100 | 200 | 300 episodes | estimate at 300 | paired vs zero-shot |
|---|---|---|---|---|---|---|
| calibrate s0 | 120 | 129 | 120 | 125 | (10.8, 0.3), err 6.9 | 31 vs 26, p = 0.60 |
| calibrate s1 | 120 | 124 | 124 | 119 | (14.2, 1.7), err 9.9 | 39 vs 40, p = 1 |
| calibrate s2 | 120 | 122 | 124 | 124 | (13.2, 0.0), err 8.0 | 39 vs 36, p = 0.82 |
| ceiling: true bias subtracted | 134 (67 % [60-73]) | | | | exact | 40 vs 26, p = 0.11 |

- A perfect bias fix is worth at most ~+7 pp here (not significant at n = 200).
- The estimator over-corrects x and misses y, and its error *grows* with more samples, so the
  bias is systematic, not noise.
- Likely cause: the reference offset (how far the fingers drag the object) was measured with
  nominal friction. Fake real has slippery objects, so the drag differs, and a second shift
  leaks into the camera estimate.
- Lesson for the real rig: calibrate the camera separately from grasping (touch probe with the
  closed fingertip on a marker, as in the extrinsics stage of the runbook). Don't infer the
  camera bias from grasp outcomes while other contact parameters are unknown.

### Next: SGS for the base policy (planned, not started)

- SGS (arXiv 2610.12465) is a sim-training curriculum, not real-world post-training:
  - fixed pool of start configurations, each keeping its last 100 outcomes;
  - sampling favours configurations near 50 % success;
  - big wins only where uniform sampling barely succeeds; "comparable" on simpler tasks;
  - real results are zero-shot.
- Plan:
  - pool of ~2,048 reset seeds (scatter, target object, start height), giving ~30 visits each
    in a 2M-step run;
  - SGS weights from the paper (t = 0.5, kappa = 1, T = 2, eps = 1e-4);
  - compare against `runs/rig_grasp/ppo_v2_1ms_s0` (uniform, 1 ms, same steps);
  - paired evals on the training twin and fake real.
- Still running when this was written: `ppo_v2_1ms_s0` (uniform, 1 ms), then
  `oracle_fake_real_1M` (+ its eval log). Both need evaluating: `uv run sim-train-grasp eval <run>
  --n 200 [--fake-real]`.
