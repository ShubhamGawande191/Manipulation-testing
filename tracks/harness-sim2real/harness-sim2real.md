# Harness + sim2real — execution log

Branch `harness-sim2real` (from `minilab-phase0`). Work order: [HARNESS-SIM2REAL-PLAN.md](HARNESS-SIM2REAL-PLAN.md).
Software only — no hardware was connected or torqued (plan hard rule 1). Hardware tickets H1–H4 are pending for the user.

## Environment notes

- **`ruff check .` baseline is not clean on `minilab-phase0`.** 13 errors exist in files this work does not touch
  (`scripts/launch_bridge.py`, `scripts/teleoperate.py`, `tasks/calculate_world_coords.py`,
  `tasks/calibrate_follower.py`, `tasks/calibrate_intrinsics.py`). They were left alone. The gate used for every ticket is
  **zero new ruff findings**, with the total held at 13.
- **`openclaw` removed (T13).** The T0 wheel pin is gone together with the dependency, `scripts/pick_and_place.py`,
  `skills/so101.md` and the CMDOP agent on the machine (security cleanup, 2026-10-10).
- **Install command.** Use `uv sync --extra sim --extra dev --extra midi --extra audio`. Leaving out `midi`/`audio` uninstalls
  `python-rtmidi` and `sounddevice`.

## Ticket status

| Ticket | Status | Commit | Result |
|---|---|---|---|
| T0 Branch, deps, ignores | done | cd4df6c | `import mujoco, stable_baselines3, onnxruntime` OK via `uv run`. pytest 42 passed. ruff: 0 new findings. |
| T1 Vendor SO101 MJCF | done | 0069616 | Menagerie `robotstudio_so101` @ `3abca2e` (Apache-2.0), 22 files, 18 MB. Six actuators and joints in CMD order; limits match plan to 1e-4. pytest 47 passed (5 new). |
| T2 Units / joint map | done | 3b2cd02 | `harness/units.py` is the only LeRobot↔sim converter; config is uncalibrated placeholders (TODO-H2). Round-trips ±1e-9 for sign ±1 and offsets. Gripper clip and missing-key errors covered. pytest 63 passed (16 new). |
| T3 Backends | done | c65f21d | Fake, Sim (MuJoCo, 4 substeps @ 50 Hz) and LeRobot backends. Sim tracks a constant target within 0.02 rad after 2 s. LeRobot runs only with an injected fake robot. `calibrated` guard blocks live use. pytest 74 passed (11 new). |
| T4 Safety filter | done | 68a6013 | Clamp to limits ± margin, then velocity cap. Stale watchdog holds the previous command (matches Arbiter FROZEN). Limits default to MJCF ranges. pytest 84 passed (10 new). |
| T5 Skill runtime | done | e4a5a63 | `Skill`/`SkillResult`, end conditions (TimeLimit, JointReached, EEReached, Stalled), `run_skill` with redo, `run_sequence` stops at first failure, `TrajectoryLog` → `traj_<skill>_<n>.parquet`. `EpisodeRecord` gains 4 defaulted fields. Tests at 8 Hz with SimClock. pytest 96 passed (12 new + episode log unchanged). |

| T6 Kinematics helper | done | e7be2e2 | `sim/kinematics.FK`: ee_pos, 3×6 Jacobian (matches finite differences to 1e-5), `sample_reachable` (z ≥ z_min, in limits). `SimBackend.ee_pos` now recomputes kinematics. `site_xpos` otherwise lags qpos by one substep. FK equals SimBackend ee to 1e-12. pytest 102 passed (6 new). |

| T7 Reach env | done | 036d184 | `SO101Reach-v0`: 24-d obs via `build_obs`, action → `integrate_command` (ACTION_SCALE 0.02 at T7, now 0.03 — see c6e46b5, margin 0.05, gripper held at 1.74533). Targets from 80 % of limits. DR covers kp/kv, damping, friction, armature, link mass, gripper payload 0–0.25 kg, delay {0,1,2}, obs noise, per-episode bias. Nominal restored each reset (no drift). `check_env` passes. Acceptance: Jacobian-pinv policy with DR off reaches **18/20** (threshold 16). pytest 114 passed (12 new). |

| T8 PPO train + export | **acceptance NOT met**: best 82 % (DR, 100 eps) vs 90 % (see B1) | f0c150b (code), c6e46b5 (ACTION_SCALE 0.03) | Code: `sim/train_reach.py` (SB3 PPO, plan hyperparameters, success-rate callback, best-by-DR checkpoint, final DR/no-DR eval, export) and `sim/export.py` (ONNX actor on normalized obs + `policy_meta.json`). Smoke test: 2 048 steps → ONNX matches SB3 deterministic predict to 1e-4 on 10 obs. Full-length runs: see Blockers. |
| T9 ONNX reach policy | done | d771518 | `harness/policies/onnx_reach.py`. Imports `build_obs`, `command_box`, `integrate_command`, `normalize_obs` from the training code, and refuses `policy_meta.json` whose constants differ (action_scale, hz, gripper_hold, joint order, obs layout). Parity over a 60-step rollout (DR off): observation max |Δ| < 1e-6, command max |Δ| < 1e-9. pytest passes (5 new). |
| T10 Harness CLI | done; **acceptance met** (≥ 85 %): 89 % at the plan's default `--max-vel 1.0`, 90 % at `--max-vel 1.5` (see B2) | 28d1ac7 (code), c6e46b5 (warning) | `harness reach` runs `home` (GlideTo, velocity-capped) then `reach` (ONNX policy) per episode, through `run_sequence`, the safety filter, and trajectory logs. Success is scored on the sim's true ee, like the env. `--backend real` is refused unless `calibrated: true` and `--live`; the guard runs before any serial connection. Tests use sim and fake only. |
| T11 Gap toolkit | done | 3803724 | `sim/gap/`: motions (CSVs committed under `config/gap_motions/`), replay through the runner, compare (RMSE, lag by cross-correlation, overshoot, steady-state error, PNG overlay), and fit (`least_squares` per joint, delay grid 0–3, writes `config/actuator_fit.yaml`). Synthetic-real test (kp×0.8, damping×1.5, delay 1) recovers kp and damping within 15 % and delay exactly. |

Deviation (T11): motions are centred on the mid-range arm pose, not on HOME. HOME sits within 0.3 rad of the shoulder_lift and elbow limits, and the ±0.3 rad chirp clipped 35–45 % of its samples. With the centred base, no motion is clipped. The chirp peaks at about 3.8 rad/s, so it needs slower motions for hardware replay at `--max-vel 0.5` (H3).

Caveat for T5 (resolved in T5): `BasePolicy.act` computes staleness against `time.monotonic()`. `run_skill`
now overwrites `obs["t"]` with the runner clock, so health is correct only with `WallClock`. With `SimClock`
it still reads as stale. Nothing gates on health yet, so this does not affect results so far.

## Blockers

### B1 — T8 acceptance: not met. Best env-level success 82 % (DR, 100 eps) against 90 %

Plan settings (`n_steps` 256, `batch_size` 4096, 12 envs, DR on, seed 0), 3 M steps:

| Attempt | Steps | Wall time | Final success, DR (100 eps) | Final success, no DR (100 eps) | Notes |
|---|---|---|---|---|---|
| 1 (plan) | 3 M | 802 s | 2 % (mean final dist 0.134 m) | 2 % (0.128 m) | Best-by-DR checkpoint (6 % on 50 eval eps, at 1.8 M) was exported. Eval success stayed at 0–6 % from 0.8 M onward. |
| Diagnostic (not in plan) | 1 M | 353 s | 55 % (mean final dist 0.050 m) | 61 % (0.058 m) | `--batch-size 256`, otherwise identical. Training-time DR eval reached 70 % at 1 M. Run1 was at 0 % at 1 M. This supports the batch-size hypothesis below. |
| Deviation (not in plan) | 3 M | 983 s | 55 % (same as the diagnostic: same seed, same best checkpoint at 1 M) | 61 % | `--batch-size 256`, 3 M steps. Training eval peaked at 70 % at 1000 k steps, then fell to 20–40 % by 2.8–3 M. The best-checkpoint rule keeps the 1 M model. Labelled a deviation because the plan fixes `batch_size` at 4096. |
| 2 (plan escalation) | 6 M | 1763 s | 54 % (mean final dist 0.067 m) | 51 % (0.069 m) | Plan settings. Training-time DR eval climbed slowly: 2 % at 1.7 M, 50 % at 5.3 M. Best-by-DR checkpoint was exported, with a training-time success of 74 %. |
| 3 (plan escalation) | 6 M | 1601 s | **82 %** (mean final dist 0.028 m) | 80 % (0.034 m) |  `ACTION_SCALE = 0.03` set in `sim/envs/reach.py` for this run only, then reverted to 0.02. A policy from this run would need `--max-vel` ≥ 1.5 at deploy, because the safety filter caps steps at max_vel × dt. | `ACTION_SCALE = 0.03`, otherwise plan settings. Best-by-DR checkpoint: 96 % on 50 eps at 5.5 M, which is the one exported (96 % on its selection eval). That is selection optimism: 82 % on 100 fresh eps. The DR-off figure is 80 %. |

**Escalation outcome.** Steps alone (6 M) did not reach the bar, and `ACTION_SCALE` 0.03 did the most. The batch-256 diagnostic learned fastest early (55 % at 1 M), then decayed. Neither changed the bottom line: no run reached 90 % on 100 fresh episodes. The plan's escalation is now exhausted.

**Decision taken (for you to review):** `ACTION_SCALE` is 0.03 in the code (c6e46b5), because it gave the best artifact. Reverting to 0.02 would make the shipped metadata refuse that policy. Shipping 0.02 would also make a 0.03 policy's commands get clipped at deploy time if `--max-vel` is left at 1.0.

**Likely cause of the early plateau (hypothesis):** `n_steps 256 × 12 envs = 3 072` samples per update, which is smaller than `batch_size 4096`. Each PPO epoch is therefore one full-batch gradient step, about 10 per update and roughly 10 k in total over 3 M steps. Standard PPO runs use minibatches of 64–512 and far more gradient steps. The plan's hyperparameters were kept for attempts 1–3. The diagnostic row is a separate experiment and does not replace them.

**Effect on the rest of the plan:** T10's acceptance (≥ 85 % in the harness) needs a policy that meets the bar. T9 (ONNX policy and parity) and T11 (gap toolkit) do not depend on policy quality and are complete. The harness CLI runs on any artifact, so the T10 code is done. Only its acceptance number is blocked.

**Fix 1 (Opus, 2026-10-10), in progress.** Root cause of the stall was the plan's PPO config: `batch_size`
4 096 > rollout 3 072, so each epoch was one full-batch step. New defaults in `sim/train_reach.py`: `n_steps` 1 024
(12 288 per rollout), `batch_size` 2 048, `n_epochs` 10 (60 gradient steps per update), linear LR decay from 3e-4,
`target_kl` 0.02. The reward gains a fine-reach term `1 - tanh(dist / 0.05)`. `ACTION_SCALE` is back to 0.02
(1 rad/s max, safer for the first real runs). The run `runs/ppo_reach/fix1_3M` was stopped at about 0.45 M steps
because of a reboot. Eval so far: 0 % / 0.206 m at 0.1 M, 0.153 m at 0.2 M, 0.128 m at 0.3 M, **12 % / 0.090 m at
0.4 M** (attempt 1 was at 0 % at 1 M). Next: rerun the full 3 M:
`uv run sim-train-reach --total-steps 3000000 --n-envs 12 --seed 0 --dr --out runs/ppo_reach/fix1_3M`.

### B2 — T10 acceptance: met (≥ 85 %), with two caveats

Command (plan's exact form): `uv run harness reach --backend sim --policy <attempt-3 reach.onnx> --random 100 --dr`. Policy: the 6 M-step `ACTION_SCALE` 0.03 artifact (`runs/ppo_reach/attempt3_6M_as003/`, not committed; the ONNX is `.gitignore`d).

| Run | Success (100 eps, DR) | Mean final dist | Mean time to success |
|---|---|---|---|
| `--max-vel 1.0` (plan default) | 89 % | 0.027 m | 1.83 s |
| `--max-vel 1.5` (matches the policy's 1.5 rad/s step) | 90 % | 0.025 m | 1.10 s |

Caveats:
1. **Policy scale.** The T10 threshold passes, but only with a policy trained at `ACTION_SCALE` 0.03. The plan's constant was 0.02, and that policy plateaued at about 55 %.
2. **Harness versus env.** The harness run uses seed-0 targets through the full path (home glide, safety filter, runner). It scores 90 %, while the env eval gave 82 % on different seeds. The gap is within sampling noise for n = 100 (standard error about 4 points), but the two are not the same test.

### B3 — Hardware tickets H1–H4 (user, not started)

Out of scope for this run by design. `calibrated: false` in `config/sim2real.yaml` blocks live LeRobot runs.

## Calibration (diagnosis, checker, auto-calibration core)

Work order: [HAIKU-CALIB-PLAN.md](../../_archive/HAIKU-CALIB-PLAN.md). Step 0 is `36cc2b8` (teleop tool and research notes). C1 is `a9f7899`, and C2 is `2f4429c`. No hardware was used. The cache files were only read, never written, and the live LeRobot bus is a stub that refuses to construct.

### Diagnosis (`uv run calib-check`, read-only, default cache paths)

Fleet stats: `config/calibration_stats_so101.json` (NVIDIA workshop, Apache-2.0, n=15 follower arms). The gripper is skipped because the PincOpen stats do not apply.

| Joint | Follower range (fleet) | σ-dev | Follower homing | Leader range | Leader σ-dev | Leader homing |
|---|---|---|---|---|---|---|
| shoulder_pan | 1905 (2725±32) | **−25.7** | −1964 | 2712 | −0.4 | −381 |
| shoulder_lift | 2476 (2350±77) | +1.6 | −1512 | 2615 | **+3.4** | −1026 |
| elbow_flex | 2128 (2222±9) | **−10.2** | −1636 | 2208 | −1.5 | 1947 |
| wrist_flex | 2286 (2329±17) | **−2.5** | −1707 | 2357 | +1.6 | −460 |
| wrist_roll | 4095 (full turn) | +0.6 | −2 | 4095 (full turn) | +0.6 | −1253 |

Zero location of follower minus leader, in degrees (indicative only): pan −126.6, shoulder_lift −38.1, elbow_flex +44.9, wrist_flex −109.3, wrist_roll +110.0.

What the plan predicted: follower pan (sweep incomplete), wrist_roll homing (−2 against −1253, about 110°), and elbow (2128 against 2222 ± 9). All three show up. Two findings were not in the plan. Follower `wrist_flex` is −2.5 σ, and leader `shoulder_lift` is +3.4 σ. The leader is compared with a follower-only fleet, so that row is a hint.

### What C1 and C2 provide

- **C1 (`calib-check`):** loads the cache files read-only and prints the table above. Fleet outliers (range beyond `n_std` σ) and homing offsets beyond ±2048 set the exit code, which is 1 on the real files. Frame offsets are printed but do not set the exit code, since the files cannot see the physical pose.
- **C2 (`calib/autocal.py`, simulation only):** `find_stop` creeps to a mechanical stop, unwrapping raw across 4095 → 0 and stalling on position error or on load. `calibrate_joint` homes the stop midpoint to 2047 using LeRobot's half-turn rule (`Homing = raw − 2047`). `manual_zero` homes a held pose to 2047 for wrist_roll. `fleet_profile` builds a default profile from the stats. Tests check the convention against copies of LeRobot's `_get_half_turn_homings` and `_normalize` (DEGREES).

### Two plan issues to decide with the user

1. **`zero_offsets_deg` cannot be implemented through homing.** LeRobot's DEGREES zero is the midpoint of the calibrated range. Homing moves the range and its midpoint together, so a homing-only shift does nothing to the degree zero. C2 refuses a nonzero offset with a clear error instead of faking it. A real shift needs an asymmetric range, which conflicts with "range = stops", so the mechanism is a decision for the user.
2. **Frame offsets are only indicative.** Each arm's zero sits at its own stop midpoint. The large follower-minus-leader values on lift, elbow and wrist_flex may come from differing stop geometry or from encoder mounting, and the files cannot tell which. Physical alignment is the ground truth.

Smaller points: a full-turn joint's zero is at presented 2047.5, so the plan's 2047 is half a count (0.04°) off. The stop estimate has about ±2 counts of error (0.2°) from read noise, and a live procedure should average several reads.

### Live steps left (Opus and the user, not done here)

1. `LeRobotJointBus` adapter over `FeetechMotorsBus`, reviewed with the user first (currently a stub that raises).
2. Safe joint order and a folded start pose, using `bench-check` first.
3. Capture a reference-arm profile (stops and `manual_zero` poses) on a known-good arm.
4. Re-calibrate the follower, starting with pan, elbow, and wrist_flex, with torque limits.
5. Check the leader against the fleet (shoulder_lift is out of range).
6. Re-test teleop alignment: the `teleop` tool, then the frame table from `calib-check`.

The calibration files in `~/.cache/huggingface/lerobot/calibration/` are untouched.

## 2026-10-17 — PincOpen model, reach acceptance met

- Model: `scene_pinc.xml` is now the default (PincOpen gripper, table 2.75 cm below the base).
- The first PincOpen run (`runs/ppo_reach/pinc_3M`) scored 76 % with DR and 78 % without, on 100
  fresh episodes. In a 200-episode failure analysis, the failures were targets **behind/above the base**
  (failed targets averaged x −0.04 m and z 0.40 m), coming from joint-space sampling with the arm folded
  over itself. Contacts were involved in only 2 % of failures.
- Fix `0d240df`: targets are rejection-sampled inside `TARGET_BOX` (x 0.10–0.40, y ±0.25, z 0.02–0.30 m,
  base frame), i.e. the table workspace in front of the robot.
- `runs/ppo_reach/pinc_box_3M` (3 M steps, 17 min): **95 % with DR / 100 % without** on 100 fresh episodes
  (mean final distance 0.9 / 0.4 cm). Training eval was 98–100 % over the last 0.3 M steps.
  → **T8 acceptance met.**
- Harness (`uv run harness reach --backend sim --policy runs/ppo_reach/pinc_box_3M/reach.onnx
  --random 100 --dr --seed 7`): **99 % success**, mean time to success 1.0 s (`runs/harness/20261017-232711`).
  → **T10 acceptance met.** The first harness run scored 78 % because the CLI sampled its own targets
  without `TARGET_BOX`. It now uses the same distribution as training.

## 2026-10-18 — first real zero-shot reach

- First live attempt: HOME failed 5/5. The arm was within 2°, but HOME's gripper target sat on the
  joint limit and the SafetyFilter margin made it unreachable within HOME_TOL. Fixed in `27657af`.
- `uv run harness reach --backend real --policy runs/ppo_reach/pinc_box_3M/reach.onnx --random 5 --live
  --max-vel 0.5`: **4/5 success** (FK on measured joints, 2 cm tolerance), 0.8–2.0 s to reach.
  Run: `runs/harness/20261018-120142`.
- The miss was the far-right, low target (0.261, −0.225, 0.089). The policy's running command
  (trained uncapped at 1 rad/s) ran ahead of the 0.5 rad/s cap. The arm overshot, and FK put the tip
  0.7 cm below the table at the end. Fixed in `a765f99`: the policy integrates at the deploy cap, and
  training randomizes the cap over 0.5–1.0 rad/s.
- Telemetry (`runs/telemetry/20261018-120145_harness_live.*`, the first real atlas data): peak |load|
  32 % (elbow), p95 ≤ 27 %. Temperatures were steady at 21–26 °C, with a **single-sample bus misread
  of 75 °C**, so atlas statistics must be robust (median/outlier rejection). Minimum voltage 10.8 V.
- **Re-run after `a765f99`** (same policy, same 5 targets, `--max-vel 0.5`, policy now integrating at the
  cap): **5/5**, all within 1.9 cm, 0.8–2.3 s (`runs/harness/20261018-120930`). The previously
  missed far-right target reached in 2.3 s. The integration fix alone closed the gap; the
  cap-DR retrain (`runs/ppo_reach/pinc_cap_3M`) is for robustness at other caps.
- **20-target run** (`pinc_box_3M`, `--max-vel 0.5`, `runs/harness/20261018-123358`): **20/20**, mean
  2.1 s to reach. While **parking** afterwards, the elbow stalled 33° short. The staged park folded the
  elbow while the shoulder was still raised (last reach ended at lift ≈ −3°), and sim confirms the
  fingers hit the table at ~47° of the fold. Fixed: parking now glides to HOME first (all joints), then
  folds. Parking ticks are logged to telemetry (`event="park"`).
- **Cap-DR retrain** `runs/ppo_reach/pinc_cap_3M` (vel cap U(0.5, 1.0) rad/s): env eval 96 % / 96 %; sim
  harness 94 % at 0.5 rad/s (old policy: 97 %). Real, same 20 targets (`runs/harness/20261018-123725`):
  **19/20**. The miss (target 0.214, −0.039, 0.142, closest to the base) is a policy fixed point: it
  freezes 5.9 cm away with near-zero actions. **Sim reproduces it on the same target (5.7 cm)**, so
  the twin predicts the real failure, not only the successes. Parking via HOME: no residuals, 463
  park ticks logged.
- **Decision:** the deployed reach policy stays `runs/ppo_reach/pinc_box_3M` (real 20/20, sim 97 % at
  0.5 rad/s). The integration-at-cap fix was what mattered; cap DR added nothing measurable.
- **First survey** (`--n 20`): 8 poses held, then it aborted on pose 8 (arm stretched forward, lift +41°).
  That was gravity sag (lift 3.5° low at 26 % load) beyond the 0.05 rad glide tolerance, not
  contact. The survey now accepts a timed-out glide as "reached with sag" when the error is
  ≤ 0.15 rad and load ≤ 60 %.
- **`atlas real`, first load calibration** (525 quasi-static samples): shoulder_lift measured load
  ≈ −0.52 × the twin's predicted gravity load (permille of tau_max), **r = −0.79**. The sign is the
  servo's load-direction convention. Elbow r = −0.08 and wrist_flex r = −0.37. STS3215 `Present_Load`
  is the PWM duty (≈ P × position error in position mode), so on low-gravity joints static friction
  dominates. Use tracking error/sag there, and treat load as a torque proxy only on shoulder_lift.
- **Full survey** (`runs/survey/20261018-124129`): **21/21 poses** (HOME + 20), 2 accepted with sag. Median hold error
  per joint (pan/lift/elbow/wflex/wroll): 0.5 / 0.7 / **1.8** / 0.9 / 0.5°.
  - The elbow holds ~1.8° short even at P=24. That's a systematic offset for the actuator fit.
  - Pan stuck **5.9° short** at a near-base left pose (EE 0.12, 0.18, 0.07). Pan has no gravity
    load, so this is friction at P=16 or cable drag. Candidate for a higher pan P, or inspect it.
  - Lift sag 3.5° at the far stretched pose (EE 0.39, −0.25, 0.28).
  - `atlas real` with 1702 static samples: lift gain −0.47 (r = −0.78), wrist_flex −0.29 (r = −0.59),
    elbow r = −0.17.

## 2026-10-18 — actuator real2sim (H3): `gap run | compare | fit`

- Real replay `runs/gap/20261018-125035_real` (7 motions, `--max-vel 1.0`, about 3 min, parked via
  HOME). Nominal sim (Menagerie STS3215 params), fed the *sent* commands: the driven joint's RMSE
  during its chirp was **68–78 mrad**, the real arm **lagged 80–100 ms** (4–5 ticks), and its overshoot
  was 100–170 mrad against 15–22 mrad in sim.
- `gap fit` (per joint from its chirp, delay grid widened to 0..6) → `config/actuator_fit.yaml`:
  kp ×0.20–0.22, damping ×2.8–5.2, delay 2–3 ticks (40–60 ms). The servos are much softer than the
  nominal model, which fits LeRobot P=16–24. **Caveat:** kp sits on its 0.2 lower bound and
  friction/armature on bounds for several joints, so the true optimum may lie outside. Widen the
  bounds and refit if the static offsets matter.
- Fitted twin (with per-joint delay; `gap compare --fitted`):
  - driven-joint chirp RMSE **8–21 mrad** (was 68–78);
  - chirp lag **0 ms** (was 80–100);
  - held-out `steps` **18.7 → 9.8 mrad**, held-out `sine_all` 25.5 → 18.8 mrad.
- Remaining: a static offset on lift (~18 mrad) and elbow (~10 mrad) across all motions. That's
  gravity sag / steady error, which these parameters don't model.
- **Wide-bounds refit (v2, current `config/actuator_fit.yaml`)**: kp ×0.06–0.07, damping ×1.7–4,
  friction ×8–18, armature ×3–5 (wrist_roll 0.23), delay 0–1. Nothing sits on a bound. Held-out:
  `steps` **6.6 mrad** (v1 9.8, nominal 18.7), `sine_all` **12.0** (v1 18.8, nominal 25.5). The static
  offset on held-still joints fell (lift ~18 → ~9 mrad, elbow ~10 → ~3), because the softer servo
  now sags physically. No artificial offset term needed. Both fits are archived in `runs/gap/fits/`.
- **Identifiability finding:** a synthetic chirp (truth kp ×0.8, damping ×1.5, delay 1) is matched to
  1.9 mrad with kp ×0.61 and friction ×0.25. kp, friction and armature trade off; delay and damping
  are identified. The fitter now uses log-scales, `diff_step=0.05` and 3 starts (the default step
  stalled in a delay-mimicking minimum). **Trust held-out prediction, not individual parameters.**
- **Fitted-model policy** `runs/ppo_reach/pinc_fit_3M` (`--actuator-fit`): env 98 % with DR / 100 % without.
  - Cross-eval (100 eps, success / mean final distance):
    - original policy: nominal twin 99 % / 0.6 cm, fitted twin 99 % / 0.5 cm, fitted+DR 95 %;
    - fitted policy: nominal 100 % / 0.8 cm, **nominal+DR 69 %**, fitted 100 % / **0.3 cm**, fitted+DR 98 %.
    It is more accurate on the fitted twin but narrower.
  - Real, same 20 targets, leader stowed (`runs/harness/20261018-141204`): **20/20**, mean 2.05 s
    against the original's 2.07 s. Indistinguishable, because the 2 cm early stop and the 0.5 rad/s
    cap saturate the test.
  - Added `harness reach --settle` (no early stop; judge the final pose, report median/p90 final
    distance). Nominal sim at 1.0 rad/s: original median 0.39 cm, fitted 0.70 cm. The real
    settle run decides which twin matches the arm.

## 2026-10-18 — settle test at 1.0 rad/s: the actuator fit does not transfer closed-loop

Same 20 targets, `--settle --max-vel 1.0`, leader stowed (taught pose, pan −77.3°):

| Policy | Within 2 cm at the end | Median final | p90 | Run |
|---|---|---|---|---|
| `pinc_box_3M` (nominal + broad DR) | **20/20** | **0.42 cm** | **0.83 cm** | `runs/harness/20261018-142938` |
| `pinc_fit_3M` (fitted actuators) | 17/20 | 0.62 cm | 2.31 cm | `runs/harness/20261018-143208` |

- Twin predictions vs real median: original 0.39 (nominal) / 0.5 (fitted) vs **0.42 real**; fitted
  policy 0.70 (nominal) / 0.3 (fitted) vs **0.62 real**. **For closed-loop reaching the nominal twin
  predicts the real arm better**, for both policies.
- The fitted policy reaches (min 0.0–0.5 cm) and then **hunts**: the distance reversed direction
  39–61 times per episode, ending 1.8–4.6 cm away.
  - Likely mechanism: the v2 fit's kp (×0.06) is too soft. kp is the weakly identifiable
    parameter (it trades off with friction/armature). A policy trained on sluggish servos pushes
    harder and overshoots on the stiffer real arm.
- **Decision:** the deployed reach policy stays `pinc_box_3M`. Don't train on the v2 fit.
- **Next for the actuator model:** identify kp separately from **static sag**. sag ≈ gravity
  torque / effective stiffness, and the survey already logs held poses with measured error. Then
  fix kp and fit only damping/friction/armature/delay on chirps. Validate on a *closed-loop*
  criterion (sim-vs-real settle of a fixed policy), not only open-loop replay.

## 2026-10-18 — oscillation guard (`Oscillation` end condition)

- Fails a skill when any arm joint reverses ≥ 8 times within 1 s with net travel < 0.05 rad
  (|dq| < 0.05 rad/s counts as still). It's the first end condition of the reach skill, ahead of
  `EEReached`/`TimeLimit`.
- Tuned on real telemetry: the `pinc_fit_3M` settle run (20/20 episodes hunting, ptp median 12.7°)
  is caught in all 20; the `pinc_box_3M` runs (60 calm episodes) give 0 false alarms.
- **Sim false alarms:** nominal sim, `pinc_box_3M`, 30 targets, `--settle --max-vel 1.0`: 25/30
  with the guard against 30/30 without. In sim the calm policy dithers on every joint at the goal
  (flagged windows: pan 29, elbow 32, lift 19, wrist_flex 21, wrist_roll 11; ptp median 38°). On the
  real arm the same policy had 1 window. An amplitude threshold can't separate sim dither from real
  hunting. This points to the nominal twin's low friction (the fit says real friction is 8–18×).
- **Decision:** the guard defaults to on for `--backend real` and off for sim/fake
  (`--oscillation-guard/--no-oscillation-guard` overrides; the run summary records it). Sim
  re-check without it: 30/30, median 0.42 cm.

## 2026-10-18 — static stiffness and a closed-loop twin check

New tools: `gap stiffness` (k from survey sag vs the twin's gravity torque), `gap fit --kp-from-sag
--out`, `harness reach --actuator-fit <yaml>` (sim twin with a fit, per-joint delays applied), and
`gap closed-loop <runs...>` (accuracy plus hunting: offline guard trip rate and command reversals
per second after 2 s).

- Static stiffness (3176 quasi-static survey samples): shoulder_lift 18 N·m/rad (r 0.78), wrist_flex
  5.5 (r 0.56). The others are P-scaled; elbow's own estimate is unreliable (r 0.18, narrow torque
  range). Nominal kp is 998.
- **v3 fit, kp pinned to sag:** every other parameter went to its lower bound, and chirp RMSE was
  40–100 mrad (v2: 5–18). Static sag isn't the dynamic stiffness. `config/actuator_fit.yaml`
  stays v2; v3 is archived at `runs/gap/fits/actuator_fit_v3_sag.yaml`.
- Closed loop, same 20 targets, `--settle --max-vel 1.0`:

| Run | Policy | Twin | Within 2 cm | Median / p90 cm | Guard trips | Cmd flips/s |
|---|---|---|---|---|---|---|
| real | box | – | 1.00 | 0.42 / 0.83 | **0.00** | **24** |
| real | fit | – | 0.85 | 0.62 / 2.31 | **1.00** | **51** |
| sim | box | nominal | 1.00 | 0.39 / 0.86 | 1.00 | 217 |
| sim | fit | nominal | 0.95 | 0.74 / 1.25 | 1.00 | 217 |
| sim | box | v2 | 0.95 | 0.35 / 1.01 | 0.00 | 4 |
| sim | fit | v2 | 1.00 | 0.23 / 0.51 | 0.10 | 3 |
| sim | box | v3 (sag kp) | 0.95 | 0.47 / 1.00 | 0.00 | 7 |
| sim | fit | v3 (sag kp) | 1.00 | 0.22 / 0.53 | 0.00 | 3 |

- No twin reproduces the real pattern (box calm, fit hunts). The nominal twin chatters far more
  than the arm, and the fitted twins far less. The real arm sits between them, which is why the
  broad-DR `pinc_box_3M` (trained around nominal with wide actuator DR) is the one that transfers.
- Next modelling candidates: stiff servo + backlash/deadband element; encoder quantization
  (0.088°) and the ~20 ms bus read in the sim observation path; then re-run this table.

