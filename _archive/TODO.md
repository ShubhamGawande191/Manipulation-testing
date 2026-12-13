# Active Planner & Todo List

## Goals
- [x] **AprilTag World Anchor**: Detect AprilTag on the table to establish origin (0,0,0).
- [x] **Camera Calibration**: Calculate camera intrinsics/extrinsics using ChArUco board later.
- [x] **Coordinate Projection Script**: Convert 2D pixel to 3D world relative to anchor.
- [x] **Fix servo convergence issue**: Updated proportional gains statically derived from optics focal length (fx/fy) instead of hardcoding.
- [x] **Add pre-grasp verification**: Implemented pre-grasp geometric validation utilizing millimeter error check.
- [x] **Retry pick & place black cube**: Created `pick_black_cube.py` to leverage the new intrinsics logic.
- [ ] **Data Logging**: Save object coordinates to the local Skill Registry to prevent recalculations.

## MiniLab 3 project (see tracks/minilab/PLAN.md + _archive/EXECUTION-ROADMAP.md)
- [x] Phase 0 software harness (core/io/exec/eval + tests) — 2026-07-04
- [x] `uv run bench-check` hardware verifier + Claude skill — 2026-07-04
- [ ] Reconnect follower arm on a **direct USB port** (board not enumerating behind dock)
- [ ] Phase 0 exit run: scripted key-press primitive + scorer + parquet episode record
- [ ] LeRobot v3 API migration pass (record/replay against the new dataset format)
- [ ] MuJoCo sim (PLAN Phase 5): MJCF MiniLab 3 (keys=hinges+springs, faders=sliders),
      Menagerie `trs_so_arm100` for the arm; earlier smoke-value: collision-free primitive
      testing while the bench is occupied. Do after Phase 1, not before.
- [ ] Evaluate pixi (pixi.prefix.dev) as env manager — wins if we adopt RoboStack ROS2
      (conda-packaged ROS2 + Python in ONE env, no more `unset VIRTUAL_ENV` dance);
      keep uv until that decision. pixi reuses uv for PyPI deps, so migration is cheap.
- [ ] GitHub Projects board + prioritized issues (blocked on `gh auth login`; then run
      `_tools/github_backlog.sh`)

## PincOpen gripper (follower ID 6 — replaced stock gripper 2026-07-26)
- [x] Bring-up + range mapping + cycle test via direct serial (`robot_manipulator/gripper.py`;
      OPEN=2005, CLOSED=3200 steps; not back-drivable) — 2026-07-26
- [x] LeRobot follower calibration patched with measured gripper range — 2026-07-26
- [ ] Teleop grip test (leader arm) recorded on workspace camera
- [ ] **Autocalibration feature**: generalize the gripper's powered range-finding
      (torque-limited creep + load/current stall detection → write LeRobot calibration JSON)
      to all joints; replaces manual `lerobot-calibrate` sweeps — required for
      non-back-drivable joints like the PincOpen, convenient everywhere else
- [ ] Evaluate FACTR2 (https://jasonjzliu.com/factr2/) — force estimation from motor
      currents (NEXT) + force-informed BC resampling (FIRST); no force sensors needed,
      Feetech `Present_current`/`Present_load` is the same signal we already use for
      contact detection. Code not yet released ("coming soon") — watch the repo
- [ ] Upstream PR to CNURobotics/pinc_open_driver: mock.launch.py namespace + duplicate
      spawner fixes (patched locally in ~/ros2_ws/src/pinc_open_driver)

## Long-term
- [ ] Migrate to OOP SkillBase architecture
- [ ] Explore IL/RL policies with "synthetic depth"
