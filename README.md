# SO-101 Robot Manipulation Lab

Can a low-cost arm learn manipulation that survives a **real home**: cluttered counters, odd
lighting, a sock where you would never expect one? This lab tests control methods and learned
policies on the SO-101 (Feetech STS3215 servos), with a calibrated MuJoCo twin and photoreal
Blender scenes generated from the robot's own cameras.

**Task board (done / in progress / to do):** https://github.com/users/ShubhamGawande191/projects/10

![Kitchen counter with the SO-101, long-tail objects and dirt](tracks/blender-pipeline/scene/kitchen_v3_longtail_room.jpg)

## What we are building

Most robot datasets are clean. Real homes are not, and that is where policies (and LLMs) fail.
We generate **realistic, failure-seeking home scenes** seen exactly as the robot sees them, and
test whether out-of-place objects break policies more than ordinary clutter does.

| Overview camera (calibrated lens) | Wrist camera | 
|---|---|
| ![overview](tracks/blender-pipeline/scene/kitchen_v3_longtail_workspace_cam.jpg) | ![wrist](tracks/blender-pipeline/scene/kitchen_v3_longtail_wrist_cam.jpg) |

### Paired scenes: out-of-place object vs ordinary object of the same size
Each seed builds two versions of one scene: left with long-tail objects (sock, phone, napkin,
plastic bag, pen, coins, hair tie), right with each swapped for an ordinary kitchen object of equal
footprint and height. Layout and lighting (sun direction, lamps, sky, day / evening / night) vary
per seed. A check rejects pairs whose objects settle differently or hide the target by different
amounts, so a failure can be blamed on *what* the object is, not on how much it covers.

![Six paired scenes](tracks/blender-pipeline/scene/batch_pairs_s3-s8.jpg)

### Next: the SO-101 plays a real MIDI keyboard (trailer)

[![SO-101 twin playing Jingle Bells on a MiniLab 3 (click for the video)](docs/media/minilab-trailer.jpg)](https://github.com/ShubhamGawande191/Manipulation-testing/releases/tag/minilab-trailer-2026-12-15)

**[Watch the 35 s trailer](https://github.com/ShubhamGawande191/Manipulation-testing/releases/tag/minilab-trailer-2026-12-15)**: the MuJoCo twin of our SO-101 plays Jingle Bells at 120 bpm
on an Arturia MiniLab 3, rendered in Blender, with a piano sound made from the notes the arm
actually played (51/51 on time) and lyrics timed to them. It is a trailer, not a result:

- It is simulation. The MiniLab model is a draft (keys not yet measured), and a contact audit
  shows the fingertips still push unplayed keys most of the way to sounding, which MIDI cannot
  see ([issue](tracks/minilab/issues/001-mispress-margin-unplayed-keys-reach-80.md)).
- The arm sits above the desk because the real arm is mounted a little above the table.
- The joint speed cap is 3 rad/s; the real arm has been tested to 1 rad/s.

Next is the real arm on the real keyboard: scripted planner with practice from MIDI first, then
ACT, SmolVLA, ManiFlow, RL and sampling MPC compared on the same task, across servo gains and
speeds ([plan](tracks/minilab/PLAN.md)).

**On-Call, a notification remix** (simulation, draft keyboard geometry): the arm triggers pager, chat and
call sounds, 58 of 58 notes on time at 120 bpm and 1 rad/s, over a backing track. The song is written for what
the arm can do; on 10 misplaced keyboards it was clean on 9 after practice
([notes](docs/LAB-NOTEBOOK.md), [song](config/songs/oncall.yaml)): `uv run minilab-sim video --song oncall --bpm 120`.

## Capabilities today

| | What works | Details |
|---|---|---|
| **Scenes** | One-scene kitchen in Blender Cycles from free scanned assets (Poly Haven, R2S2R products); dirt, wear, crumbs, spills, cables; renders from the robot's calibrated cameras (~1 min per view, $0) | [scene README](tracks/blender-pipeline/scene/README.md) |
| **Long tail** | Procedural out-of-place objects placed free, near the target or on top of things; per-scene metadata (class, placement, distance, target visibility per camera) | [longtail.py](tracks/blender-pipeline/scene/longtail.py) |
| **Physics** | Objects of interest settle in MuJoCo as convex hulls, everything else static; guards for objects that fall off or tunnel | [settle.py](tracks/blender-pipeline/scene/settle.py) |
| **Real lighting reference** | Brightness and colour statistics from 6 EPIC-KITCHENS kitchens; lighting presets calibrated to that range | [scene README](tracks/blender-pipeline/scene/README.md) |
| **Digital twin** | MuJoCo twin of the bench (PincOpen gripper, calibrated wrist + overview cameras, joint offsets) | [runbook](docs/DIGITAL-TWIN-RUNBOOK.md) |
| **Servo to policy** | Measured what the hobby servo does to learned behaviour: sag under gravity, direction-dependent stopping, a settle trim that halves fingertip error (10.5 → 4.9 mm) | [write-up](docs/blog/so101-servo-to-policy/README.md) |
| **Sim reach policies** | PPO reach policies trained in MuJoCo, run zero-shot on the real arm (best: 20/20, median 0.42 cm) | [write-up](docs/blog/so101-servo-to-policy/README.md) |

| Servo holds like a spring (sags under load) | Settle trim halves fingertip error |
|---|---|
| ![spring](docs/blog/so101-servo-to-policy/figs/02_servo_is_a_spring.png) | ![trim](docs/blog/so101-servo-to-policy/figs/06_settle_trim.png) |

## How we work
Literature first, then the cheapest experiment that answers the open question. Every result
carries n and a 95 % interval, comparisons are paired on the same seeds, and negative results and
our own bugs are reported (see the scene README for the bugs the physics check exposed).

<details>
<summary>Earlier progress log (setup and ROS2 route)</summary>

### Done

- [x] **Project scaffolding** — Git repo, uv venv, pyproject.toml, directory structure
- [x] **LeRobot 0.5.0 API integration** — arm configs, calibration/teleoperation wrappers
- [x] **Hardware discovery** — USB serial ports, cameras, motor IDs
- [x] **Follower arm calibrated** — saved to `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_so101_follower.json`
- [x] **Smoke tests passing** — 2/2 (import-level, no hardware required)
- [x] **Pushed to GitHub** — `git@github.com:ShubhamGawande191/Manipulation-testing.git`
- [x] **ROS2 Jazzy workspace built** — 8 packages in `~/ros2_ws/` (so101_bringup, feetech_ros2_driver, etc.)
- [x] **Udev rules** — `/dev/so101_follower` (serial: 5AA9017934), `/dev/so101_leader` (serial: 5AA9017169)
- [x] **Follower bringup verified** — joint states streaming on `/follower/joint_states`, `forward_controller` + `joint_state_broadcaster` both active
- [x] **agent-ros-bridge v0.6.1** — cloned to `~/ros2_ws/src/agent-ros-bridge/`, installed in `.venv`
- [x] **SO101 bridge plugin created** — `so101_bridge.py` with `SO101Controller` + `SO101Plugin`
- [x] **Bridge launcher created** — `launch_bridge.py` with WebSocket transport on port 8765
- [x] **MiniLab Phase 0 harness (software)** — 2026-07-04: `core/` (policy interface, arbiter, safety, episode log), `io/` (MIDI event log + state vector, audio), `exec/` (sync_replan / temporal_ensemble / async_client / rtc executors), `eval/` (MIDI scorer, task suite v0); 33 new unit tests green (`uv run pytest`), MiniLab 3 verified live over `mido`/rtmidi (`uv run pytest -m hw`)

- [x] **Harness + MuJoCo sim, software (branch `harness-sim2real`)** — `harness/` (units, backends, safety filter, skill runner, trajectory log, ONNX policy, `harness reach` CLI), `sim/` (vendored SO101 MJCF, FK/Jacobian, `SO101Reach-v0` with domain randomization, PPO training, ONNX export), `sim/gap/` (motion scripts, replay, compare, actuator fit). Work order and evidence: `tracks/harness-sim2real/HARNESS-SIM2REAL-PLAN.md`, `tracks/harness-sim2real/harness-sim2real.md`
- [ ] **Sim reach policy** — best policy reaches 82 % (DR, 100 episodes) against the 90 % target; harness acceptance (≥ 85 %) passes at 89–90 %. Details and the `ACTION_SCALE` decision: `tracks/harness-sim2real/harness-sim2real.md`

### Next Up

- [ ] **Hardware tickets H1–H4** (user, on the bench) — PincOpen payload, joint map calibration (`config/sim2real.yaml`), gap capture + fit, real reach at `--max-vel 0.5`

- [ ] **Test bridge end-to-end** — launch bridge, send `arm.get_state` / `arm.home` via WebSocket
- [ ] **Camera integration** — subscribe to ROS2 image topics, test `arm.camera` command
- [ ] **Pick & place** — vision-guided: detect black cube or colored ball → place into pink container
- [ ] **MiniLab Phase 0 exit criterion** — scripted classical primitive presses a key on the MiniLab 3 and passes task suite v0 with a logged episode record (see `tracks/minilab/PLAN.md`, `_archive/phase0-mvp-harness.md`)

### Paused / Abandoned

- ⏸️ **Leader arm calibration** — motor ID 2 has a loose cable, needs physical fix
- ❌ **OpenClaw/CMDOP agent** — abandoned in favor of ROS2 route; code, dependency and agent removed 2026-10-10 (security concerns)

</details>

---

## Hardware

| Component | Details |
|---|---|
| Follower arm | SO101 12V — Feetech STS3215 servos × 6 (IDs 1-6), `/dev/so101_follower` |
| Leader arm | SO101 12V — Feetech STS3215 servos × 6 (IDs 1-6), `/dev/so101_leader` (motor 2 broken) |
| Workspace camera | eMeet C950 (USB3, index 0) |
| Wrist camera | eMeet C950 (USB1, index 2) |

### Joint ordering (important!)

The forward controller and joint_states use different orderings:

| Forward controller (command order) | joint_states (alphabetical) |
|---|---|
| 0: shoulder_pan | 0: elbow_flex |
| 1: shoulder_lift | 1: gripper |
| 2: elbow_flex | 2: shoulder_lift |
| 3: wrist_flex | 3: shoulder_pan |
| 4: wrist_roll | 4: wrist_flex |
| 5: gripper | 5: wrist_roll |

The `SO101Controller` in `so101_bridge.py` handles this mapping automatically.

---

## Architecture

```
┌─────────────────────┐     WebSocket      ┌──────────────────────┐
│   AI Agent / CLI    │ ◄──── :8765 ─────► │  agent-ros-bridge    │
│   (wscat, Python)   │                     │  (Bridge + Plugins)  │
└─────────────────────┘                     └──────────┬───────────┘
                                                       │
                                            ┌──────────▼───────────┐
                                            │   SO101Plugin        │
                                            │   SO101Controller    │
                                            └──────────┬───────────┘
                                                       │ rclpy
                                    ┌──────────────────┼─────────────────┐
                                    │                  │                  │
                        ┌───────────▼──┐   ┌───────────▼──┐   ┌─────────▼────┐
                        │ /follower/   │   │ /follower/   │   │ /follower/   │
                        │ joint_states │   │ forward_     │   │ cam_*/       │
                        │ (subscribe)  │   │ controller/  │   │ image_raw    │
                        │              │   │ commands     │   │ (subscribe)  │
                        └──────────────┘   │ (publish)    │   └──────────────┘
                                           └──────────────┘
                                                  │
                                     ┌────────────▼────────────┐
                                     │  ros2_control +         │
                                     │  feetech_ros2_driver    │
                                     │  (controller_manager)   │
                                     └────────────┬────────────┘
                                                  │ USB serial
                                     ┌────────────▼────────────┐
                                     │  SO101 Follower Arm     │
                                     │  /dev/so101_follower    │
                                     └─────────────────────────┘
```

### WebSocket API (via SO101Plugin)

| Command | Parameters | Description |
|---|---|---|
| `arm.get_state` | — | Returns joint positions (rad + deg) |
| `arm.home` | — | Move to home: `[0, -1.57, 1.57, 0, 0, -0.4]` |
| `arm.move_joints` | `{"joints": [6 floats]}` | Move to target joint positions (radians) |
| `arm.gripper` | `{"position": 0.0-1.0}` | 0 = open, 1 = closed |
| `arm.stop` | — | Emergency stop (hold current position) |
| `arm.camera` | `{"camera": "workspace"}` | Get latest camera image |

Example (with wscat):
```bash
wscat -c ws://localhost:8765
> {"command": {"action": "arm.get_state"}}
> {"command": {"action": "arm.home"}}
> {"command": {"action": "arm.gripper", "parameters": {"position": 0.0}}}
```

---

## Quickstart

### Prerequisites

- Ubuntu 24.04 with ROS2 Jazzy (`sudo apt install ros-jazzy-desktop`)
- `ros-jazzy-ros2-control` + `ros-jazzy-ros2-controllers`
- Python 3.12 + [uv](https://docs.astral.sh/uv/)

### 1 — Clone and install

```bash
git clone git@github.com:ShubhamGawande191/Manipulation-testing.git
cd Manipulation-testing
uv sync
```

### 2 — Build ROS2 workspace (first time only)

```bash
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-skip rosbag_to_lerobot so101_inference
colcon build --packages-select rosbag_to_lerobot so101_inference
```

### 3 — Launch follower arm

```bash
# Terminal 1
source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch so101_bringup follower.launch.py \
    hardware_type:=real \
    usb_port:=/dev/so101_follower \
    use_rviz:=false
```

### 4 — Launch agent-ros-bridge

```bash
# Terminal 2
source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
cd /home/beelzebub/Desktop/RobotManipulator
uv run python -m robot_manipulator.scripts.launch_bridge
```

### 5 — Send commands

```bash
# Terminal 3
wscat -c ws://localhost:8765
> {"command": {"action": "arm.get_state"}}
> {"command": {"action": "arm.home"}}
```

---

## Project Layout

The repo follows ICM (Interpretable Context Methodology): numbered stage folders carry the order,
one `CONTEXT.md` contract per working folder, and status lives in files. Agents start at `AGENTS.md`.

```
AGENTS.md                 ← entry point: routing table + hard rules (CLAUDE.md just imports it)
CONTEXT.md                ← the lab pipeline in one screen
stages/                   ← 01_bench-check → 02_twin-calibration → 03_sim-experiment
                            → 04_real-trial → 05_report (each: CONTEXT.md + output/)
tracks/                   ← one folder per research track (minilab, rig-autoreset,
                            harness-sim2real); _index.md is generated
docs/                     ← runbook, lab notebook, benchmarks, upstream bugs, blog
_shared/conventions.md    ← control paths, units, joint order, hardware, sim
_templates/               ← blank stage / track / check files
_tools/                   ← links.py (walk test), index.py (track index), repo scripts
_archive/                 ← superseded plans, kept for history
.claude/skills/           ← agent procedures (start at so101-concepts)
.colony/tasks.yaml        ← the lab board
src/robot_manipulator/    ← the Python package (harness, sim, rig, calib, hw, io, eval, ...)
tests/                    ← pytest (hardware tests marked hw, deselected by default)
config/                   ← bench configs (sim2real.yaml, cameras.yaml, rig.yaml, minilab.yaml, ...)
integrations/             ← Bot Crossing feed, cuRobo benchmarks
```

### ROS2 workspace (`~/ros2_ws/src/`)

| Package | Description |
|---|---|
| `so101-ros-physical-ai/` | SO101 bringup, description, teleop, MoveIt config (from legalaspro) |
| `feetech_ros2_driver/` | ros2_control hardware interface for STS3215 servos |
| `agent-ros-bridge/` | AI agent ↔ ROS2 bridge framework |

---

## Stack

| Library | Version | Purpose |
|---|---|---|
| [LeRobot](https://github.com/huggingface/lerobot) `[feetech]` | 0.5.0 | Servo control, calibration, recording |
| [agent-ros-bridge](https://github.com/legalaspro/agent-ros-bridge) | 0.6.1 | AI agent ↔ ROS2 WebSocket bridge |
| [ROS2 Jazzy](https://docs.ros.org/en/jazzy/) | — | Robot middleware, ros2_control |
| [uv](https://docs.astral.sh/uv/) | 0.9.0 | Python package/venv manager |

---

## Key Files & Calibration

- **Follower calibration**: `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_so101_follower.json`
- **ROS2 follower joints config**: `~/ros2_ws/src/so101-ros-physical-ai/so101_bringup/config/hardware/follower_joints.yaml` (updated with real calibration values)
- **Udev rules**: `/etc/udev/rules.d/99-so101.rules`

---

## Troubleshooting

**Permission denied on `/dev/ttyUSB*` or `/dev/ttyACM*`**
```bash
sudo usermod -aG dialout $USER   # log out and back in
```

**Camera indices shifted after reboot**
```bash
uv run bench-check                # full bench check (arm + cameras + MIDI)
uv run lerobot-find-cameras opencv
```

**ROS2 build fails with catkin_pkg / venv leaking**
```bash
unset VIRTUAL_ENV
# Remove .venv from PATH, then:
cd ~/ros2_ws && rm -rf build install log && colcon build --symlink-install
```

**Check USB devices**
```bash
v4l2-ctl --list-devices
lsusb
ls -la /dev/so101_*
```

---

## Credits

This lab stands on other people's work. Assets and data that we only download are not
redistributed here; renders in this repo contain them and are credited below.

**Repo structure**
- [RinDig/icm-architect](https://github.com/RinDig/icm-architect) (MIT): the ICM workspace layout
  (numbered stages, one contract per folder, state on disk) used for `AGENTS.md`, `stages/`, `tracks/`.

**Robot, models and control**
- [TheRobotStudio SO-ARM100 / SO-101](https://github.com/TheRobotStudio/SO-ARM100) and
  [Hugging Face LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0): the arm and its control stack.
- [MuJoCo Menagerie `robotstudio_so101`](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0):
  the vendored SO-101 MJCF and meshes (`src/robot_manipulator/sim/assets/so101/SOURCE.md`).
- [Pollen Robotics PincOpen](https://pollen-robotics.github.io/PincOpen/) (CC BY-SA 4.0) gripper design;
  [CNURobotics/pinc_open_driver](https://github.com/CNURobotics/pinc_open_driver) (Apache-2.0) meshes and kinematics.
- [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) (Apache-2.0),
  [Gymnasium](https://github.com/Farama-Foundation/Gymnasium), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3),
  [ONNX Runtime](https://github.com/microsoft/onnxruntime): simulation, training and deployment.
- [legalaspro/so101-ros-physical-ai](https://github.com/legalaspro/so101-ros-physical-ai): the ROS2 packages
  the `~/ros2_ws/` workspace is built from (`so101_bringup`, hardware configs).
- [NVlabs cuRobo](https://github.com/NVlabs/curobo) (IK benchmark, `integrations/curobo/`) and Meta SuperDex
  (`tracks/multi-sim/`), run in their own environments.

**Scenes and data**
- [Blender](https://www.blender.org/) (Cycles) renders every scene image.
- [Poly Haven](https://polyhaven.com/) (CC0): HDRIs, PBR textures and models in the kitchen scenes.
- [InSpatio R2S2R](https://huggingface.co/datasets/inspatio/R2S2R) (CC BY 4.0): supermarket product models
  in the scenes; the R2S2R paper (arXiv 2612.21930) shaped our lighting and deployment checks.
- [EPIC-KITCHENS-100](https://epic-kitchens.github.io/) (Damen et al., IJCV 2022; CC BY-NC 4.0): six videos
  used locally as a real-kitchen lighting reference. Only summary statistics are in this repo.
- [Infinigen](https://github.com/princeton-vl/infinigen) (BSD-3): trialled for room layout.

**Ideas and methods** (details and critiques in `docs/LITERATURE-SIM2REAL.md`)
- [Tune to Learn](https://younghyopark.me/tune-to-learn/) (Bronars, Park, Agrawal): controller gains vs
  learning, the starting point of the servo study.
- MolmoSpaces-CommonSense (arXiv 2610.41377) and FATE-VLA (arXiv 2606.02307): clutter and failure-seeking
  evaluation; our paired long-tail design targets the gap between them.
- [google-research/robopianist](https://github.com/google-research/robopianist): the MIDI-scored task design
  for the MiniLab track.

**Tools**
- [arjun988/blender-skills](https://github.com/arjun988/blender-skills) (MIT): ten of its Blender skills,
  adapted for headless use, in `.claude/skills/blender-*` (licence in each folder).
- [Station-Sciences/bot-crossing](https://github.com/Station-Sciences/bot-crossing) (MIT): the lab board
  integration (`integrations/bot-crossing/`).

## Security & dependency policy

- Secrets live in `.env` only (gitignored). Never commit tokens; rotate anything that leaks.
- `.github/dependabot.yml` opens grouped weekly update PRs (uv lockfile + actions). Merge only with green `uv run pytest`. Full-tree refresh: `uv lock --upgrade` (last done 2026-07-04).
- Treat Dependabot *alerts* (Security tab) as the queue; the weekly PR usually clears them.
