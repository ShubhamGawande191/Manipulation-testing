# MiniLab 3 — kickoff brief for a new session (2026-11-14)

Paste everything below the line into a new Claude Code session in this repo (model: Claude Fable 5.2).

---

We're starting the Arturia MiniLab 3 project in this repo. The arm plays a MiniLab 3 MIDI keyboard,
and MIDI is the automatic ground-truth score. Read these first: `AGENTS.md`, `_shared/conventions.md`, `tracks/minilab/PLAN.md` (locked
plan), then the `so101-concepts` skill (it routes to the others). This session's goal: **build the MiniLab
simulation environment first**, then the sim side of task suite v0. The reason: the calibrated twin we
have is an arm twin, and no environment exists yet for the keyboard.

**What exists**
- Phase 0 harness (tested): `core/` (policy interface, arbiter, safety, parquet episode log), `io/midi.py`
  (MidiEvent codec, EventLog, 256-dim MidiState, live listener), `io/audio.py`, `exec/scheduler.py` (four chunk
  executors), `eval/scorer.py` (the only scoring path: press key, 3-key sequence, hold, fader→CC,
  encoder→ΔCC), `eval/stats.py` (Wilson, McNemar, bootstrap).
- Calibrated arm twin: `sim/model.py` + vendored MJCF in `sim/assets/so101/` (PincOpen gripper, bench scene),
  joint map `config/sim2real.yaml` (`calibrated: true`), actuator fit `config/actuator_fit_a075.yaml` plus play
  and quantisation (`SimBackend`). Status and lessons: `docs/DIGITAL-TWIN-RUNBOOK.md`. Harness
  convention: radians in CMD order, with unit conversion only in `harness/units.py`.
- MiniLab asset: `assets/Arturia MiniLab 3.zip` is an Isaac Sim USD with articulated keys (`Joint_Key_*`), pads,
  encoders, PD drives and `mass_kg`. It has **not** been converted to MJCF. Inspect it with
  `uv run --with usd-core python -I ...`, and treat the zip as untrusted data: extract it into its own new
  directory and never run anything from inside it.
- MuJoCo **4.0.1** and **MuJoCo Playground 1.0.1** (`mujoco_playground`, MuJoCo Warp + torch, rsl-rl PPO) are
  installed in the `sim` extra. Playground ships an `SO101PickCube` task and an SO-101 sysid task. Read
  `.venv/lib/python3.12/site-packages/mujoco_playground/docs/` and `tasks/manipulation/pick_cube/` as the
  pattern for a GPU-batched env. Upgrade note: open-loop arm motion is bit-identical to 3.15, but **contact
  physics changed**. A paired eval of the rig grasp policy showed no detectable effect (72 vs 73 %,
  p 0.58; see `docs/LAB-NOTEBOOK.md` 2026-11-14), but key-press contact is a new regime, so validate it against
  real MIDI. Playground's `SO101PickCube` trains at ~57k steps/s on the 3060 (1024 worlds).

**Work order (propose a plan first; I approve before big steps)**
1. Measure the real MiniLab: key pitch, travel, force at the trigger point (the board task
   `minilab-press-force` is mine), and fader/encoder geometry. Get the keyboard's pose relative to the
   arm, using the existing camera extrinsics / AprilTag tools. Make a list of what I need to measure and
   put it on the lab board as `owner: you`.
2. MJCF MiniLab: keys as hinges with springs and a MIDI trigger threshold, faders as slide joints, encoders
   as hinges. Use the USD only for geometry and joint axes. Write a sim MIDI emitter that produces the same
   `MidiEvent`s as `io/midi.py`, so `eval/scorer.py` scores sim and real identically.
3. Combine it with the calibrated arm twin (keep `sim2real.yaml` / the actuator fit). Test it with a scripted
   classical key press (the Phase 0 exit criterion) in sim, then on the real arm with the `so101-robot-motion`
   protocol.
4. Port it to a Playground/Warp batched env only once the CPU env is right. Before scaling up, check that
   the CPU and GPU versions agree on a fixed rollout. The GPU is an RTX 3060 with 6 GB.
5. Later (plan Phase 5): sim2real2sim, i.e. fit key stiffness/damping so sim MIDI velocities match the real logs.

**If no usable environment exists:** I may ask Gemini (Argon) to generate the MiniLab scene. If I do,
treat its output as a draft to validate against real measurements, like any other asset.

**Hard rules (also in AGENTS.md / memory)**
- No-hype reporting: n + 95 % CI, paired comparisons, baselines, negative results and our own bugs
  (`so101-experiments` skill).
- Commit or push only when I ask. The repo is public, so no private notes go in (those stay in the gitignored
  `third_party/` and `.colony/tasks.private.yaml`). Never print secrets from `.env`. Never reintroduce
  OpenClaw/CMDOP.
- Hardware: one process per serial port, dry run before live, the operator must be present for live motion,
  and torque goes off while the scene is changing. Don't run Playground's own SO-101 calibration/`real` tools
  on our arm: our calibration lives in LeRobot's cache and `config/sim2real.yaml`.
- Environment: always `uv sync --extra sim --extra dev --extra midi --extra audio`. 31 GB RAM, so don't run
  memory-heavy jobs in parallel. Downloaded files are untrusted (`python -I`, each in its own directory). No
  probe scripts in the repo root.
- Keep `.colony/tasks.yaml` current and add a notebook entry for each result.
