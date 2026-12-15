# SuperDex teleop on Ubuntu with a Quest 3 (SO-101 + PincOpen)

Status 2026-12-13: SO-101 + PincOpen runs in SuperDex physics (Python); Unreal not installed yet.

## What works now

`~/tools/project_superdex/.venv/bin/python -I src/robot_manipulator/sim/superdex_so101.py runs/urdf/so101_pinc/so101_pinc_nomimic.urdf`
(`uv run urdf-export` first). Arm holds a mid pose under gravity within 0.023 rad (servo PD,
kp 30, 3 N m clamp); gripper closes to -1.488 of -1.5 rad in 1 s; fingers parallel within 1e-7 rad.
Four lessons, all in the script:

1. PincOpen four-bar = SuperDex linear transmissions (as its 2F-85), multipliers from our MJCF.
2. Servo joints need the reflected rotor inertia (MJCF armature 0.028); without it the wrist and
   gripper oscillate.
3. Self-contact off for the bot's own links (as our MuJoCo twin); the PincOpen meshes are not
   closed surfaces and jam the linkage.
4. Forces on the shapeless 1 g coupler DOF do nothing (docs/UPSTREAM-BUGS.md #6): drive
   `pinc_right_arm` (= 0.5 x servo) instead.

## Route on Ubuntu (supported: Windows; Linux is "for development" per SuperDex)

| Step | Who | Size / note |
|---|---|---|
| 1. Unreal Engine 5.5 Linux binary from unrealengine.com/linux (Epic account sign-in) | you | ~25 GB zip, ~43 GB unpacked, can grow past 100 GB; unpack to `/data/UnrealEngine-5.5`, delete the zip |
| 2. `ninja` (+ cmake >= 3.25, present) then `python unreal/SuperDexUnreal/hydrate_plugins.py --ue-root /data/UnrealEngine-5.5` | agent | builds SuperDex libs with the engine's clang |
| 3. Open `SuperDexUnreal.uproject` in the editor (first open compiles the plugins) | you start it | long first compile |
| 4. SO-101 bot: import `so101_pinc_nomimic.urdf` in SuperDex Studio (bakes watertight colliders, writes `.superdex_bot`), add the transmissions/inertia/self-contact from the script | agent + Studio GUI | Studio is installed (`superdex-studio`) |
| 5. Quest 3 -> PC: ALVR (Linux, beta) -> SteamVR (installed) -> OpenXR -> Unreal VR preview | you (headset) | **risk:** Quest hand tracking through ALVR/SteamVR on Linux is unconfirmed |
| 6. Gripper mapping: SuperDex's OpenXR source gives hand poses; parallel gripper = thumb-index pinch distance -> gripper angle (the 2F-85 retarget maps thumb/index tips to the finger tips) | agent | `.superdex_ik` like `2f_85_ik_retarget_openxr_*` |

GitHub issues checked 2026-12-13 (issues before papers):
- ALVR forwards Quest hand tracking to SteamVR as skeletal/controller input; open bug
  [alvr-org/ALVR#2553](https://github.com/alvr-org/ALVR/issues/2553): the **left** hand's
  controls fail with SteamVR Input 2.0 (still on nightly; reporter suspects a wrong input path for
  the left hand). Right-hand teleop is unaffected. Nothing found on XR_EXT_hand_tracking pass-through.
- project_superdex has 7 issues, all closed, none on Linux teleop or on our coupler quirk (#6 in
  docs/UPSTREAM-BUGS.md), so that one would be a first report (after a repro on a bundled bot).

If step 5 fails on Linux: (a) Quest controllers (pose + trigger -> gripper) through ALVR, which
needs our own pose source; (b) the experimental Quest-standalone build (UE 5.8, Android); (c) a
Windows machine (the supported path, Quest Link).

## Minimal first try: a bundled bot, no SO-101 (decided 2026-12-13)

The SO-101 (5-DOF) is not the teleop target; the goal is to judge SuperDex teleop itself and
Unreal for realistic demos.

- Level: `Plugins/SuperDexExamples/Content/Sampler/L_Sampler` (workbench, task prefabs, switch between
  proxy hands, FR3 + DG-5F, Tianji + Wuji). Second: `Kitchen/L_Kitchen` (articulated objects, soft body).
- Bundled bots: grippers `2f_85`; hands `dg5f_long_seed`, `wuji_hand2_beta1`, `openxr` (proxy);
  arm+hand `fr3_v2_dg5f_long_seed`, `tianji_m6_wuji2_beta1`.
- Input: OpenXR hand tracking only (`SuperDexOpenXRPoseSource`); no desktop/mouse pose source.
- PC side: ALVR streamer 20.13.0 at `~/Desktop/alvr_streamer_linux` (dashboard registers the SteamVR
  driver; `openvrpaths.vrpath` currently lists no external driver, so re-register after the SteamVR
  update). Headset: ALVR client already installed. Toolchain: ninja 1.11.1, cmake 4.0.2.

## Ubuntu bring-up log (2026-12-13)

- Unreal 5.5.4 Linux (27.1 GB zip) unpacked to `/data/UnrealEngine-5.5` (62 GB, 233,237 files).
- `hydrate_plugins.py --ue-root /data/UnrealEngine-5.5`: builds; editor modules 111/111.
- Editor crashed on startup: Mochi ABI mismatch, upstream bug #7 in `docs/UPSTREAM-BUGS.md`.
  Local patch in the SuperDex checkout: `-DMOCHI_USE_SIMD=0` in `hydrate_plugins.py` (Linux flags).
- Bots then load, but every roboperator Blueprint fails: `SuperDexTeleop` is allow-listed for
  Win64/Android only in `SuperDexRobotics.uplugin`. Local patch: add `"Linux"`; it compiles clean
  (its Build.cs already drops the recorder off Win64). `SuperDexRecorder` stays Windows-only, so
  no session recording on Linux (matters for the record-then-path-trace demo idea).
- Both local patches: `git -C /data/tools/project_superdex diff`.
- VR attempt (17:45): editor (`-game -vr`) initialises OpenXR on SteamVR 2.19.7 (hand-tracking
  extension present), but `xrCreateSession` fails because **SteamVR's vrcompositor crashes on its own**
  (3 dumps, also before Unreal started): SIGSEGV at `libnvidia-glcore.so.580.196.07+0xd27374`, near-null
  read (0x6b), r15 non-zero. Same class as [alvr-org/ALVR#3230](https://github.com/alvr-org/ALVR/issues/3230)
  (NVIDIA 590+ crash in RenderDistort) but a different instruction, so that issue's SIGSEGV-handler
  patch would not match. Started with today's SteamVR update; ALVR + SteamVR worked earlier (Godot).
  Next tests: Steam Link instead of ALVR; SteamVR `previous` beta branch; then driver version.
- Look of the bundled scenes (desktop `-game -nohmd`, L_Kitchen): template materials, flat lighting,
  no texture detail. Realistic demos need asset work (scanned materials via Fab/Megascans, real
  lighting rig, cine camera) on top of engine features; Lumen/path tracing alone won't fix the look.
  Without a headset the pawn camera sits at the VR origin, so desktop screenshots need a placed
  CineCameraActor (editor) rather than `-game`.
- **VR working (23:35)**: the compositor crash was ALVR 20.13's compositor wrapper, not NVIDIA (see
  UPSTREAM-BUGS #8, resolution). Working stack: SteamVR 2.19.7 real compositor + ALVR nightly dev14
  (PC and Quest) + launch option `vrmonitor.sh %command%`.
- Standalone `-game` needs the runtime scene, not `L_Sampler` (no Mochi scene outside PIE):
  `L_RuntimeSceneLoad -SuperDexSceneFile=<repo>/assets/scenes/runtime_scene_load/runtime_scene_load.superdex_scene -SuperDexTaskFolder=<repo>/assets/scenes/runtime_scene_load/tasks`.
- Third local patch: `MochiGameInstanceSubsystem::ShouldCreateSubsystem` returns false on
  `PLATFORM_LINUX` ("Linux eval builds"), so no physics at runtime. Disabled with `#if 0`; then the
  scene loads in VR: 12 bots / 16 controllers, FR3+DG5F arms bound left/right, 7 tasks (B/N).
  Not yet checked inside the headset: image, hand tracking driving the hands. Paused 2026-12-15.
- Draft upstream issue for the Linux build problems: `docs/upstream-drafts/superdex-linux-editor-abi.md`.

## Next: SuperDex Quest operator driving MuJoCo / Newton (planned 2026-12-15)

SuperDex already splits teleop into an **operator** side (Unreal: OpenXR hands, clutch, retargeters)
and a **robot** side, joined by a TeleopNode backend. The `TeleopNodeZenoh` plugin carries it over
zenoh, protobuf `superdex.teleop.v1` (`DoubleArray`, `PoseArray`; `teleop.proto`), with a
header-only nanopb codec (`teleop_codec.h`) meant for robot-side C++. So the external sim is the
robot: subscribe to targets, step physics, publish states back (the operator's
`SuperDexEEGoalPublisher` poses its mesh from `arm_joint_states` by FK).

Topics (`TeleopTypes.h`, prefixed `/teleop/<robot>/`): out of Unreal `arm_pose_target` (EE pose,
no IK solved), `arm_joint_targets`, `hand_joint_targets`; back into Unreal `arm_joint_states`,
`hand_joint_states`, `arm_ee_pose_state`, `fingertip_pressures`. Defaults: 7 arm joints, 16 hand
joints, 5 hand sensors.

Plan:
1. Robot side without a headset first: a fake operator publishing a scripted `arm_pose_target`
   loop, so the sim bridge is testable on the desk (zenoh peer on `tcp/127.0.0.1:7447`).
2. MuJoCo robot node in **C++**: zenoh-pico + `teleop_codec.h` (CMake targets
   `TeleopNodeZenoh::teleop_msgs`, `zenohpico::lib`) + MuJoCo C API; IK for `arm_pose_target`
   (or use `arm_joint_targets` from SuperDex's own `SuperDexBotIKRetargeter`). Model: FR3 + hand
   from SuperDex assets or MuJoCo Menagerie (check which hand models exist there).
3. Newton robot node in Python (eclipse-zenoh + protobuf from the same `.proto`), same topics, so
   MuJoCo and Newton can be compared on the same operator stream.
4. Then VR: enable `TeleopNodeZenoh` in the project (default comm class), run
   `L_RuntimeSceneLoad` in VR, check hands drive the remote sim. Measure end-to-end latency
   (Header.stamp_ns) with n and an interval.
