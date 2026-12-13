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

If step 5 fails on Linux: (a) Quest controllers (pose + trigger -> gripper) through ALVR, which
needs our own pose source; (b) the experimental Quest-standalone build (UE 5.8, Android); (c) a
Windows machine (the supported path, Quest Link).
