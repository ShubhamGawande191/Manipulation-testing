# Upstream bugs found while building this lab

Bugs in third-party frameworks we hit, each checked against the **latest upstream** before
being called a bug, with a minimal reproduction, the workaround we use, and a draft issue. Ready to
file ones are on the lab board (`.colony/tasks.yaml`, `owner: you`). Add new ones here as they
come up: library + version, repro, workaround, candidate fix, upstream status.

## Where contributions land (scouted 2026-12-15)

Last 200 merged PRs and last 100 closed issues per repo, from GitHub. Upstream commits carry only
the user's name: mujoco_warp and newton-neural reject AI co-author lines.

| repo | outside PRs merged | typical outside PR | time to merge | notes |
|---|---|---|---|---|
| newton-physics/newton | 37 / 200 | ~110 lines, 3 files: collision, perf, importer fixes | ~39 h | most open to outsiders: 17 of 27 fixed outside bug reports were fixed by outside PRs (labels stability, collision, vbd, builder). EasyCLA. `AGENTS.md`: regression test must fail before the fix. |
| google-deepmind/mujoco | most (Copybara sync) | ~50 lines, 2 files: sysid, USD, loader bugs | ~11 days | Google CLA; 12 of 96 outside issues closed as not planned. |
| google-deepmind/mujoco_warp | 57 / 200 | ~110 lines: colliders, sensors, solver helpers | ~6 days | Google CLA; plain-prose PR body; no AI co-authors. |
| mujocolab/mjlab | 63 / 200 | ~40 lines: bug fixes in envs, actuators, viewer | ~10 h | fast; features need an issue first. |
| newton-physics/newton-neural | core team only so far | - | - | young (Nov 2026); reviewing open PRs (e.g. #8 NeDO) is the entry point. |
| facebookresearch/project_superdex | none (internal mirror) | - | - | contribute via issues; ours: #6, #7 below. |

Candidates from our own work: NeDO PR #8 review (2 of 9 examples fail on an RTX 3060, `tracks/nedo-solver/verdict.md`);
SuperDex Linux issues (#7 here + the runtime-physics guard and teleop allow-list in
`tracks/multi-sim/SUPERDEX-TELEOP.md`). Ask before posting anything.

| # | Library | Bug | Upstream status (2026-10-20) | Ready to file |
|---|---|---|---|---|
| 1 | cuRobo | `RobotBuilder` CUDA device assert when mimic followers' leader joint has no geometry | **present on main** (`78fd485`), not reported | ✅ issue (+ PR possible) |
| 2 | mjcf-urdf-simple-converter | unlimited MJCF hinges exported as `revolute` with limits `[0, 0]` | **present on main**, not reported | ✅ issue + small PR |
| 3 | cuRobo | config saved by `RobotBuilder.save` can't be loaded (`load_collision_spheres` twice) | fixed on main after v0.8.0 | — (ask for a release?) |
| 4 | cuRobo | `lock_joints` with a joint not in the tree: bare `KeyError` | fixed on main (clear `ValueError`) | — |
| 5 | cuRobo | IK with `self_collision_check=False` and no scene: seed stage has no costs (`torch.cat` of empty list) | seen with our SO-101 config only; **not reproduced with Franka** | needs a minimal repro |
| 6 | SuperDex 1.1.0 | DOF forces on a shapeless, near-massless link (MJCF-style four-bar "coupler") have no effect, even with gravity off and no transmissions | not yet checked against main | needs a repro on a bundled bot |
| 7 | SuperDex (main `1f8d46d`) | Linux editor: `hydrate_plugins.py` builds Mochi with `-mavx2` (SIMD types 16/32-byte aligned) while the editor modules compile it with `MOCHI_UNREAL_LINUX_EDITOR=1` (scalar, 4-byte aligned); 54 struct layouts differ and the editor segfaults on startup in `USuperDexBot::MaterializeSensorParamFiles` | **present on main**, no issue (searched 2026-12-13) | ✅ issue (+ PR possible) |
| 8 | ALVR 20.13 Linux compositor wrapper + SteamVR 2.19.7 (NVIDIA) | `vrcompositor` SIGSEGV in `libnvidia-glcore` right after "Startup Complete" whenever ALVR 20.13's `vrcompositor-wrapper` (Vulkan layer + DRM-lease shim) is installed; same on NVIDIA 580.178.04/580.196.07 and SteamVR current/`previous` | **resolved locally 2026-12-13**: restore SteamVR's real compositor + ALVR nightly `v21.0.0-dev14+nightly.2026.11.08` (direct-mode API, alvr-org/ALVR PR 3398; see ALVR#3484, #3296, #3466) | nothing to file; known upstream |

Repro script for the cuRobo items: `integrations/curobo/upstream_repros.py` (uses only cuRobo's
bundled Franka). Run it against the installed release and against main:

```bash
~/tools/curobo/.venv/bin/python integrations/curobo/upstream_repros.py
git clone --depth 1 https://github.com/NVlabs/curobo ~/tools/curobo-main   # pure Python + Warp
PYTHONPATH=~/tools/curobo-main ~/tools/curobo/.venv/bin/python integrations/curobo/upstream_repros.py
```

---

## 1. cuRobo: `RobotBuilder` crashes when a mimic leader joint has no geometry

**Where it bites:** four-bar / linkage grippers (PincOpen, many parallel grippers). The fingers
have meshes and mimic the motor joint, but the motor's own link (coupler) has no geometry and is
off the path to the tool frame, so cuRobo never adds it to the kinematic tree.

**Repro** (main `78fd485` and v0.8.0): case `builder_mimic_leader_without_geometry`. It takes the
bundled Franka URDF, adds a mesh-less `coupler_joint` on `panda_hand`, and makes both finger joints
mimic it. `RobotBuilder(...).fit_collision_spheres(); .compute_collision_matrix()` then fails with
`CUDA error: device-side assert triggered`. The same Franka with a normal mimic
(`finger_joint2` mimics `finger_joint1`) works.

**Root cause:** a mimic follower body carries its leader's joint name, so `_add_body_to_tree`
puts `coupler_joint` into `self.joint_names` (8 names). Joint limits come from
`_get_joint_position_velocity_limits()`, which only iterates `self._active_joints` (bodies whose
own joint is not a mimic), and the leader's body is not in the tree, so there are 7 rows.
`CSpaceParams.load_from_joint_limits(upper[7], lower[7], names[8])` builds mismatched tensors and
`cspace.inplace_reindex(self.joint_names)` indexes row 7 on the GPU → device assert.

**Suggested fix:** in `KinematicsLoader.initialize_tensors`, add the child link of every mimic
leader joint referenced by a link in the tree to `other_links` before building the chain, so the
leader is an active joint with its own limits. At minimum, check
`len(joint_names) == limits.shape[-1]` before creating the cspace and raise a clear error naming
the missing joint.

**Workaround here:** export the URDF without `<mimic>` (`uv run urdf-export --no-mimic`) and lock
the follower joints at the closed pose (`integrations/curobo/bench_curobo.py`).

**Draft issue title:** "RobotBuilder: CUDA device assert when mimic joints follow a leader joint
whose link has no geometry (joint_names / joint-limit length mismatch)"

**Related upstream (checked 2026-10-20):** open #706 ("cspace lists hand joints that are pruned
from the kinematic tree") is the same family, a joint list vs a pruned tree, and #678 added a
validator that now reports *cspace-named* pruned joints clearly. Ours is the case that validator
misses: a pruned mimic *leader* whose limits go missing. Reference both, and propose extending the
#678 validation (names vs limits) in the same place. Use the repo's bug template (prerequisites,
repro on latest main, version + SHA).

## 2. mjcf-urdf-simple-converter: unlimited hinges get limits `[0, 0]`

**Repro** (0.7.3 and main): any MJCF hinge without `range`/`limited` (MuJoCo reports
`jnt_limited = 0`, `jnt_range = [0, 0]`):

```python
import mujoco, tempfile, pathlib
from mjcf_urdf_simple_converter import convert
xml = """<mujoco><worldbody><body name="a"><joint name="free_spin" type="hinge"/>
<geom type="box" size=".1 .1 .1"/></body></worldbody></mujoco>"""
d = pathlib.Path(tempfile.mkdtemp()); (d / "m.xml").write_text(xml)
convert(str(d / "m.xml"), str(d / "m.urdf"))
print((d / "m.urdf").read_text())   # <joint type="revolute" name="free_spin"> ... <limit lower="0.0" upper="0.0" .../>
```

URDF tools then treat the joint as frozen, or reject it (cuRobo: "lower limits must be less than
upper limits").

**Suggested fix (small PR):** in `convert`, when `model.jnt_limited[jntid] == 0`, write
`type="continuous"` and no `<limit>` (or `<limit effort velocity>` without lower/upper), and keep
`revolute` + limits otherwise. Add a test with an unlimited hinge.

**Workaround here:** `sim/urdf_export.py` rewrites the limits of unlimited joints (coupled range
for the PincOpen linkage, else ±π).

**Draft issue title:** "Unlimited hinge joints are exported as revolute with limits [0, 0]"

**Upstream:** the repo has no issues (open or closed) as of 2026-10-20; 0.7.3 already fixed the
earlier CLI and output-directory problems.

## 3–4. cuRobo, fixed on main

- **Saved config not loadable** (v0.8.0): `RobotBuilder.save` writes `load_collision_spheres` and
  `num_envs`, and `RobotCfg.create` passes them again → `TypeError`. Fixed on main. Possible ask:
  a patch release, since v0.8.0 is the documented install.
- **`lock_joints` with an unknown joint** (v0.8.0): `KeyError`. Main raises a clear `ValueError`.

## 5. cuRobo: IK without self-collision (unconfirmed)

With our generated SO-101 config, `self_collision_check=False` and no scene, `solve_pose` fails in
the MPPI seed stage (`torch.cat(): expected a non-empty list of Tensors`). With the bundled Franka
it works, so something in our config matters. Next step: bisect the config (spheres, cspace,
lock_joints) until it reproduces on a bundled robot, then file.

---

## 6. SuperDex: forces on a shapeless coupler DOF are ignored

**Where it bites:** our PincOpen four-bar imported from URDF. The servo joint (`gripper`) drives a
1 g link with no geometry (MuJoCo-style coupler, the other four joints follow by equality).
`set_external_forces_on_dofs` with -0.5 N m on that DOF moves nothing with gravity off, with or
without the linear transmissions; the same call on `elbow_flex` moves the elbow.

**Workaround** (`src/robot_manipulator/sim/superdex_so101.py`): drive a real link of the four-bar
(`pinc_right_arm`, = 0.5 x servo angle) and tie the others, and the coupler, to it with
transmissions, as SuperDex's own 2F-85 drives its knuckle. Gripper then closes to -1.488 of -1.5 rad.

**Before filing:** reproduce on a bundled bot (add a shapeless 1 g link + revolute joint to the
2F-85 prefab), check against main, and check whether Mochi treats links without a shape as
massless on purpose (its self-contact rule mentions "links with no shape").


---

## 7. SuperDex: Linux editor ABI mismatch, editor crashes on startup

**Where it bites:** `SuperDexUnreal` on Ubuntu 24.04 with Unreal 5.5.4, after
`python3 hydrate_plugins.py --ue-root <UE>` and a clean editor build (111/111). Opening the project
segfaults (`SIGSEGV` reading 0x80) in `USuperDexBot::MaterializeSensorParamFiles`
(`SuperDexBot.cpp:271`, called from `FSuperDexBotLoader::LoadBotPrefab`).

**Cause, measured:** the same headers produce different layouts in the two builds. With clang's
`-fdump-record-layouts` on a probe that includes `superdex_robotics.h`, using the plugin's defines
(`MOCHI_UNREAL_LINUX=1 MOCHI_UNREAL_LINUX_EDITOR=1`, UBT's `-msse4.2`) vs the library's
(`cmake/settings.cmake` adds `-mavx2 -mfma ...`): 54 of 1,186 types differ, e.g. `mochi::Simd<float,4>`
align 4 vs 16, `mochi::TransformRT` 28 vs 32 bytes, `mochi::Box` 40 vs 48. `mochi_platform.h` turns
AVX2 off for the editor only when `__AVX2__` is not defined, but the library build defines it.

**Workaround (local, in `hydrate_plugins.py`, Linux cxx_flags):** add `-DMOCHI_USE_SIMD=0`, so the
library uses Mochi's scalar `Simd` like the editor modules. Layout diff then 0 of 1,186 types.
Costs SIMD speed in the editor; a Linux *game* target (AVX2 on) would need the SIMD library.

**Candidate fix:** on Linux build two library variants (editor: no `-mavx2` / `MOCHI_USE_SIMD=0`;
game: AVX2) and stage them per target, or add a CMake option to skip `-mavx2` and pass it from
`hydrate_plugins.py`. Plus a `static_assert(sizeof(mochi::TransformRT) == ...)` across the boundary
so a mismatch fails the build instead of crashing the editor.

---

## 8. SteamVR 2.19.7: vrcompositor crashes in the NVIDIA driver

Every SteamVR start with the Quest connected through ALVR (and earlier today, 15:54, before any
Unreal use): `vrcompositor` logs "Startup Complete", then dies. Six minidumps in `/tmp/dumps`, all
`SIGSEGV`, `si_addr=0x6b`, `rip = libnvidia-glcore.so.580.196.07 + 0xd27374` (parsed with a small
minidump reader: module list + exception context). Started with today's SteamVR update; ALVR worked
before. ALVR#3230 is the same class (NVIDIA null deref in `RenderDistort`) on 590+ with a different
faulting instruction (its signal-handler workaround matches `r15 == 0`, ours has r15 != 0).

Update 22:40: SteamVR `previous` (build 25998080) crashes identically (dump 22:03:25, same offset), so
SteamVR's version is not the cause. dpkg.log: unattended upgrade **today 11:53**, NVIDIA
580.178.04 -> 580.196.07 (all driver packages); first crash 15:54, after the reboot that loaded it.
ALVR + SteamVR worked before on 580.178.04. 580.178.04 is no longer in the apt repos; available:
570.211.01-open, 590/595 (crash per ALVR#3230), 620-open (recommended). Downgrade test (23:00): **crashes identically on 580.178.04** (`libnvidia-glcore.so.580.178.04+0xd27104`,
si_addr 0x6b, dump 22:54:17), so the driver update was NOT the trigger (wrong inference: the "it
worked before" baseline was ALVR + Godot months ago, not this morning). Remaining suspects: ALVR's
Vulkan layer in vrcompositor (test: Steam Link instead of ALVR) and ICD selection (test:
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` SteamVR launch option, from ALVR's wiki).
Driver is held at 580.178.04; revert with apt-mark unhold + apt upgrade if it doesn't matter.

**Resolution (23:35).** Root cause: SteamVR's `bin/linux64/vrcompositor` was a symlink to ALVR
20.13's `libexec/alvr/vrcompositor-wrapper` (real binary renamed `vrcompositor.real`), so every
test above ran through ALVR's Vulkan layer, including the "no ALVR" null-HMD test. The NVIDIA
driver was never the cause. Fix: `mv vrcompositor.real vrcompositor`, then ALVR nightly dev14 (PC
`~/Desktop/alvr_nightly_dev14`, Quest app `alvr.client.dev` 21.0.0-dev14) which uses
`IVRDriverDirectModeComponent_009` and ships no wrapper. Not every nightly has PR 3398 (dev17 of
2026-12-13 still ships the wrapper). Also needed: clear `driver_alvr_server.blocked_by_safe_mode`
in `steamvr.vrsettings`, and the SteamVR launch option `.../SteamVR/bin/vrmonitor.sh %command%`.
Remaining: dev14's placeholder frame pacing logs `WaitForAcquire timed out`, and the compositor
aborted once (watchdog) after an OpenXR app disconnected. Backups: `/data/steamvr.vrsettings.bak-*`,
`/data/openvrpaths.vrpath.bak-*`. NVIDIA driver still held at 580.178.04 (harmless; unhold to
resume updates).
