# Draft issue: facebookresearch/project_superdex

Not filed. Review, then file from your account (UPSTREAM-BUGS.md #7).

---

**Title:** Linux editor crashes on startup: Mochi built with `-mavx2` but editor modules compile it without AVX2 (struct layouts differ)

**Environment**
- project_superdex `main` at `1f8d46d`
- Ubuntu 24.04, Unreal Engine 5.5.4 (Linux binary release), engine clang 18.1.0
- `python3 hydrate_plugins.py --ue-root <UE>` succeeds; `Build.sh SuperDexUnrealEditor Linux Development` succeeds (111/111)

**What happens**

Opening `SuperDexUnreal.uproject` segfaults while loading a bot:

```
Unhandled Exception: SIGSEGV: invalid attempt to read memory at address 0x0000000000000080
libUnrealEditor-SuperDexRobotics.so!USuperDexBot::MaterializeSensorParamFiles(...)::$_0::operator()  [SuperDexBot.cpp:271]
libUnrealEditor-SuperDexRobotics.so!FSuperDexBotLoader::LoadBotPrefab(...)                     [SuperDexBotLoader.cpp:95]
libsuperdex_robotics.so!...
```

**Cause**

The editor modules and the hydrated native libraries see different layouts for the same Mochi types:

- The editor modules get `MOCHI_UNREAL_LINUX_EDITOR=1` from `SuperDexPhysics.Build.cs` /
  `SuperDexRobotics.Build.cs` and are compiled by UBT without `-mavx2`, so in `mochi_platform.h`
  `MOCHI_ARCH_X64_AVX2 = 0` and `mochi_config.h` falls back to scalar `Simd` (4-byte aligned).
- `hydrate_plugins.py` builds the libraries through `superdex_physics/libraries/mochi/cmake/settings.cmake`,
  which appends `-mavx2` on x64. `__AVX2__` is then defined, `MOCHI_ARCH_X64_AVX2 = 1`, and `Simd`
  is 16/32-byte aligned. `MOCHI_UNREAL_LINUX_EDITOR` only turns AVX2 off when `__AVX2__` is undefined,
  and the library build does not set it anyway.

Measured with clang `-Xclang -fdump-record-layouts` on a file that includes `superdex_robotics.h`,
once with the editor module's defines/flags and once with the library's (from `build.ninja`):
54 of 1,186 records differ, e.g.

| type | editor modules (size, align) | libraries |
|---|---|---|
| `mochi::Simd<float, 4>` | 16, 4 | 16, 16 |
| `mochi::Quaternion` | 16, 4 | 16, 16 |
| `mochi::TransformRT` | 28, 4 | 32, 16 |
| `mochi::Box` | 40, 4 | 48, 16 |
| `mochi::prefab::ArticulatedLinkPrefab` | 416, 8 | 448, 16 |
| `superdex::robotics::BotLinkPrefab` | 576, 8 | 624, 16 |
| `superdex::robotics::BotPrefab` | 704, 8 | 752, 16 |

So the editor walks `BotPrefab::links` with a 576-byte stride over 624-byte elements, which is the
bad read in `MaterializeSensorParamFiles`.

**Workaround that works here**

Add `-DMOCHI_USE_SIMD=0` to the Linux `cxx_flags` in `hydrate_plugins.py`. The layout diff drops to 0 of
1,186 and the editor opens `L_Sampler` with no load errors (bot Blueprints load; teleop itself not yet tested, VR blocked by an unrelated SteamVR crash). Cost: the editor's
native libraries lose SIMD; a Linux *game* target (AVX2 on in UBT) would need the SIMD build instead.

**Possible fixes**
1. On Linux, build an editor variant of the native libraries without `-mavx2` (or with
   `MOCHI_USE_SIMD=0`) and a game variant with AVX2, and stage each for its target; or
2. a CMake option in `settings.cmake` to skip the arch flags, passed by `hydrate_plugins.py` for the editor;
3. in any case a layout check across the boundary (e.g. `static_assert(sizeof(mochi::TransformRT) == N)`
   in a module and the library, or a runtime check of `sizeof`s exported by the library at module
   startup) so a mismatch fails loudly instead of crashing in a loader.

**Related (separate issue?)** `SuperDexTeleop` is allow-listed for Win64/Android only in
`SuperDexRobotics.uplugin`, so on Linux every `BP_Roboperator_*` Blueprint fails to load
(`Failed to load Class /Script/SuperDexTeleop.TeleopRoboperatorActor`). Adding `"Linux"` compiles
cleanly (its Build.cs already disables the recorder off Win64) and the roboperators load. If Linux is
meant for development, enabling the module there would help.

Happy to send a PR for either.
