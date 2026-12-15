# Robotics examples for Blender, Unreal and STRING

## SO-101 visibility under changing light

Run the [paired kitchen example](scene/README.md#paired-workspace-labels). On the
packed kitchen at seed 7, one workspace pose produced 61 visible Blender objects.
All 640 × 480 IDs agreed and axial depth agreed within 1 µm across the two
appearances. This is a deterministic check. It cannot catch a camera offset
shared by both passes. Next, project measured bench landmarks and check them
against real pixels. For a moving wrist, pair each frame with simulator time,
camera pose, robot link transforms and the object-name map. Use the same
geometry for all lighting variants of that timestamp.

[BlenderProc](https://github.com/DLR-RM/BlenderProc) is a useful reference for
larger RGB, depth and segmentation exports. For MiniLab, assign each key its
MIDI number in a separate lookup and preserve it when geometry moves. Compare
visible key area before and during a press. A hidden key can still sound, so
retain MIDI onset and release as independent observations.

## Unreal interactive example

[lighting_probe.py](unreal/lighting_probe.py) exercises mesh slats, a movable sun
and a material graph in a disposable blank UE 5.5 project with PythonScriptPlugin.
The earlier NullRHI run verified editor scripting only. Run in a new project
because the probe uses a fixed /Game/Residue asset name.

```bash
UnrealEditor-Cmd "$PROJECT" -run=pythonscript -script="$PWD/tracks/blender-pipeline/unreal/lighting_probe.py" -nullrhi -unattended -nosound -nop4 -NoCrashDialog -nocrashreports -NoAnalytics
```

For a rendered test use a graphics-enabled project, install a compatible
[UnrealCV](https://github.com/unrealcv/unrealcv) build and capture RGB, depth
and masks at a frozen pose. Sweep a shadow over the target with a moving light.
Check a plane at known distance for depth units and range versus axial depth.
Check for missing actors, all-black or speckled masks before accepting frames
([reported issue](https://github.com/unrealcv/unrealcv/issues/331)).
Match objects by explicit names across engines. Do not compare raw ID numbers.
Keep the SuperDex forward-rendering project separate if testing
[Lumen](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine).

## STRING follow-up

[STRING](https://string-1-0.github.io/) separates simulation, physical observations,
agent decisions and [rendering recorded states](https://github.com/ExcitedButter/STRING/tree/main/Rendering).
For a first SO-101 adaptation, export an event trace for approach, intended key
contact, MIDI onset, hold, release and clearance. Record neighbouring contacts,
key displacement and force where available. On hardware mark unobserved values
missing. MIDI alone cannot establish contact force. Test against a deliberate
simulated neighbour brush that leaves the target MIDI score unchanged.

A later cable-routing task could use a deformable solver when the cable is
manipulated. First replay a published rope example to check mesh and time
alignment. A replay does not validate the solver. Review the
[reproduction guide](https://github.com/ExcitedButter/STRING/blob/main/REPRODUCIBILITY.md)
and per-component licenses before importing code or assets. The release includes
selected records, not all raw hardware trials. No STRING code was run here.
