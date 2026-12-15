---
track: blender-pipeline
status: draft
stage: 03_sim-experiment
updated: 2026-12-15
---
# blender-pipeline - which Blender jobs pay off in the SO-101 lab

One job: set up headless Blender (bpy) as a scripted tool and keep only the uses that beat what we
already have (MuJoCo renderer, trimesh, Unreal).

## Candidate uses (each is kept only after a test)
| use | test that decides it | baseline |
|---|---|---|
| Asset authoring/repair: R2S2R-style whitebox from measured dimensions + photos, decimation, UV, origin/scale fixes | 5 bench objects modelled, size within 1 mm, pass the drop/settle gate | trimesh scripts |
| Collision geometry: convex decomposition (V-HACD / CoACD export), primitive fitting | collision-to-visual p95 <= 2 mm on 20 R2S2R objects | CoACD alone |
| Format bridge: USD <-> glTF/OBJ/STL for MJCF and Newton | 20 R2S2R USD objects loaded in MuJoCo with mass/size matching the catalogue | usd-core + own converter |
| Photoreal re-render of sim episodes (Cycles, fixed states/actions): sim-to-real visual gap, blog/demo video | detector or policy trained on re-rendered vs MuJoCo frames, paired sim eval; real-image FID | MuJoCo renderer, Unreal path tracing |
| Domain-randomised synthetic images with labels (masks, depth, poses) | segmentation/pose model on real bench images, n images, interval | none |
| Real2sim video: Quest hand-tracking or camera poses replayed onto a rigged hand + objects | visual overlay error on recorded clips | none |
| Deformables: cloth/soft preview and authoring for Newton (VBD/NeDO) scenes | towel mesh used in a Newton grasp scene | Newton cloth grid |

## Setup (pending approval of the download)
- Blender LTS tarball from blender.org into `/data/tools/blender-<ver>`, driven by
  `blender -b -P script.py`; or `bpy` from PyPI in its own venv. Scripts would live in `src/` only after a keep.
