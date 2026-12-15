---
track: agentic-curation
status: draft
stage: 03_sim-experiment
updated: 2026-12-15
---
# agentic-curation - can a coding agent close the expert-to-policy gap on an SO-101 sim task

One job: test the Agentic Data Curation loop (arXiv 2612.06252, github.com/XinyueZhuXY/agentic-data-curation,
73a59da) on our own task: privileged expert in the MuJoCo twin -> demos -> fixed policy (LeRobot ACT)
-> failure analysis -> the agent edits expert code, data and training length.

## Claims
- 11 single tasks, 200 held-out scenes each: mean success 39.7 % (published data + recipe) -> 98.0 %,
  privileged code 99.1 %. Real robot (sim-trained): 20/20 Insert Plate, 19/20 Tape in Drawer.
- Agent time ~54 min and ~$41 per run, plus GPU time. Architecture and algorithm fixed; the agent
  changes expert code, data (amount, noise, disturbances), training length, checkpoint, chunk length.

## Caveats to keep in mind
- The baseline is the benchmark's published data, not the same amount of curated data: part of the
  gain is "more and cleaner demos" (e.g. Insert Plate 16 -> 95 % includes 5x demos and a camera
  change). Their table marks which changes each run kept.
- The teacher is privileged (reads sim state), so the ceiling is the expert's sim success, and the
  sim-to-real step is separate.

## Relevance
- Directly our agentic pipeline: we have the MuJoCo twin, LeRobot 0.7 (ACT, diffusion), Colab for
  training. Task candidate: rig-autoreset pick (tray -> cylinder) in sim.

## Next
1. Write a GaP-style privileged expert for the SO-101 pick in the twin; measure its success (n=200).
2. Collect 200 demos, train ACT with LeRobot defaults, measure the gap (paired seeds).
3. Run the loop with their prompt template adapted (budget, `fx`-like CLI on our tools).
