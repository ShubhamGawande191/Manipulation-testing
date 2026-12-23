---
track: colab-train
status: draft
stage: 03_sim-experiment
updated: 2026-12-23
---
# colab-train - use Colab compute credits for training only

One job: train on data generated here with as few GPU minutes as possible spent on anything else.

## Files
- `colab_run.py`: `pack` (PC), `unpack` and `train` (Colab). Standard library only.
- `train.ipynb`: the notebook; `pack` copies both files next to the archive, so one folder goes to Drive.
- Tests: `tests/test_colab_run.py`.

## Why it is built this way
A GPU runtime is billed while it is attached, whether or not it computes. What costs units without training:

| Waste | Answer |
|---|---|
| Dataset errors found on the GPU | `pack` checks the dataset on the PC first |
| Thousands of small reads from Drive | one archive, copied once, checksum verified, read from local disk |
| A cut session loses the run | each finished checkpoint goes to Drive; the next run resumes from it |
| Idle runtime after the end or a crash | the notebook releases the runtime in `finally`; the log stays on Drive |
| A run that costs more than planned | `BUDGET_MIN`: stop at the next checkpoint |

Data generation in MuJoCo uses the CPU, so it stays on the PC.

## Current state
- Checked 2026-12-23 on a CPU machine with the real `lerobot-train` 0.7.1 (tiny ACT, 90 frames): stopped on
  the budget at step 5, resumed at 5, finished at 30, two checkpoints kept.
- Not yet run on Colab: Drive mount, install time and GPU rate are unknown.

## Keep it if
One real run on Colab spends at least 80 % of its attached minutes in training steps (`sessions.jsonl` and
`log.txt`) and one resume after a stop works. Otherwise remove.

## Next
1. A 10 minute run with a small dataset, to measure install and copy time and units per hour.
2. The first real dataset: `tracks/augment-ablation` (ACT, one augmentation per run).
