pending: no speedup without contact (VBD 3x faster small cloth, tie large); ~1.5-2x faster with contact but the metric is noisy there; 2 of 9 examples fail on our GPU

- Date: 2026-12-15. Decided by: Claude (draft-verifier), for review by the user.
- Hardware: RTX 3060 Laptop 6 GB, NVIDIA 580.178.04; newton-neural PR #8 at a0099d8, newton 1.8.0,
  warp 1.19.0, torch 2.15 cu132. dt = 1/300 s, 300 steps (1 s), CUDA graph replay for both solvers.
- Script: `tracks/nedo-solver/bench_nedo.py`; raw numbers in `results_*.json` (median ms/step with
  95 % bootstrap interval over 5-20 timed blocks; final-position error vs SolverVBD at 200 or 800 iterations).

| scene | particles | result at matched cost |
|---|---|---|
| hanging cloth, no contact | 1,089 | VBD 40 it: 1.11 ms, 1.6 mm. NeDO 10 it: 2.17 ms, 7.4 mm. VBD ~3x faster at equal error (fp32; tf32 the same). |
| hanging cloth, no contact | 9,409 | ref VBD 800 it. NeDO 20 it: 19.8 ms, 28.5 mm; NeDO 40: 40.5 ms, 6.0 mm. VBD 100 it: 12.9 ms, 48 mm; 200 it: 26.7 ms, 11.0 mm; 400 it: 53.3 ms, 2.4 mm. Tie. |
| cloth on boxes, body + self contact | example | ref VBD 800 it. NeDO 20 it: 8.9 ms, 7.4 mm. VBD 40 it: 10.4 ms, 11.6 mm; 100 it: 25.1 ms, 4.5 mm. NeDO ~1.5-2x faster, but error is non-monotone in iterations for both (NeDO 40 it 10.7 mm; VBD 200 it 6.8 mm): chaotic draping, one trajectory is a weak yardstick. |

Per iteration NeDO costs ~8x a VBD iteration (one force pass + one network pass vs coloured
Gauss-Seidel); it wins only where it needs far fewer iterations, which here is the contact case.

Their examples (`--viewer null --test`) on our GPU: 7/9 pass. Fail: `nedo_tet_drop` (blocks not
settled: 0.34 and 0.59 m/s on two runs vs limit 0.2, so also run-to-run variable) and `nedo_grasp`
(cube not lifted, ends 2 mm below start; the rigid network is marked experimental in the PR). The
PR's CI runs CPU only. Possible review comment on PR #8 (ask the user before posting).

To decide keep/remove (by 2026-12-31):
1. Contact scene with 10 perturbed starts (drop height / cloth offset), metrics that do not need
   trajectory agreement: max penetration, settle speed after 1 s, energy drift; paired per start.
2. A scene we would use: towel on the table grasped by the SO-101 twin (Newton import of our MJCF).
Remove if (1) shows no step-time gain at equal penetration and settle quality.
