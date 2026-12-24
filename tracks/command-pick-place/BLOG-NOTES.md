# Notes, newest last (raw material for the blog, failures included)

## 2026-12-24: what do we have? Gates written before the run

Seen while reading the code: the scripted grasp in `sim/train_grasp.py` lifts once the *commanded* gripper angle
passes -0.3 rad. The command moves 0.25 rad per step, the jaw at most 0.2, so it lags. In a trace of one T-piece
episode the tip was 22 mm up while the jaws were still closing on air. The published 72 % vs 22 % (learned vs
scripted) may therefore compare PPO with a handicapped opponent.

Setup: rig twin with DR, start 70 mm above the detected object, success = object held 30 mm up. n = 200 seeds per
arm (10000..10199), paired, exact McNemar. CPU only. Seen objects = the five PPO trained on.

| question | arms | decision rule, fixed now | my prediction |
|---|---|---|---|
| Is the scripted baseline fair? | scripted vs the same script that waits for the jaws to stop | wait version >= +10 points and p < 0.05: it becomes the baseline everywhere | 22 % -> 50 % |
| Is the tilt candidate better? | `ppo_tilt_ft1M_s0` vs `ppo_2M_s0`, pitch cap none / 70 / 60 deg | >= +10 points at 60 deg and no worse than -5 without a cap: new incumbent; otherwise drop | passes |
| Is localisation the bottleneck? | each policy with and without detection error | >= +10 points without error: work on perception; otherwise on the grasp | +5 to +10 |
| Does the grasp transfer to new shapes? | same policies on five shapes never trained on | exploratory, no gate | PPO drops, script does not |

Strongest alternative explanation for a small PPO gain: PPO's advantage is only that it waits for contact, which one
line of script also does. Limits: one training seed per policy, a single twin, primitives only.
