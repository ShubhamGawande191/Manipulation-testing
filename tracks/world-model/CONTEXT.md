---
track: world-model
status: draft
stage: 03_sim-experiment
updated: 2026-12-15
---
# world-model - action-conditioned future prediction to find policy failures without the real arm

> Literature says current world models rank policies weakly (best r 0.6) and miss failure stages: `docs/LITERATURE-SIM2REAL.md` section 3. Status: likely remove unless the twin fails the failure-type test.

One job: test whether a learned video world model of our bench predicts a policy's future well
enough to (a) rank policy checkpoints and (b) generate failure cases, so fewer real trials are needed.

## Source reviewed
- tinyworlds (github.com/AlmondGod/tinyworlds, a99f3a8, MIT, ~3.8k lines PyTorch): a small
  Genie-style model: FSQ video tokenizer, unsupervised latent-action model, space-time transformer
  dynamics. 64x64 frames, 4-frame context, trained on games (Zelda, Sonic, Doom). It is a teaching
  codebase, not a robotics model. Useful to us: the tokenizer + dynamics code; we would replace the
  latent actions with our real joint actions (we record them), which removes its hardest part.

## Claim and keep criterion
- Claim: imagined rollouts of policy P in the world model predict P's real/sim success.
- Test in sim first (ground truth is free): train on twin episodes (successes + failures from several
  checkpoints), predict outcome of held-out checkpoints; keep if rank correlation with true sim success
  > 0.7 over >= 8 checkpoints (bootstrap interval), and the predicted failure frames match real failure modes.
- Then real: fine-tune on recorded real episodes; compare predicted vs measured success on 3-4 checkpoints.

## Why sim + world model, not either alone
Sim is exact but visually and physically off; a world model learns the real look and contact
outcomes from real video but drifts over long horizons. Failure generation in real homes: train the
world model on varied home-like scenes (sim re-renders, egocentric video), roll out the policy in it,
mine the imagined failures, then confirm the top ones in sim/real and add them as training data.

## Risks
64x64 is too small to see a grasp; tinyworlds trains on one GPU but our 6 GB card limits model size;
long-horizon drift; a model that predicts success because the data is mostly successes (needs
balanced failure data). Related prior work to read before building: robot world-model evaluators
(search GitHub issues/projects first).
