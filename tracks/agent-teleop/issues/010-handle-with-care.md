---
id: agent-teleop/010
status: open
opened: 2026-12-25
---
# What may be done to this thing without breaking it?

User, 2026-12-25: are affordances determined in any way, for safety, so that things do not break?

## Today: only shape
- Where to hold: from the outline (flat sides, near the middle), height of the grip, lean of the hand (`grips.py`, `chain.py`).
- Stops: resistance on the way down, and on the bench temperature, voltage and load guards.
- Missing: how hard to squeeze (every object gets the same: 50 % of the gripper's torque on the bench, `hw/follower.py`), what must stay upright, which part not to
  touch (blade, handle, lid), what not to pick up at all, and hands nearby.

## What others found (read 2026-12-25)
- Shuto and Vargas 2026 (arXiv 2608.23983, full text): the same arm and servo as ours, no extra sensor, force from the servo's load register (15.4 units per N).
  A fixed 10 N marked 8 of 10 grasps of cherry tomatoes, their controller 1 of 10; on medium tomatoes both marked 3 of 6. Few fruits, each used twice;
  closing takes a median 30 s. Rotating jaws slip above 50 mm.
- Pavlic et al. 2026 (arXiv 2609.12737, summary only): 0.6 N at first contact, more only while it slips; needs fingertip force sensors.

## Plan: a card per object, limits in ordinary code
The slow agent looks once and fills a card: `hold` (where), `never_touch`, `max_newton`, `upright`, `max_speed`, `pick_up` (no for blades, hot or open full things).
Code enforces it; the agent cannot raise a limit. Unknown thing: gentlest card. The card never replaces measuring: contact and slip come from the servo.

## First measurement (twin)
`reactive.py --torque`: the share of stall torque the gripper may use, against success, squeeze (`hold_n`, `peak_n`), lean and drop height.
Tried and removed: stopping the jaws when the motor lags its command by a set amount. The hold was 37 N at every setting, because the twin's gripper is at
its limit after a very small lag. The twin's gripper stiffness was never fitted to ours, so forces in N are the twin's, not the bench's.

## Next on the bench (operator present)
A kitchen scale between the jaws: torque limit against newtons, 5 settings, 3 times each. Until then no fragile thing goes in the jaws.
