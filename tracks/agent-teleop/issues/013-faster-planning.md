---
id: agent-teleop/013
status: closed
opened: 2026-12-25
---
# Does a plan fit between two control ticks (20 ms), with room for the motor bus?

User, 2026-12-25: after feel, shift and retry, faster planning.

The arm gets a command every 20 ms, and the MPC plans once every four. Whatever it computes between two commands must fit in those 20 ms, together with reading and writing
six motors over one serial line.

## Measured first
It already fitted: issues 006 to 011 called planning too slow without a recent number. 1472 problems recorded from picks and post scenes (seeds 48800-48805,
48631-48632): 6.9 ms typical, 11 ms at worst, on one core with four other processes running. Most of it was not the solver: SciPy built the same sparse matrices anew for
every plan, though only their numbers change.

## Change
The matrices keep their shape and get new numbers. The slopes come from the joint axes (axis x lever) instead of nudging every joint. Same problem, same
solver, same tolerances.

## Result (same 1472 problems, before against after)
| ms | before | after |
|---|---|---|
| plan, typical / 99 % / worst | 6.9 / 8.1 / 11.4 | 2.2 / 3.5 / 4.4 |
| all computing between two ticks, 99 % / 99.9 % / worst (1699 ticks) | 9.4 / 11.5 / 11.8 | 3.1 / 6.2 / 7.0 |

The plans are the same: largest difference of any joint in any step 0.0005 deg, which is the error of the old slopes.

## What this does not say
- Measured in the cloud container, not on the bench computer, and without the motor bus. Both have to be measured there, arm unpowered, before the lock comes off.
- The lock on the real arm (`--mpc` refuses `--live`) stays. Taking it off is the operator's decision.
