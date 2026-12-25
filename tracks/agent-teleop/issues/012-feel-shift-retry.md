---
id: agent-teleop/012
status: open
opened: 2026-12-25
---
# A finger landed on the thing: can the arm feel its way to a grip, without looking again?

User, 2026-12-25: feel, shift and retry first, then faster planning.

## What goes wrong (tuning seeds 48800-48879, shifted twin, all ten families, first attempt only)
47 of 80 held. 18 stopped because a finger landed on the thing, 13 closed on nothing. At a landing the thing is typically 10 to 16 mm off along the
closing direction, on the side of the finger that landed. The hand itself stands within 1.5 mm of where it was told, so it is the camera that is wrong.

## What the arm can feel
Every failed try says where the thing is not. `Where` (`assistant/feel.py`) keeps 400 guesses of the camera error and drops those that do not fit:
- a finger landed: the thing is under it. The joints say which finger: a push far out bends the shoulder more against the wrist than one close in. Right in
  32 of 37 landings with one finger (tuning seeds 48800-48979, both twins), so it weighs guesses and does not decide;
- the jaws closed on nothing: it is not between them; they closed on it and lost it: it is.
The next grip is the one that suits most of the guesses left.

## What others do (read 2026-12-25)
Tactile-reactive grasp adjustment (arXiv 2509.15876, MIT; read as a long summary, not the paper itself): a two-finger hand corrects its grip in 1 to 2 s from fingertip
sensors at 200 Hz. No success rate on the real arm is given there, and light things were pushed away, so they were put against a rack. We have no
such sensors, only joint positions, and light things too: expect the same.

## Strongest objection
Trying left, then right, needs no guesses at all. And trying the same spot again may do, because the first touch has moved the thing. Both are compared.

## Gates (written before any run on these scenes)
Test scenes 83000-83199, shifted twin, camera 10 mm off in a direction drawn per scene (a fixed direction would let a tuned shift win), MPC, paired.
Four tries at most. Ways: once, same, sides, blind (guesses, not knowing which finger), belief.
1. Retry helps: belief against once, 95 % interval of the paired difference above +5 points.
2. The guesses earn their code: belief against sides, interval above 0. If not, `sides` stays and the guesses go.
3. The finger earns its code: belief against blind, interval above 0. If not, `Touch` goes.
4. No harm: scenes 83200-83399, training twin with its own camera error, belief against once: interval above -2 points, and not more runs pressing over 5 N.
Without gate: the script as mover, seconds, what is left of the camera error.

## Found on the way (both are faults of the mover, not of the feeling)
- A free lift in the shifted twin trails its command by 10 to 16 mm; "resistance" is said at 12. On the way up that alarm is a coin flip, and the pick then said "picked"
  with the thing 7 mm up. Issue 011 called false alarms from slow motors a wrong guess: that holds on the way down only. The limit stays, because it bounds
  the push; a stopped lift goes on from where it is, twice at most, and "picked" needs 40 mm of lift.
- A move of 3 mm that also turns 60 deg never began to turn: progress was counted in mm, and joint play hid them. Such moves now go by the clock.

## Added after the first test: a hole in it (written before the second run)
The guesses open the jaws fully (70 mm) on every retry, `same` and `sides` kept the width of the first try. Gate 2 may have measured wide jaws, not guesses.
Second test on new scenes 83400-83599, same twin and camera error, code of the first test plus one more way:
`wide` (same spot, jaws fully open), `widesides` (left, then right, then across, jaws fully open), `blind` (guesses).
5. The guesses stay only if `blind` beats the better of the two, 95 % interval of the paired difference above 0. Otherwise the simpler way replaces them.

## Third test (written before it ran): why not open wide at once?
New scenes 83600-83799, simple version (same spot, jaws fully open from the second try on). One or four tries, jaws at first fitted to the thing (its width + 26 mm) or fully open.
6. If fully open at first with one try is no worse than fitted with four (interval above -3 points), the retry is not what helps, the opening is.
Fully open costs room: in clutter it touches the neighbours, and no scene here has any. So the fitted first try stays the default unless there is nothing beside the thing.

## Fourth test (written before it ran): the shift
A 38 mm mug already gets 64 mm at the first try. Opening fully adds 3 mm a side, and tuning seed 48803 landed on the same rim four times. Only a shift can help there. New rule:
a finger that lands with the jaws fully open moves the next try 12 mm along the closing direction, then to the other side.
New scenes 83800-83999, wide families only (mug, bottle, block), shifted twin, camera 10 mm off, four tries.
7. The shift stays if it holds more things than without, 95 % interval of the paired difference above 0.

## Fifth test (written before it ran): in the chain
`Chain` (issue 009) looks again between tries and takes another grip each time. It now opens fully after a grip that failed, and lifts with `rise`.
New scenes 84000-84099, all ten families, driver `watch`, nobody interferes, camera error of the shifted twin; training twin on 84100-84199. Against commit `9ff1898`.
8. Shifted: success not worse (interval above -3 points), and kept only if better or faster. Training twin: interval above -3 points.
