---
id: so101-lab/agent-teleop/002
status: closed
track: agent-teleop
opened: 2026-12-24
---
# From one dot to where an object is, without a pose model

User, 2026-12-24: point at an object, a segmenter (SAM 3.1 or lighter) finds its outline, no large pose model, and let the
robot play with the object to improve the estimate.

## Method
Dot -> outline (SAM 2.1 tiny, one click) -> fit a box standing on the table so that its projection covers the outline.
Gives x, y, angle, length, width; height is either assumed (24 mm) or fitted too. "Play": the object is moved and turned by
a push, a second photo is taken, one box must explain both (the fit is not told how far it moved).

## Development (48 scenes, 20 known shapes, seeds 70000-70311)
Dot alone 15 mm median error; simulator outline 1.8 mm; SAM 1.9 mm. SAM's highest-scored mask is a part of the object in 21 %
of the scenes, although one of its three masks is always good. Taking the largest mask under 9000 px: 2 %.
A push did not clearly improve the height (3.6 against 4.2 mm median).

## Gates (written before the test)
Eight unseen shapes (FRESH2), n = 200, seeds 71000-71349, paired:
- keep "largest mask" if good outlines (overlap > 0.8) rise against SAM's own pick with McNemar p < 0.05;
- keep "play for height" if height within 5 mm rises by at least 10 points over one photo, p < 0.05 (60 degree turn);
- the method is good enough to try on the arm if at least 80 % of the centres are within 5 mm.

## Result (2026-12-24, simulation, n = 199: the bench refused one scene)

| from one dot | centre error, median | centre within 5 mm |
|---|---|---|
| dot on the table plane, no outline | 19.6 mm | 6 % |
| SAM's own pick, height assumed 24 mm | 5.5 mm | 46 % [39-53] |
| largest mask, height assumed 24 mm | 2.4 mm | 76 % [69-81] |

- **Largest mask: gate not passed.** Good outlines 82 against 78 % (p = 0.34). It stops SAM from taking a part, but on the mushroom
  it takes the shadow too (4 of 30 good). The centres did improve (p < 0.001), but that was not the gate. One of the three
  masks was good in every scene, so the choice between them is the thing to solve.
- **Play for height: passes the letter of the gate, useless in practice.** Height within 5 mm: 33 % with a push, 22 % with one
  photo (p = 0.008), 41 % by assuming 24 mm. The gate should have included the plain guess. The push was a jump to a
  new pose with perfect outlines, so the real thing would do worse.
- **Good enough for the arm: not passed** (76 %, needed 80 %). A T and a triangle miss with a perfect outline and the true height
  too (8 of 22, 6 of 26): a box is the wrong shape for them. The rest: 81 % or more except `handle` (12 of 17).
- The arm hides objects when it stands beside the table at 1.2 rad pan: move out of the view before the photo.

## Not known
Real photos (clean twin images flatter any segmenter), SAM 3.1 (weights need the user's own Hugging Face access), speed on the
6 GB GPU (tiny model: 4.4 s on one CPU core with four jobs running). SAM 3.1 has 848 M parameters in a 3.5 GB file. The SAM 3 paper's
one-click score is 66.1, SAM 2.1 Large 66.4, so for a single dot the bigger model promises little.

## Next
1. Keep all three masks and let the outcome choose: draw the fitted shape for each, or add a second click on the wrong part.
2. Height by touch: lower the closed fingers onto the object until the motors feel it. One number, measured directly.
3. Use the outline itself instead of a box (the other chat's flat-edge grip already does).
4. The same test on 20 real photos of the user's objects, positions measured with a ruler.
