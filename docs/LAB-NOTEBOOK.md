# Lab notebook

Dated entries: what we tried, what came out (with n and intervals), what was wrong, and why we
decided what we did. This is the raw material for the blog posts; the runbook holds the procedures,
`.colony/tasks.yaml` holds what's next. Negative results and our own mistakes go in here too.

## 2026-12-24 (which camera has moved?)

Two cameras that disagree cannot settle it alone. Turning the wrist can: a workspace camera error stays fixed to the table, a wrist camera
error turns with the gripper. 58 of 60 in the twin (agent-teleop issue 005). Found on the way: the /teleop twin had perfect calibration
although the notes said otherwise; fixed and rerun (issue 003). Lesson: results that are too clean are a reason to look for what is missing.
Security: `_tools/audit.py` lists known holes in uv.lock; Dependabot only reads the default branch, which is not the one we use.

## 2026-12-24 (does memory help the agent?)

Camera secretly 28 mm off, twin. Scripted rule 1 of 40; agents without notes 6 of 6; right notes save 2 to 11 of about 15 commands
(6 of 6 scenes); wrong notes do no measurable harm. The rule with the notes' one number: 40 of 40. The agent's value is the diagnosis, not
the driving. Lesson: `ProcessPoolExecutor(max_tasks_per_child=...)` hung here; `multiprocessing.Pool` did not. Details: agent-teleop issue 004.

## 2026-12-24 (driving step by step)

/teleop: one set of commands for a person and an agent, twin or supervised arm. A plain rule places the cube in 100 of 100 new
scenes, 12 of 12 at the live speed cap. Twin only. Lesson: three guesses at a false alarm were wrong; printing the state at the
moment it fired showed at once that it was always the first two ticks. Details: agent-teleop issue 003.

## 2026-12-24 (one dot to a pose)

Dot + SAM 2.1 tiny + calibrated camera, no pose model, 8 unseen shapes, n = 199, simulation: 2.4 mm median, 76 % within 5 mm
(the bare dot: 19.6 mm). Pushing the object and looking again was meant to give its height; it beat one photo but not a plain guess of
24 mm. Lesson: put the dumbest baseline into the gate, not only the previous version. Details: agent-teleop issue 002.

## 2026-12-24 (the leader in the bench twin was broken)

The user saw it in a video. `scene build` wrote every mesh with its offset applied twice, so the leader's parts lay 2-65 mm
off, and it skipped the collision boxes, so the arm was a ghost although the runbook calls it an obstacle. Fixed, rebuilt,
tested (`tests/test_sim_scene_leader.py`). 200 cube commands rerun: identical outcomes, no contact with the leader in 3 full
runs, closest approach 14 mm. Older twin studies near the leader's side did not see that obstacle.
Lesson: look at the whole picture, not only at the part under study; and test that an obstacle can be hit.

## 2026-12-24 (looking again after a miss)

Issues 001 and 002 of `command-pick-place`; twin only, 400 paired commands each. With a camera 1-2 cm off, trying the same
again ends at 74 %, subtracting the misplacement seen in the new photo at 95 %, learned aiming at 96-98 %. RL missed its gate
(9.95 of 10 points) and plain regression did as well.

What the pipeline learned:
- A guess that is always right is a clue. A rule that picks a side blindly was right 13 of 13 times: the grasp aimed 5 mm
  away from the middle of what the fingers can catch.
- Ask what a network uses. Here: fingers that close on nothing push the cube to the side it was on. A person can check that.
- Always include "same try again" as a baseline for retries, or plain luck looks like learning.
- Let the control be able to win. Regression was meant to fail and did not.

## 2026-12-24 (black cube, open table: imitation and RL in the twin)

Full account: `tracks/command-pick-place/BLOG-NOTES.md`. Sim only, n = 200 paired. Script 96 % / 88 % (training / shifted
twin), imitation 97 / 89, imitation + RL 96-97 / 80-87 and about 10 % faster. RL failed its gate; the script goes first.

What the pipeline learned:
- A teacher with a phase counter or timers cannot be imitated from single observations (0/200). Make the teacher a
  function of what the student sees, and test that (`test_script_has_no_hidden_state`).
- Low error on demo data hid a policy that only copied its last action (0/100). Corrections in the loop fixed it with the
  same number of steps (98/100). Look at the policy driving, not at the loss.
- Check that a held object stays put and that its friction reaches the grip before training on any grasp.
- Checks that are red for harmless reasons get ignored: the link check now separates "missing" from "on another machine".

## 2026-12-24

**Timing feedback lets Gemini write songs the arm can play (issue 003, twin only).** 5 of 5 songs pass within 3 attempts
[57-100 %], 1 of 5 at the first; all five play clean at 120 bpm and 1 rad/s. It repaired slow moves by shifting note
lengths, not by simplifying. Tool kept. Lesson: report every kind of fault at once; hiding the slow moves behind a wrong
beat count cost three songs a round. And save a model's raw reply before parsing it.

**Grasp baselines re-measured (track `command-pick-place`, details in its `BLOG-NOTES.md`; twin, n = 200 paired).** The
published scripted grasp (23 % [18-29]) aimed the IK tip, not the pads, and ignored sag. A fair script reaches 42 %
[36-49]; `ppo_2M_s0` 73 % [66-79] (81 vs 20, p = 7e-10). On unseen shapes: 12 % and 30 % [24-37]. The tilt candidate failed
its gate. My first explanation (lifting before the jaws close) was wrong. Panel page fixed: Stop motion had no handler.

**The twin's fingers are soft (same track).** They sink a median 8 mm into objects while gripping. With rigid contacts
`ppo_2M_s0` keeps 77 %, the script falls from 51 to 39 % (n = 200). Soft contact hid a too-narrow jaw opening: 41 -> 97 of 100
with rigid fingers when opened wide (exploratory). The shared model is unchanged; log penetration in grasp studies.

**Unknown objects: the grip, not the location (track `command-pick-place`, twin, n = 200 paired, 8 fresh shapes).** Script 80 %,
with perfect location 80 %, with the best of 8 grips 96 %; 8 tries of the same grip already give 86 %. So +9 points for choosing
the grip, under the 15-point gate for training. Assumes 4 mm camera error; from about 8 mm location matters as much.

**Smarter grip without learning (same track, 8 new shapes, n = 200 paired):** 60 % -> 90 % [86-94]. Straightening the wrist on the
way down gives +18 points, a new photo after a miss +5.5. Retrying on the jaw encoder alone **lowers** it by 5.5: thin objects
read as empty jaws and are let go.

**A second click (track `command-pick-place`, simulation, n = 200 paired):** when the script may ask the person to click the target again, success rises from 73 to 80 %
(0.47 clicks per scene); asking at random moments gives 76 %, at every photo 84 %, perfect outlines 92 %. The win over random is not significant (p = 0.14). After a right
click SAM's outline is still wrong in 8 % of photos, so naming the object is only part of the problem.

**Touching objects from the camera (track `command-pick-place`, simulation, n = 150 paired):** 77 % from one click and photos against 93 % with perfect
outlines; 35 % if touching neighbours stay one patch, so outline them one by one (SAM, click what is left, repeat). The largest loss is taking the wrong object
for the target after a grip attempt, and then stopping satisfied. 12 actions are confirmed on new shapes.

**Push or set aside? (track `command-pick-place`, simulation, n = 199 paired):** a script that chooses between them 77 %, set aside alone 76 %, a coin
flip 73 %. Allowing 12 actions instead of 6 gives 91 and 87 % (exploratory). Lessons: a 21-point gap that seemed to call for learning was mostly an
arbitrary turn limit, and "one of the two worked in 89 %" was mostly two tries at a chancy task.

**Touching neighbours (track `command-pick-place`, simulation, n = 100 paired):** gripping straight in 42 %, scripted push 67 %, setting
neighbours aside 77 %, no neighbours 98 %. Random pushes 29 %. Without a force limit the simulated arm pressed 36-61 N on neighbours and "succeeded"
in 12 of 14; with a 15 N stop 3 of 14. Lessons: log contact force before believing a cluttered-scene success, and push with the flat
side of the gripper (the flared side locks the object against the table).

**One click and a photo (track `command-pick-place`, simulation, n = 200 paired):** 86 % clean with perfect outlines, 76 % with SAM 2.1 tiny, 62 % by
subtracting the empty table. Better outlines did not give better picks. A first run was thrown out because the *control* had dropped to 54 %: some
shapes toppled by themselves and the parked gripper stood in the picture (park at 1.7 rad). Look at the control before the comparison.

**Clutter (track `command-pick-place`, 4 neighbours, random shapes, n = 200 paired):** placed without moving a neighbour: 62 %
unaware, 87 % when the jaw angle and opening are planned around them, 91 % with no neighbours. The plain success rate (80 %)
hid most of the damage: score what happens to the rest of the table too.

## 2026-12-23

**On-Call, a notification remix: compose for the arm instead of speeding the arm up. Same caveat: the
keyboard geometry is an unmeasured draft.** One finger at 1 rad/s needs about 0.1 s to repeat a key, 0.30-0.38 s
to reach the next white key and 0.43-0.59 s for two keys away. So each key triggers a sound, repeats
carry the fast rhythm, and a search over all orders of the sounds picks the keys.

- Result: `config/songs/oncall.yaml`, 58 notes, plays 58/58 on time with no extra note at 1 rad/s on the
  nominal keyboard at every tempo tried from 100 to 132 bpm (one practised play each, keys picked per tempo). Jingle Bells at the
  same cap is clean at 60 bpm and not at 120.
  The song has more repeats, so this compares songs, not controllers.
- The time budget (`plunge + hold + rise + slide`) predicted where notes come late: the first draft had 4
  transitions over budget at 100 bpm and lost 4 notes; with them rewritten there are none.
- On 10 misplaced keyboards (2 mm, 1 deg) at 120 bpm, 1 rad/s: 8/10 clean on the first play, 9/10 after 3
  practice passes (Wilson 95 % 0.60-0.98), 580/580 on time.
- Rejected idea: silent keys between the sounds, so a graze is not heard. Worse on every pose
  (`tracks/minilab/issues/002`).
- Sounds are synthesised and only imitate kinds of alert. The alerts follow the arm's MIDI; the beat and
  pad are a backing track on the clock.
- `minilab-sim remix-compose` asks Gemini for an arrangement and sends timing faults back to it. One reply so
  far (`gemini-4-helium`, low thinking, n = 1, no feedback round): good structure (build, drop, resolve), but
  61 beats instead of 64 and 7 moves too fast for the arm. Played on the twin: 49/56 on time, no extra
  notes. Whether feedback repairs it is untested: the free tier allows 20 requests a day, and rate-limit
  probing used them up. Our bug: the retry code slept on "retry in 15 h"; it now stops with the error.

**Colab runner (draft track `colab-train`).** Checked on a CPU with the real `lerobot-train` 0.7.1: stop on a time budget, resume
and checkpoint copies work. Not yet run on Colab. Our bug on the way: checkpoints already dropped from Drive
were copied again on every pass; now only newer ones are.

## 2026-12-15

**MiniLab Jingle Bells on the twin: speed, keyboard placement, and a practice bug. Same caveat as
2026-11-14: every keyboard number is an unmeasured draft, so these say what matters, not what the
real arm will do.** Song: Jingle Bells chorus, 51 notes, C4-G4. Unit of analysis for held-out runs
is the keyboard pose (10 per condition, `perturb_pose` sd 2 mm xy, 1 deg yaw, seed 0), not the note.

- Speed (nominal keyboard, 6 practice passes, on time = within 30 ms, of 51): 60 bpm is 51/51 at
  every cap. 120 bpm: 49 at 1.0 rad/s (2 wrong notes), 51 played / 46 on time at 1.5, 48 at 2.0.
  The late notes follow long jumps. Only 1.0 rad/s has been run on the real arm.
- Placement matters more than speed. Learned at the nominal pose and played on the 10 misplaced
  keyboards, clean plays (all on time, no extra note) at 2 rad/s were 5/10 at 60 bpm (Wilson 95 %
  0.24-0.76) and 0/10 at 120. Every extra note was the white key just below the target, 4-26 ms
  after it. One factor at a time (90 bpm): yaw +0.5 deg and up, or a sideways shift of -1 mm and
  more towards the low notes, adds extras; the other directions and depth (x +-3 mm) add none. The
  clean window is ~4 mm wide and sits off-centre (-1 to +3 mm) at the 5 mm fingertip offset.
- Negative result: centring the window (fingertip offset 5 -> 6.5 mm) did not help over the 10
  poses (fewer extras on 4-5 poses, more on 1-4; best sign test p 0.22) and lost note 72 in the key
  suite (the finger lands on the chassis cheek). Reverted.
- Practising on the misplaced keyboard itself (what the real arm will do: it only knows the measured
  pose, MIDI tells it what it hit), 90 bpm, 2 rad/s, same 10 poses, paired:
  old practice 5/10 clean, 18 extras; fixed practice 10/10 clean (0.72-1.00), 0 extras; better on
  5 poses, worse on none (two-sided sign test p 0.06). At 120 bpm extras fell from 47 to 0 but no
  pose is clean: 476-479/510 on time, the late notes after long jumps remain.
- Our bug: practice ignored a neighbour that sounded if that neighbour was also the previous or next
  song note. In Jingle Bells the grazed D4 under E4 is exactly such a note, so the commonest graze was
  never corrected. Fix: a song neighbour sounding within 60 ms of the press counts as a graze
  (`graze_window_s`; regression test `test_graze_of_a_song_neighbour_moves_the_aim`).
- Rejected draft: pooling all grazes into one rigid sideways + yaw aim correction. Same 10/10 as
  the one-line fix (120 bpm: 0 vs 2 extras), so the extra code was removed.
- Late notes at 120 bpm. Raising the practice lead cap (0.3 -> 0.5 s) changed nothing: the plunge
  cannot start before the slide ends, so the fixed phases decide. G4 -> C4 needs ~770 ms of travel
  at 1 rad/s against a 500 ms gap, so that note is lost at that cap whatever the timing. Shorter
  rise and settle (0.05 -> 0.03 s, 0.04 -> 0.02 s), with practice on each of the 10 misplaced
  keyboards, paired: 120 bpm 2 rad/s on time 478 -> 494/510, better on 9 poses, worse on 0 (sign
  test p 0.004); 1 rad/s 418 -> 437, 10/0 (p 0.002); 90 bpm unchanged at 510/510; extras 2 -> 1 and
  28 -> 27. Made the default. Caveat: a 30 ms rise is a twin number; the real servos may not lift
  that fast, which is a first thing to check on the arm. Still 0/10 clean poses at 120 bpm.
- For the real arm: register the keyboard pose to about 1 mm and 0.5 deg if possible, and expect a
  few practice passes to remove what is left. Next on the twin: the late notes after long jumps at
  120 bpm (the slide, not the plunge, is late).
- Video: `uv run minilab-sim video --bpm 60 --max-vel 1.0` (side and overview cameras, piano roll,
  sound synthesised from the emitted MIDI). Runs: `runs/minilab_sim/tempo-jb-v*`, `pose-sens/`,
  `practise-on-misplaced/`, `pooled/`, `video/`.
- Faster tempo: with the shorter rise and settle, 120 bpm plays 51/51 on the nominal keyboard at a
  3 rad/s joint speed cap (2 rad/s: 50; 140 bpm at 3 rad/s: 50 with 1 extra; 160 bpm: 46). 3 rad/s is
  an extrapolation of the twin's actuator fit; the real arm has only been run at 1 rad/s.
- Contact audit (`minilab-sim contacts`): logs every arm-keyboard contact and how far each unplayed
  key moved relative to its trigger. In the MIDI-clean 60 bpm play at 1 rad/s, an unplayed key (F4)
  reached 80 % of its trigger, and the second fingertip rested on neighbouring keys for about 42 s
  of the 60 s; deepest overlap 0.8 mm. MIDI scores this as perfect. Cause: the closed fingertip
  pair is about 18 mm wide on keys modelled 20 mm wide (draft numbers). Opened issue
  `tracks/minilab/issues/001`; target below 50 % on the nominal and misplaced keyboards. Needs the
  caliper key width; a narrow printed stylus is the candidate fix.
- Camera mount: replaced the photo-estimated stand-in boxes with the user's printed U20 mount
  (95 % of the real part lay outside the old boxes). First placement was upside down (caught by
  the user from a render). Now placed by putting the camera tray at the calibrated wrist camera and
  fitting the U-channel to the gripper motor, which moved the camera 14 mm / 15 deg from the
  calibration: an estimate until checked against the real part. The mount never touches the
  keyboard in the song.
- Process miss: the tuning runs above were done without gates written first and backfilled into
  `ledger.jsonl` afterwards; recorded in the research-harness friction log.
- Methods narrowed by the user: scripted planner + practice (incumbent), ACT, SmolVLA, ManiFlow, RL
  with a MIDI reward; no Diffusion Policy or Multitask DiT; no teleoperation for this task.
- Cinematic render: `minilab-sim export-anim`, then
  `tracks/blender-pipeline/minilab/cinematic.py` (Blender, EEVEE, 8 shots incl. the calibrated
  wrist camera; keys glow when the twin's MIDI says they sounded) and `make_film.py` (FluidSynth
  piano from the emitted MIDI, lyrics timed to the played notes).

## 2026-11-14

**MiniLab 3 sim environment, first version (CPU). Everything about the keyboard is a DRAFT: no dimension,
spring, trigger point or MIDI number has been measured on the real device yet (`config/minilab.yaml`,
`measured: false`).** These numbers say the pipeline works end to end and which design choices matter; they
are not a prediction for the real arm.

- What was built: `sim/minilab.py` (config -> MJCF: 25 sprung key hinges, 4 fader slides, 8 endless encoder
  hinges, static pads), `sim/minilab_midi.py` (joint positions -> the same `MidiEvent`s as `io/midi.py`, so
  `eval/scorer.py` is the one scoring path), `sim/minilab_press.py` (`uv run minilab-sim build|reach|press|suite`),
  `io/midi_map.py` (`uv run midi-map`, records the real device's notes/CCs). Scene = calibrated twin
  (`actuator_fit_a075` + play 0.3/1/1/0.7/0 deg + 0.088 deg quantisation) + keyboard.
- The USD in `assets/` has joints for the 25 keys only. Pads, encoders and faders are static meshes there, so
  their joints are ours. Its key physics are labelled estimates (0.6 / 0.3 N.m/rad, about 70 g at the front
  edge at bottom-out).
- Placement (kinematics only, `minilab-sim reach`): all 25 keys have a straight-down press plan with the
  keyboard centre 0.24-0.26 m in front of the base, y within +-3 cm, keys facing the arm. Closer than 0.24 m
  the middle keys are lost (too near the base); beyond 0.27 m the end keys need a tilted tool. Config uses 0.25.
- Scripted press = IK hover, straight down at 30 mm/s until the note sounds (max 12 mm past bottom-out), hold,
  retreat. Results on the twin, all 25 keys, keyboard pose error drawn per episode (sd xy / yaw), same seeds
  across variants. "Clean" = the target note and no other note.

  | variant | pose error | success | clean |
  |---|---|---|---|
  | full method | none | 25/25 [87-100 %] | 25/25 [87-100 %] |
  | full method | 2 mm / 1 deg | 194/200 = 97 % [94-99] | 176/200 = 88 % [83-92] |
  | full method | 4 mm / 1 deg | 195/200 = 98 % [94-99] | 149/200 = 75 % [68-80] |
  | white keys pressed 5 mm further back (x 0.090) | 2 mm / 1 deg | 194/200 [94-99] | 139/200 = 70 % [63-75] |
  | + no wrist-roll alignment | none | 23/25 [75-98] | 14/25 [37-73] |
  | + no wrist-roll alignment | 2 mm / 1 deg | 180/200 = 90 % [85-93] | 94/200 = 47 % [40-54] |
  | + open loop, 2 mm overpress | none | 13/25 [33-70] | 13/25 [33-70] |
  | + open loop, 2 mm overpress | 2 mm / 1 deg | 85/200 = 43 % [36-49] | 61/200 = 31 % [25-37] |

  The last four rows were run at press x 0.090, so they pair with the fourth row, not the second. Paired vs that
  row (n = 200): no roll alignment loses 14 successes and gains 0 (McNemar p = 1e-4), clean 47 vs 2; open loop
  loses 109 and gains 0 (p = 3e-33), clean 87 vs 9. The 0.090 -> 0.095 comparison used different pose draws
  (the aim point changes the RNG use only through the config, seeds equal), treat it as unpaired.
- Why each choice matters:
  - Stop on note-on: the twin's servos are about 8x softer than the nominal model and have no integral term, so
    a command 2 mm past bottom-out leaves every black key and both end keys unplayed. With the stop, the command
    ends a median 3.2-3.8 mm past bottom-out on the twin, and 1.6 mm *before* it with nominal servos.
  - Wrist roll: the two closed PincOpen fingertips form a patch about 32 x 18 mm. Unless its long side runs along
    the key, it lies diagonally across the neighbours once the arm pans (9 of 25 keys double-trigger at zero pose
    error).
  - Aim: the patch centre is ~5 mm to the side of the IK tip point (`finger_offset_m`). This comes from the
    finger meshes and needs checking on the real gripper.
- Known failures of the full method: with pose error the white keys still double-trigger (120 white-key trials
  account for all 24 unclean presses at 2 mm; black keys 80/80 clean). The patch is 18 mm wide on a 20.4 mm key,
  about +-1 mm of slack. Notes 48 and 72 fail 6/16 at 2 mm: the finger lands on the chassis side cheek, which the
  draft model puts 5 mm above the key tops. Whether the real cheek is that high is on the measurement list.
- Our own bugs on the way: (1) the first reach table showed zero straight-down placements; the cause was a
  shared "ready" pose the arm cannot reach at 90 deg pitch, not the keys. (2) Keys rested 14 % (white) into
  their travel against soft default joint limits; with stiffer limits the black keys then chattered (spring-mass
  resonance near the 5 ms step). Fixed with limit `solref 0.01` and hinge armature that about doubles key
  inertia. That armature is numerical, so sim MIDI velocities are not meaningful yet (median 15-16 on the twin).
  All rows above were rerun after these fixes.
- Not done: fader and encoder tasks in sim with the arm (only joint + MIDI unit tests), contact re-validation
  against anything real, the Playground/Warp port, any real-arm run. Scorer note: `EncoderDelta` measures from
  the first CC event, so it reads one step less than the knob actually moved.
- Runs: `runs/minilab_sim/` (`D_px095_*` = final config; `px090_*` = the ablations).

**MiniLab sim: fader and encoder skills (same day, same caveat: every keyboard number is an unmeasured
draft, and so are the fader friction, knob friction and counts per turn).** `sim/minilab_cc.py`,
`uv run minilab-sim fader|encoder|cc-suite`. Both steer the lowest point of the closed fingers along straight
lines in the keyboard frame and stop on the CC stream.

- Correction to the entry above: the 0.24-0.26 m placement band was computed with the white keys pressed at
  x 0.090. At the final 0.095 the all-25-keys-straight-down band is 0.25-0.28 m (at 0.24 two keys are lost).
  The config stays at 0.25, which is now the near edge of the band. Key-press results rechecked after today's
  changes: 25/25 clean; 194/200, 176 clean at 2 mm / 1 deg (unchanged).
- Reach: no fader and no encoder can be reached with the tool pointing straight down at this placement, so
  both skills work with the tool tilted (50 deg for faders, 60 deg for encoders). A tilted tool puts one
  fingertip 5.5-7.6 mm higher than the other, and most of the design follows from that.
- Results on the twin, 80 trials each, random targets (fader: random start and target at least 10 counts
  apart; encoder: +-4..30 counts), same seeds across rows. "Clean" = success, no other control moved, no pad
  touched.

  | task | variant | pose error | success | clean | median error (CC) |
  |---|---|---|---|---|---|
  | fader | closed loop | none | 80/80 [95-100 %] | 80/80 | 1.0 |
  | fader | closed loop | 2 mm / 1 deg | 80/80 [95-100] | 78/80 [91-99] | 0.7 |
  | fader | closed loop | 4 mm / 1 deg | 80/80 [95-100] | 69/80 [77-92] | 0.6 |
  | fader | open loop, calibrated offsets | none | 39/80 = 49 % [38-60] | 39/80 | 3.7 |
  | fader | open loop, calibrated offsets | 2 mm / 1 deg | 34/80 = 43 % [32-53] | 33/80 | 5.0 |
  | fader | closed loop, nominal servos | none | 80/80 | 80/80 | 0.8 |
  | encoder | closed loop | none | 80/80 [95-100] | 80/80 | 0.9 |
  | encoder | closed loop | 2 mm / 1 deg | 78/80 = 98 % [91-99] | 78/80 | 0.9 |
  | encoder | closed loop | 4 mm / 1 deg | 70/80 = 88 % [78-93] | 70/80 | 0.9 |
  | encoder | open loop, rolling without slip | none | 0/80 [0-5] | 0/80 | 12.2 |
  | encoder | open loop, rolling without slip | 2 mm / 1 deg | 0/80 [0-5] | 0/80 | 12.0 |
  | encoder | closed loop, nominal servos | none | 80/80 | 80/80 | 1.2 |

  Paired closed vs open loop (McNemar): fader 41 vs 0 discordant at zero error (p = 9e-13), 46 vs 0 at 2 mm;
  encoder 80 vs 0 and 78 vs 0. The open-loop fader baseline knows the true start value and uses contact
  offsets calibrated from closed-loop runs, so it is a fair "position only" baseline. The open-loop encoder
  baseline assumes rolling without slip and turns the knob roughly half as far as it should.
- Fader skill: come down between the pads and the cap (about 1 mm to spare each side), push away past the
  target, climb forwards over the cap, pull back to the target. Why always finish with a pull: when pushing
  away, the higher fingertip hangs over the far side of the cap and drags it back 5-11 counts when the arm
  leaves. After a pull nothing is beyond the cap.
- Encoder skill: lay the finger against the side of the knob that has free space (player side for the near
  row, the back for the far row) and move sideways +-6 mm so the knob rolls along it; return strokes are made
  clear of the knob. Start just outside and step in 1.5 mm after each stroke that turns the knob fewer than
  4 counts. Median 3 strokes.
- Failures. Fader: no failed targets; at 4 mm pose error 11/80 runs also dragged the neighbouring fader (the
  fingertip is 17 mm wide in a 21 mm lane). Encoder: all failures are "weak strokes": the search ran to its
  deepest pass and the knob barely turned or turned the wrong way (2/80 at 2 mm, 10/80 at 4 mm, both rows).
- Things that did not work, and bugs of ours:
  - First encoder version squeezed the finger between two knobs: it turned the neighbour and ran away. The
    free-side stroke replaced it.
  - A touch probe that feels for the knob through servo lag made things worse (76/80 at zero error, 40/80 with
    nominal servos, which do not lag). Removed.
  - Flipping the stroke direction after any wrong-way count caused runaways under pose error (one trial ended
    154 counts off). Now it flips once, and only after 5 counts the wrong way.
  - Backing straight off after a stop: the reversal takes up servo play, the fingertip dips ~3 mm and hooks
    the fader cap. With nominal servos a level retreat after a pull dragged the cap by friction instead (8/80).
    The retreat now rises at 45 deg.
  - The wrist-roll alignment used for key presses assumed a vertical tool and silently failed for a tilted
    one; it now searches for the roll angle. Side effect: tilted key presses are planned further out than
    before (not evaluated in physics).
  - The emitter's encoder had no detents and chattered on a count boundary (hundreds of events per turn);
    it now has hysteresis (`detent_hysteresis`, a guess).
- Not done / limits: the scorer's `EncoderDelta` still reads one count low (the skill aims for the true
  delta). Knob and fader friction are guesses, and the rolling stroke depends on them. Pads are static in
  the model, so a finger resting on a pad is only counted, not heard. No real-arm run.
- Runs: `runs/minilab_sim/fader_*`, `enc_*` (`cl` = closed loop, `ol` = open loop), `keys_recheck_*`.

**MuJoCo 3.15.0 -> 4.0.1, plus MuJoCo Playground 1.0.1 (`playground[rl]`) in the `sim` extra.**
mjlab 1.6.0 was ruled out because it pins `mujoco~=3.11`. Playground needs MuJoCo >= 4.0 and runs on MuJoCo Warp + torch, with
rsl-rl PPO. It ships `SO101PickCube`/`SO101PickCubeVision` and an SO-101 sysid task.

- Tests: 321 passed, the same as on 3.15.
- Open-loop twin: `gap compare runs/gap/20261018-125035_real --fitted` gave the same per-joint RMSE on both
  versions (210 values, max |diff| 3e-17). The actuator fit carries over unchanged.
- Contact physics changed. With the same bench MJCF and the same sinusoidal ctrl, the arm diverges by 2.7e-3 rad after
  0.5 s and 0.2 rad after 10 s (4.0 vs 3.15). A 1e-9 initial perturbation within 4.0 gives 1.8e-10 and 1.5e-6
  at the same times. So this is a systematic change, not chaotic sensitivity. Arm-only scene without the table: identical
  for the first 0.5 s, 4e-2 rad apart after 10 s.
- Does it matter for results? We ran `ppo_2M_s0` on the training twin (DR on, seeds 10000..10199), paired:
  3.15 143/200 = 72 % [65-77] vs 4.0.1 146/200 = 73 % [66-79]. Discordant 5 vs 8, McNemar p = 0.58,
  187/200 identical outcomes. The unstable count was 14 vs 15 (2 ms step). We found no evidence of a difference, but at n=200 we can only
  rule out shifts of about +-6 pp.
- Playground GPU smoke test: `SO101PickCube` with 1024 worlds on the RTX 3060 ran at ~57k env steps/s (0.42 s per
  iteration). That is 120x our 14-worker SB3 rig setup (481 fps), but on a different, simpler task. Peak RSS was 2.7 GB.
  The first launch spends ~1.5 min compiling Warp kernels.

**Rig back on (tray reset by the user). The first live `rig snapshot` aborted.** On the first move (rest -> HOME),
wrist_flex stuck at ~39 deg against a 15 -> 0 deg command. The servo drew 3.7 A and the 12 V bus sagged to 10.3 V,
so the voltage guard (10.8 V) stopped the run and parked. At rest the bus reads 12.0 V; sag vs total current
r = -0.99, so it is load-driven, and the root cause is the stall, not the PSU. The fingertip (FK of the measured
joints) stopped at x 0.24, z 0.03 m while the command went on to z 0.15. The cause is unknown: something on the
gripper or the wrist cable is catching. Telemetry: runs/telemetry/20261114-170034_harness_live.parquet.
Cause found with a live wrist-only sweep: the gripper was **open at rest**. With it closed, wrist_flex goes 83 -> 0 deg
freely (~20 mA, lag <= 2.4 deg). Fix: `RigArm.home()` now closes the gripper first when the fingertip is below z 0.
The next live snapshot arrived cleanly. Edge registration against the 2026-11-01 frame shows the tray is now **~3 cm
toward +y (the robot's left)**, rotated ~1 deg, from `config/rig.yaml`, so detection picks up the lip and shadows (7 blobs
for 5 objects). Either slide the tray back or re-measure rig.yaml (the twin uses it too) before running picks.
User: the new tray spot is reproducible, so `config/rig.yaml` now follows it. Tray +0.3 cm x / +2.8 cm y, cylinder
rim +2.4 cm y (edge/template registration against the 2026-11-01 frame; detection on today's frame then finds the
5 real blobs). The 18 cm front-lip strip also appears in the 2026-11-01 frame; it is an old artifact and `_valid` drops it.
Twin eval of `ppo_2M_s0` (trained on the old geometry), paired seeds 10000..10199: old tray 146/200 = 73 % [66-79],
new tray 135/200 = 68 % [61-74], discordant 24 vs 13, McNemar p = 0.10. A possible drop of ~5 pp, not significant at
n=200. Retraining on the new geometry is an option if the real rate is poor.
After a reboot (22:35) the follower board and both eMeet cameras did not enumerate on USB, so the live run waits.
Devices replugged (23:00). The tray and cylinder were back at the **original** 2026-11-01 spot (cylinder rim within
0.4 cm), so `rig.yaml` was reverted to the original values; the second spot is kept as a comment.
First live zero-shot learned picks (`ppo_2M_s0`, no learning): **2 attempts, 2 drag aborts**, 0/2. Attempt 1:
target (0.301, 0.042), 5.9x2.8 cm, 19 policy steps, closed tip at z -0.027 (table level). Attempt 2:
target (0.311, 0.054), a 7.6x4.6 cm blob (likely two touching objects), 25 steps, tip z -0.025. Both lifts lagged the
command, i.e. the gripper was pulling something anchored. **Own protocol bug:** attempt 2 should not have run. I
appended a live `rig pick` to an inspection command by mistake; it was stopped with SIGINT after the attempt
and parked. A drag abort should stop the session until a human has looked at the rig.
Runs: runs/rig/20261114-230009_pick, runs/rig/20261114-230117_pick.
Telemetry analysis (offline): both grasps **closed on nothing**. The gripper went fully open, the fingertip reached
the floor (FK z -3.0 cm, 0.4-0.7 cm from the detected centre), and the jaws closed to -3 deg (empty, < 60 mA). The
"drag" was a **false alarm**: the hover lag (gravity sag) is 9-11 mm, it shrinks to 1-5 mm while the fingers press on
the floor, and lifting off restores it (+6 mm). Shoulder current stayed < 50 mA. The 2026-11-01 free lift with an
empty, closed gripper shows the same lag growth (3 -> 15-18 mm). Fix in `rig/grasp_policy.py`: check for drag only
while something is in the jaws (q < q_empty - 0.12, the rule in scripted.py), with the baseline lag taken from the
free-air hover. Still open: why the jaws closed on nothing.
User observation of the two live attempts: the fingers came down **a bit behind the object** (on the robot side)
and **too top-down**; a slightly tilted approach would have worked. That matches the logs: closed-tip FK 0.4 cm short
in x (likely more in reality, since link/gear flex is invisible to the encoders), planned pitch 80 deg (the planner takes
the steepest feasible pitch).
Twin check of `ppo_2M_s0` with a cap on the planned pitch (paired, seeds 10000..10199): steepest 146/200 = 73 % [66-79]
(planned 70/80/90 deg: 67/70/87 %); cap 70 deg 126/200 = 63 % [56-69] (discordant 36 vs 16, p = 0.008); cap 60 deg
81/200 = 40 % [34-47] (p 2e-13). The policy only saw steep approaches in training, so tilt is out of distribution for it;
the twin cannot reproduce the real "short" error. Next: `planner max_pitch` + `GraspDR.pitch_cap_deg` (per-episode cap
60-90 deg); fine-tune `ppo_tilt_ft1M_s0` from ppo_2M_s0 (1M steps) so tilted grasps are in distribution, then eval
with fixed caps.

## 2026-11-01

**Auto-reset rig, first live pick: it moved the rig, and the verifier called it a success.**
Task:
- pick an object from the tray and drop it into the white cylinder, which returns it to the tray;
- scripted (`uv run rig pick`) as the baseline and demo generator, not the controller.

Attempt 1 (`runs/rig/20261101-124900_pick`):
- The target was a small blob in the tray's back corner, 1.5 cm from the side wall.
- The jaws closed toward that wall, closed on it (gripper stalled at -0.75 rad: "holding"), and
  lifting and swinging to the cylinder dragged the tray about 30 deg off square. The tray now
  hangs off the table edge, and the ball rolled onto the floor.
- The verifier said **success**: 5 blobs before, 5 after, target spot vacated. Counts alone
  can't tell a rearranged scene from a reset.
- The sustained-load guard (900 permille for 1.5 s) did not trip.

Fixes, none live-tested yet:
- `jaw_plan`: the open fingertips (assumed half-span 5 cm) must stay on the tray floor, else the
  object is skipped. Of today's 6 blobs, only the cube and T-piece qualify; the back-wall
  objects need a push primitive.
- The first 3 cm of the lift are slow, and the run aborts if the tip lag grows > 6 mm
  (probe data: free motion +2 mm, contact +5-8 mm).
- `rig_changed`: CIELAB change on the tray walls/rim + cylinder (objects masked out) against the
  run's first frame. 0.2 % for an undisturbed pair 13 min apart, 41 % for this attempt, 12.5 %
  with the arm in view. The run stops above 5 %.

Lesson: an auto-reset verifier must check the rig itself, not only the objects. A count-based
check passes the failure that matters most: the one that breaks the reset.

Other findings:
- The tray floor is not neutral in sunlight, so global thresholds fail; local CIELAB
  differences work.
- At HOME and at rest the gripper hides part of the tray. The observation pose swings the arm
  right of the cylinder with the wrist raised.
- `assets/cup.stl` (9 cm bore, 125 mm) is not the cylinder on the table (about 7 cm across).

**Rig twin: what had to change before a sim grasp meant anything.**
Five bugs or settings, each found because a number looked wrong:
1. Arm stuck at the observation pose: the twin started at the observation pose and swung
   straight to HOME, through the cylinder. The real code never does that move. The camera column
   box also touched the arm's convex hulls.
2. Held cube read as an empty gripper: at the 5 ms bench step the fingers sank through it
   (aperture read fully closed, cube lifted anyway). At 2 ms the aperture is -0.545, close to the
   real -0.75.
3. Ball rolled away before the fingers arrived: no rolling resistance with condim 4.
4. Grasps landed on top of tilted cubes: the fake detector's quaternion yaw is meaningless for a
   tilted or symmetric object. It now uses the silhouette + min-area rectangle, like the real
   detector.
5. Sim blew up at grasp time: x0.5 object-mass DR (15 g) squeezed by the fingers went unstable.
   Found by ablating each DR term (0/20 unstable without mass DR, 4-5/20 with).

After the fixes, scripted pick-and-drop in the twin: 22 % [11-37] (n=37). Cube 8/14; ball, T and
dome 0 (the T's stem blocks a finger; round objects squeeze out).

**Grasp training: four infrastructure problems, all ours.**
1. 103 fps with idle workers: a synchronous vector env waits for its slowest worker, and an
   env reset took 1.5 s, mostly the wrist-roll search (241 polished IK solves; FK looked up joint
   addresses by name each call). Coarse unpolished grid + polished refinement, cached addresses,
   vectorised coupling update: 0.058 s, identical plans on 10 test seeds. 481 fps alone.
2. No checkpoints: SB3's `CheckpointCallback(save_freq)` counts vector-env calls, so 200k with
   14 envs meant every 2.8M steps. Fixed for later runs; the current two runs only save at the end.
3. The grasp policy trained on nominal actuators. The closed-loop twin of the real arm has kp
   x0.12-0.14. Scripted grasp on the same 30 seeds: nominal 23 % [12-41], a075 37 % [22-54],
   fake real 10 % [3-26]. A second base is training on the a075 fit.
4. Two runs plus 5 probe processes (28 workers x 1.1 GB: torch 0.5 GB, env 0.6 GB) filled the
   31 GB of RAM and 6 GB of swap, and training fell to ~50 fps. The probes were killed (rerun
   later), and `RigSim` no longer keeps its `MjSpec` (-84 MB per worker).

Open: 5-10 % of training episodes end "unstable" (truncated, reward 0), steady over training,
the same in the archived run. Always the T-piece, dome or pear (multi-geom / ellipsoid), never
the cube or ball. It is a contact-solver problem when pinched, not the policy. Pending a variant
test: elliptic cone, 1 ms step, softer object contacts, noslip.
Result: 1 ms step, 0/150 unstable (was 11/150), same success. The elliptic cone was already set
in the MJCF, and 50 solver iterations changed nothing.

**Learned grasp vs scripted, and a post-training study that found nothing to post-train.**
- Learned vs scripted (PPO, 2M steps, paired n = 200, p < 1e-4 everywhere):
  - training twin: 72 % [65-77] vs 22 % [17-29];
  - "fake real" twin (a075 actuators, 2x play, slippery objects, 1 cm camera bias): 60 % vs 6 %.
- System ID before training (actuator fit) was worse on fake real: 48 % vs 60 %, 31 vs 7
  discordant pairs. One training seed per base, so this needs a second seed before it means
  anything.
- Post-training on fake real, 300-episode budget, sparse verifier-only reward, updates between
  attempts. 36 runs, **none** better than zero-shot:
  - residual SAC: worse in 9/9;
  - + RLPD-style prior mixing: still worse;
  - + critic warm-up: exactly the base during warm-up, then worse;
  - + 5-step returns: collapsed (26-31 %);
  - AWR residual: back to the base level (57-59 %), the least bad;
  - online camera calibration from grasps: 60-62 %, with an estimate confounded by the friction
    shift.
- Why there was little to gain:
  - shift ablation: the policy already ignores the actuator and play shifts; the 1 cm bias
    costs 8 pp and friction 4.5 pp;
  - correcting the bias perfectly gives 67 % (p = 0.11);
  - a dense-reward PPO oracle with 11x the budget was at 56 % after 200k steps.
- Lessons:
  1. Measure the headroom (oracle + per-shift ablation) *before* building post-training
     machinery. Here the zero-shot policy was close to what the shifted twin allows.
  2. Residual off-policy RL with a sparse reward and small exploration noise follows critic
     errors; conservative updates (AWR) at least do no harm.
  3. Don't estimate a sensor bias from contact outcomes while contact parameters are also
     unknown.


Not yet known: whether any of this transfers. The twin's grasp physics has not been compared
with a single real grasp, because the one real attempt grasped the tray.

## 2026-10-20

**Fingertip accuracy, run 3** (`runs/accuracy/20261020-170433_real`, 5 corners × 4 approaches).
In-plane error per corner: 10.5 mm median raw → 4.9 mm after the settle trim; play between
approach directions 3.1 → 1.3 mm. All 20 arrivals improved. Leftover: a 2–7 mm bias along base x,
same sign at every corner, larger at the far ones. Likely the fingertip model or the board
estimate, not the servo. Not yet shown: needs the ruler check of the closed fingertip.

**Insertion factor study (MuJoCo), three mistakes before a valid run.**
1. Protocol: the descent started while the soft servo was still moving, and the trim was frozen
   during the descent. "Soft servo + trim" read 0 %; fixed, it reads 100 %.
2. Friction: MuJoCo's default μ = 1.0 has a 45° friction angle, the same as the chamfer's slope,
   so a peg couldn't slide down it (μ ≥ tan 45°). Now μ = 0.35 (PLA on PLA). That was reasoning,
   not an observation: at the time the ramps were also reversed (bug 4), so the chamfer couldn't
   have worked either way.
3. Contacts: with the default 5 ms step and soft contacts, the position-controlled arm pushed the
   peg 2–4 mm into the walls, so episodes "inserted" through them. Caught because 1 mm perception
   error at 1 mm clearance gave 69 % where geometry allows ~15 %. Now 1 ms + stiff contacts,
   penetration < 0.1 mm, same result at 0.5 ms; every sweep checks penetration and flags itself
   invalid above 0.2 mm. Earlier sweep files are listed as invalid in `runs/insertion/README.md`.

4. Chamfer: the four ramp boxes were rotated the wrong way (surface normal pointing away from the
   hole). With 100 paired episodes, chamfer 0 vs 1 changed 1-6 outcomes (McNemar p 0.5-1.0):
   "the chamfer does nothing" would have been a confident, wrong finding. Caught by asking why a
   1 mm chamfer didn't widen the capture window, then printing the ramp normals. Now a test checks
   that a 1.2 mm offset jams without the chamfer and inserts with it.

Also found with the trace: from the base side, the stiff arm can land on the wall top up to
~2.6 mm short and **drag the peg across the top face into the hole** (the blocked arm's joint
errors push the tip sideways). Physically plausible for a position-controlled arm, direction-
dependent; a hypothesis for the printed-peg test, not a finding yet.

Lesson: a sim result that beats a back-of-the-envelope bound is a bug until shown otherwise; so is
a design change (a chamfer) that changes nothing.
Sweeps now print 95 % Wilson intervals, use paired episodes (episode i draws the same errors in
every row), and `insertion-study compare` runs an exact McNemar test.

**Insertion factor study, first valid result** (stiff contacts, correct ramps, 100 paired episodes per
cell; `runs/insertion/sweep_20261020-182557.json` chamfer 0, `-183359.json` chamfer 1). 95 % Wilson
intervals:

| factors | 1 mm, no chamfer | 1 mm, 1 mm chamfer | 2 mm, no chamfer | 2 mm, 1 mm chamfer |
|---|---|---|---|---|
| ideal / lag 68 ms | 100 [96-100] | 100 [96-100] | 100 [96-100] | 100 [96-100] |
| 2 deg deadband or soft servo, no trim | 0 [0-4] | 0 [0-4] | 0 [0-4] | 0 [0-4] |
| same + settle trim | 100 [96-100] | 100 [96-100] | 100 [96-100] | 100 [96-100] |
| perception error 1 mm | 34 [25-44] | 81 [72-87] | 73 [64-81] | 95 [89-98] |
| perception error 2 mm | 12 [7-20] | 40 [31-50] | 35 [26-45] | 63 [53-72] |
| all measured factors + trim | 24 [17-33] | 75 [66-82] | 62 [52-71] | 92 [85-96] |

- Once the trim fixes the controller, perception error decides 1 mm vs 2 mm.
- The chamfer is the biggest lever: paired McNemar, outcomes changed 47-0, 22-0, 28-0, 29-1, 51-0,
  30-0 in its favour. Geometry predicts ~75 % for 1 mm error with a +-1.5 mm window; measured 81 %.
- 2 of 400 chamfer successes went 0.21/0.25 mm into a wall; counting them as failures moves a rate
  by at most 1 point.
- Still a MuJoCo claim: perception error is modelled as centred Gaussian noise, the arm's lateral
  give comes from the twin. The printed-peg test decides it.

**Model-based command correction vs closed loop** (insertion study, 100 paired episodes, no chamfer;
`runs/insertion/sweep_20261020-223912.json`, `-224207.json`). Commands planned for an ideal actuator,
run on the servo-like plant (2 deg play, 68 ms lag, soft P loop):

| correction | 1 mm | 2 mm |
|---|---|---|
| none | 0 % [0-4] | 0 % [0-4] |
| settle trim (closed loop) | 100 % [96-100] | 100 % [96-100] |
| identified model: gravity feedforward + play lead, exact | 100 % [96-100] | 100 % [96-100] |
| model -10 % / -20 % (k and play underestimated) | 100 % / 100 % | 100 % / 100 % |
| model -30 % | 0 % [0-4] | 100 % [96-100] |
| model +10 % / +20 % / +30 % | 0 % | 0 % |
| model + trim | 100 % | 100 % |
| with 1 mm perception error: model vs trim | 9 % vs 24 % | 45 % vs 62 % |

- An exact servo model fixes the commands as well as the trim does, but it is brittle and lopsided:
  overestimating stiffness/play by 10 % already fails everywhere (the play lead overshoots), while
  underestimating by up to 20 % still works. The closed loop doesn't care.
- With perception error the trim beats the model, paired: 22 vs 7 and 27 vs 10 discordant episodes
  (McNemar p = 0.008 both). Practical rule: correct with a deliberately conservative (low) model and keep
  a closed loop on top.
- Still sim: the play model is a symmetric play operator; the real stop error may not be.

**Sim commands replayed on the real arm** (`insertion-study export-motion`, `gap run --live` x3 at
0.5 rad/s, `replay-check`; runs/gap/20261020-2311**_real). The scripted straight-down insertion from the
twin, raised 30 mm into free air, replayed open loop on the home SO-101. Peg-tip position from the
encoders (FK) in the final hold:

| run | real vs command, lateral | z | per-joint error lift / elbow / wflex |
|---|---|---|---|
| 1 | 3.22 mm (dx -3.22) | -1.24 mm | +0.27 / +0.24 / +0.46 deg |
| 2 | 2.87 mm (dx -2.87) | -1.04 mm | +0.27 / +0.15 / +0.46 deg |
| 3 | 3.39 mm (dx -3.39) | -1.46 mm | +0.35 / +0.24 / +0.46 deg |

- The twin predicts 0.2 mm; the arm lands ~3.2 mm short toward the base and ~1.2 mm low, repeatable
  to +-0.25 mm. Each joint is only 0.15-0.46 deg off, but all in the same direction (sag + stop error),
  so they add up at the tip.
- Systematic, not random: correctable (trim, or a conservative feedforward), but uncorrected it already
  exceeds a 1 mm-chamfer capture range at 1 and 2 mm clearance.
- Encoders only: link flex and the tool model are extra (tip-accuracy found a further 2-7 mm bias in
  the same -x direction), so the world-frame error of open-loop sim commands is larger still.

**Closed-loop twin: first one that reproduces "box calm, fit hunts"** (`gap closed-loop`; same 20 targets,
`--settle --max-vel 1.0`; runs/harness/twinplay/). Real arm: box policy 0/20 oscillation-guard trips, 24
command reversals/s; fit policy 20/20 trips, 51/s.

| twin | box: trips, reversals/s | fit: trips, reversals/s |
|---|---|---|
| nominal | 20/20, 217 | 20/20, 217 |
| nominal + play (0.3/1/1/0.7/0 deg) +- 0.088 deg quantisation | 20/20, ~174 | 19-20/20, ~165 |
| open-loop fit + play | 0/20, 23 | 0/20, 20 |
| fit^0.25 + play | 3/20, 135 | 20/20, 132 |
| fit^0.5 + play | 1/20, 42 | 7/20, 88 |
| **fit^0.75 + play + quant, 3 seeds** | **0/60, 18-38** | **24/60, 47-55** |
| fit^0.75 without play | 2/20, 1.8 | 11/20, 38 |

- The open-loop fit is over-damped closed-loop (both policies calm); nominal is under-damped (both hunt).
  Pulling the fit 25 % back toward nominal in log space, with the measured play, is the first twin where
  the ranking matches the arm: box calm (0/60) and fit hunting (24/60).
- The play operator is what gives the calm policy its real reversal rate (1.8/s without, 18-38/s with,
  real 24/s).
- Still short: the twin trips on 40 % of fit episodes vs 100 % real, and doesn't reproduce the fit
  policy's real misses (100 % vs 85 % success). Saved as `config/actuator_fit_a075.yaml` (candidate).
- Consistent with Tune to Learn: the policy trained on the over-damped fit overshoots on a livelier
  plant; the twin that reproduces it is livelier than the open-loop fit.

**Intrinsic insertion challenge + `intrinsic-core` agent skills (read 2026-10-20).** What the winning
teams did matches what the insertion study says:
- Perception and action split: a CAD-based foundation pose model for sub-mm part poses (the open repo wires
  FoundationPose, which needs RGB **and depth**), then classical insertion (spiral search, alignment
  correction) on real force-torque feedback. Our study: once the controller is fixed, perception error
  decides 1 vs 2 mm, and a chamfer buys the most; a search-on-contact strategy is the next baseline to add.
- Their force-control rule of thumb: the target contact force must exceed 2x the sensor's deadband, and the
  arm must settle before taring. Our analog: the servo's ~2 deg approach-dependent stop and friction set the
  smallest contact the following-error "sensor" can see; measure it before relying on it.
- The sim-to-real gap they hit was contact (force, snap-fit clicks, cables) - the same place our sim broke.
- Adopted the structure of their agent skills (hub + progressive-disclosure references, input-aware decision
  trees, paired guardrails, pre-action checkpoint, retry caps, contrastive failing/succeeding tables,
  completion criteria) for `.claude/skills/so101-*`, filled with this repo's own lessons.

**Decisions.**
- No servo teardown: the blog gets an animated schematic from public specs + our register reads.
- No weighing of links: keep model masses, randomise them in training, say so.
