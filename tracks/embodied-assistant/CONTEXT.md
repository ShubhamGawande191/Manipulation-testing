---
track: embodied-assistant
status: active
stage: 01_bench-check
updated: 2026-12-17
---
# embodied-assistant - specify pick and place targets in a camera view

Can a person unambiguously specify a pick and a destination on one camera frame?

Run `uv run robot-assistant` from the checkout and open http://127.0.0.1:8787/.
Choose Workspace or Wrist. Click once to freeze and mark the object, then click
the destination. Further clicks adjust the destination. Reset clears the draft.
Close the tab to release cameras after three seconds before using other capture tools.

Downloaded JSON contains a clean JPEG data URL, camera role, selection time,
free text and two [x, y] pixel pairs measured from the top left at 640×480.
Keep private camera images outside Git. Draft downloads are annotations only. Depth,
grasp pose, motion and scene freshness cannot be inferred from these alone.

Next check: compare an agent's proposed points against human selections on
recorded scenes with similar distractors. Separate object identification errors
from placement errors. Physical execution is a separate supervised session.

## Step-by-step driving

`uv run --extra sim robot-assistant --teleop` serves /teleop: a person clicks or an agent posts single moves on the twin.
With `--live` the same page drives the arm of the supervised session below, with all its checks
(`tracks/agent-teleop/issues/003-drive-by-looking.md`). Not yet tried on hardware.

## Pointing preview

On a fresh machine run `uv run python -m robot_manipulator.assistant.assets` once.
This downloads checksum-pinned MediaPipe Tasks Vision, the hand landmarker,
Vosk Browser and small US English model to `~/.cache/so101-assistant`.
Inference runs locally in the browser. Run `node --test tests/pointing.test.mjs`
for the gesture and word rules.

Clear hands from the workspace view. Optionally check Use voice, then press
Point to select. Wait for the instructions. Keep one whole hand in view,
curl other fingers and hold the index fingertip over each target for 0.8 s.
With voice enabled say “pick this up” then “place it here” at the respective
points. Wait for marker 1 before moving. Reset stops listening. The two
positions must be more than 32 pixels apart. Review the markers on the initial
image. Reset if anything moved. This estimates the visible fingertip only,
without depth, object identification or correction for parallax.

## Browser control in simulation

Start with `uv run --extra sim robot-assistant`. A browser agent can press
**Run sample transfer** or mark two points in Workspace and press
**Simulate pick and place**. Auto-simulate triggers that same control on each
new pair. Read the result and use Previous / Next to inspect the eight sampled
poses. Increase / Decrease buttons change individual joint poses by 0.05 rad
and replace the replay with a kinematic preview. The assistant does not
interpret free text or send frames to a model.

The simulation starts at approach, uses an empty table with one 24 mm,
15 g cube at marker 1, and projects both markers onto the configured floor.
Success requires a lift over 35 mm and final center error under 20 mm.
No approach from the actual arm state, observed object geometry, real-world
obstacles, grasp verification or hardware execution is modeled by this tool.

## Physical follower panel

Run `uv run robot-assistant --follower` to enable physical encoder reads and
dry-run target checks. Read encoders, then use a named plus or minus control.
Readings are snapshots. A single-use request expires after 30 seconds or a
pose change. A step is 0.02 rad in CMD order. On the gripper, plus closes.
The standalone process never enables torque. There is no HTTP switch for live mode.
A supervised harness session can attach a Panel to its existing RigArm for
raised-tool jogs after the trial gates pass. The session owns stop, parking,
and torque release. These jogs do not implement a tabletop grasp.

## Supervised joint session

The separate terminal mode `robot-assistant --live` is for an operator-present,
raised-tool jog trial only. It checks the recorded stage passes and the trial
protocol before opening the follower. It requires an already verified elevated
starting pose, clear parking path and local operator enable. It does not lift
from the table or pick up objects. Keep the physical stop accessible.
Use Read encoders then Move for one 0.02 rad joint request at a time.
Stop motion latches out further steps but leaves torque on. It is not
an emergency power cut. Ctrl+C initiates the harness parking motion via HOME
and torque release. Do not start a new session after an abort until inspected.
Record view captures the displayed canvas only, including markers and frozen
frames, to a silent WebM. It does not record the surrounding controls.

## Supervised cube transfer candidate

In the follower panel, select the top center of one 24 mm black cube and a
clear tabletop destination using Workspace clicks or pointing and speech.
Press **Plan physical pick and place**. A browser agent can use these same
controls. The note field is descriptive only. Planning reads the arm, projects
the two pixels onto the cube top and table respectively, and solves the joint
path without a dynamics rollout. A list of phases alone does not mean the
start pose or the route has passed validation.

The candidate is unvalidated on hardware. It assumes an empty bench apart
from the cube, no hands or fixtures in reach, and a verified approach and
parking path. It does not detect obstacles, measure cube size or confirm
placement visually. The dark cube detector only covers the central camera area.

After lab promotion and review of the startup and parking path, the supervised
session option is `--live --cube-transfer` on robot-assistant. The local
trial protocol must cover embodied-assistant and cube-transfer. This mode
replaces jogs with one transfer. Local operator enable applies torque.
The browser offers **Execute physical pick and place** only after planning
and a camera check. A plan expires after 30 seconds. Execution rechecks the
cube and encoders, then uses RigArm at 0.1 rad/s with monitored grip, tracking
and drag. Keep the physical stop accessible throughout. Closing a tab does
not stop the arm. Stop motion latches further commands off and holds torque.
The terminal owns parking and torque release. Inspect after any abort.
Verify placement visually and log the attempt per stage 04.
