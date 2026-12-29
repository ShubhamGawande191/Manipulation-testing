---
track: start-poses
status: draft
stage: 03_sim-experiment
updated: 2026-12-29
---
# start-poses - do more starting poses make a co-trained policy transfer better?

One job: find out whether the number of starting poses in the data changes success on the real arm, with the amount of data held fixed.

Idea (user, 2026-12-29): 10 starting poses, the wrist camera on the table in some and over the workspace in others; about 1000 simulated episodes
per pose, plus 20 to 30 teleoperated ones per pose; a policy with a DINOv2 backbone; pick and place that is fairly complex. Close to UMI in spirit.

## Files
- `start_poses.py`: what the wrist camera sees from 240 random starting poses in the twin (30 s).

## What others found (read 2026-12-29, relevant pages of the full texts)
| Source | Found | What it leaves open |
|---|---|---|
| Jung and Park, 2608.11769 | same amount of data (306 and 304 episodes), 2 against 8 starting poses: mean success over 6 poses 5.8 to 63.3 % without, 14.2 to 72.5 % with wrist camera, 20 runs per pose | with 2 poses the pose gave away the side of the object, with 8 it did not: number and give-away changed together. Tests in simulation only, one large model, no training seeds reported on the pages read |
| Maddukuri et al., 2503.24361 | 20 real demonstrations plus 1000 simulated: 95 %, plus 100 simulated: 75 %. The share of simulated samples matters: best at 99 %, 60 % at 99.9 % | the start is only jittered, never studied |
| Lei et al., 2604.13645 | 50 real and about 3000 simulated: best when 1.6 to 30 % of samples are real | start not studied |
| Liu et al., 2610.00821 | 100 real: 26/50 on the robot; with 1500 matched simulated episodes 43/50 | one task; start not studied |
| Lin et al., 2410.18647 (UMI gripper) | different environments and objects count, more episodes of the same stop helping at about 50 each; fine-tuned DINOv2 beat ResNet and CLIP | environments, not starting poses |
| Nakura et al., 2609.32762 | keeping all image patches matters more than which encoder; one number vector per image loses the place of things | camera moved, not the arm |

Open, as far as found: number of starting poses against amount of data, in co-training, judged on a real arm.

## First check (twin, 2026-12-29, `start_poses.py`, 240 poses, 20 cube positions each)
| camera below the horizon | poses | cube in view | see it in 90 % of scenes | never |
|---|---|---|---|---|
| under 30 deg | 64 | 0 % | 0 | 64 |
| 30 to 45 deg | 42 | 0 % | 0 | 40 |
| 45 to 60 deg | 49 | 14 % | 0 | 18 |
| 60 to 75 deg | 51 | 38 % | 1 | 7 |
| 75 to 90 deg | 34 | 61 % | 5 | 0 |

From poses that look across the workspace the wrist camera does not see the cube. The scripted expert knows where it is anyway. A policy with only
the wrist camera cannot learn that: the same picture comes with many different right moves. So the policy also gets the workspace camera. Wrist
camera only is a second study, with an expert that looks first and then picks.
Limits: the camera as mounted in the twin, the cube area of `cube_place.py`, wrist roll within 30 deg of normal; real picture not compared.

## Hypothesis and rivals
Hypothesis: at the same number of episodes, 10 poses beat 1 on the real arm, also when the test starts at that 1 pose, because the arm then has
seen how to come back from places off its usual path.
1. It only helps when the test starts somewhere new. That is coverage, not transfer. Told apart by testing at the usual pose too.
2. A little random noise around one pose does the same.
3. The policy ignores the wrist camera and follows the workspace camera. Told apart by blanking each camera in a test.

## Design
Same episodes, objects, positions, camera errors and training steps in every arm; only the start differs. Cube and goal are drawn independently of the pose.

| arm | simulated episodes |
|---|---|
| `one` | 2000 from the usual pose |
| `near` | 2000 from small random offsets around it |
| `ten` | 200 from each of 10 poses, half looking down, half across |
| `every` | 2000, each from a new pose in the same range |

- 1000 per pose is a later step: `ten` with 200 against 1000. At the measured 0.21 s per 224-pixel picture (one core, no GPU), two cameras, 10 pictures per
  second and 10 s episodes, 10 000 episodes are about 117 core hours of drawing, 2000 about 23. Not measured on the bench GPU.
- Policy: small DINOv2, fine-tuned, all patches kept, flow matching head. 3 training seeds.
- Task: a plain cube is too easy (scripts and imitation reach 96 to 97 % in the twin). Pick one where `one` gets 40 to 70 %, for example a cube among
  look-alikes into a narrow cup. Chosen on tuning seeds only.

### Step 1, twin only, no real data
Train the four arms, test in the `shifted` twin on 200 paired scenes, from the usual pose, the 10 poses and 10 new ones.
Go on to step 2 only if, from the usual pose, `ten` beats `one` by 10 points or more with the 95 % interval (scenes and training seeds) above 0.
If the gain shows only from new poses, that is rival 1: still a result, and no real demonstrations are needed for it. If `near` does as well as `ten`,
stop: noise is cheaper. If `every` beats `ten` by 5 points, ten fixed poses are the wrong recipe in simulation.

### Step 2, real arm, person beside it
Teleoperate 10 poses x 20 episodes. Train: real only, real + `one`, real + `ten`, each with the share of real samples tuned in the twin.
Test 80 placements per policy, same layouts, order shuffled, half from the usual pose, half from new ones. 80 is what it takes to see 60 against 80 %
(80 % power, unpaired); a smaller gap will not be visible. The real demonstrations also differ in pose, so this measures what the simulated
poses add on top.

## Next
1. Decide the task and the owner: `command-pick-place` does imitation and RL for pick and place in another chat; share its scripts, do not copy them.
2. Expert from any of the ten poses, 100 episodes, success and time.
3. Seeds: step 1 tests on 87000-87199, tuning on 48000-48999.
