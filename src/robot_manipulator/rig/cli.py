"""Auto-reset rig on the real arm: pick from the tray, drop in the cylinder (it refills the tray).

uv run rig hover-test --live      # stack check: HOME -> hover over the tray -> HOME -> park
uv run rig probe --live           # find the tray floor height by encoder-stall contact
uv run rig snapshot --live        # arm out of view -> overhead frame -> tray objects -> park
uv run rig cube --place 0.25,0.05  # look only: find the black cube, check the command, draw it
uv run rig pick --live            # scripted pick -> drop in the cylinder -> verify (demo generator)
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import typer

from robot_manipulator.rig.scripted import joint_goal

app = typer.Typer(add_completion=False, help=__doc__)
REPO = Path(__file__).resolve().parents[3]


def _run_dir(name: str) -> Path:
    d = REPO / "runs" / "rig" / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _valid(o: dict, rig: dict) -> bool:
    """Graspable tray blob: not a wall-edge shadow strip, inside the tray (plus the walls)."""
    (x0, x1), (y0, y1) = rig["tray"]["x"], rig["tray"]["y"]
    long_, short = o["size_m"]
    x, y = o["xy"]
    inside = x0 - 0.01 < x < x1 + 0.01 and y0 - 0.01 < y < y1 + 0.01
    return long_ < 0.08 and short > 0.012 and inside


@app.callback()
def _root() -> None:
    """Auto-reset rig tools."""


@app.command("hover-test")
def hover_test(
    live: bool = typer.Option(False, "--live/--dry-run"),
    x: float = 0.22,
    y: float = 0.06,
    z: float = 0.06,
) -> None:
    from robot_manipulator.rig.arm import RigAbort, RigArm

    out = _run_dir("hover")
    arm = RigArm(live=live)
    rec = {"start_tip": arm.tip().tolist()}
    try:
        rec["home"] = arm.home().reason
        q, ph = joint_goal(arm, [x, y, z])
        r = arm.move_joints(q, timeout=20)
        rec.update(
            hover=r.reason,
            pitch_deg=float(np.degrees(ph)),
            cmd_tip=r.cmd_tip.tolist(),
            tip=r.tip.tolist(),
            err_mm=(1000 * (r.tip - r.cmd_tip)).tolist(),
        )
        rec["extras"] = {k: v.tolist() for k, v in (arm.extras or {}).items()}
        rec["home2"] = arm.home().reason
    except RigAbort as e:
        rec["abort"] = str(e)
    finally:
        arm.close()
        (out / "result.json").write_text(json.dumps(rec, indent=1))
        typer.echo(json.dumps(rec, indent=1))


@app.command()
def probe(
    live: bool = typer.Option(False, "--live/--dry-run"),
    points: str = typer.Option("0.22,0.07;0.27,0.06;0.17,-0.075", help="x,y;x,y;... (m, base)"),
    hover_z: float = 0.05,
    floor_z: float = -0.06,
    speed: float = 0.015,
) -> None:
    """Touch down with the closed fingertip at each point; the stall height is the surface."""
    from robot_manipulator.rig.arm import GRIP_CLOSED, RigAbort, RigArm

    out = _run_dir("probe")
    pts = [tuple(float(v) for v in s.split(",")) for s in points.split(";")]
    arm = RigArm(live=live)
    rec: dict = {"points": []}
    try:
        arm.home()
        arm.grip(GRIP_CLOSED)
        for x, y in pts:
            q, ph = joint_goal(arm, [x, y, hover_z], grip=GRIP_CLOSED)
            arm.move_joints(q, timeout=20)
            r = arm.move_tip([x, y, floor_z], ph, speed=speed, contact=True)
            row = {
                "xy": [x, y],
                "pitch_deg": float(np.degrees(ph)),
                "reason": r.reason,
                "tip": r.tip.tolist(),
                "cmd_tip": r.cmd_tip.tolist(),
                "surface_z": float(r.tip[2]) if r.reason == "contact" else None,
            }
            rec["points"].append(row)
            typer.echo(json.dumps(row))
            np.save(out / f"descent_{x:.3f}_{y:.3f}.npy", np.array(r.log))
            arm.move_tip([x, y, hover_z], ph, speed=0.03)
        arm.home()
    except RigAbort as e:
        rec["abort"] = str(e)
    finally:
        arm.close()
        (out / "result.json").write_text(json.dumps(rec, indent=1))


def detect(out: Path, tag: str) -> list:
    """Overhead frame -> tray objects; saves the frame and an overlay under ``out``."""
    import cv2

    from robot_manipulator.cameras import camera_path
    from robot_manipulator.rig.perception import draw, find_objects, load_rig
    from robot_manipulator.vision.workspace import WorkspaceCamera, grab

    cam, rig = WorkspaceCamera.from_config(), load_rig()
    frame = grab(camera_path("workspace"))
    blobs, mask = find_objects(frame, cam, rig)
    img = draw(frame, blobs, cam, rig)
    img[mask > 0] = (0.5 * img[mask > 0] + [0, 120, 0]).astype(np.uint8)
    cv2.imwrite(str(out / f"{tag}.jpg"), frame)
    cv2.imwrite(str(out / f"{tag}_objects.jpg"), img)
    return [
        {
            "xy": b.xy.round(4).tolist(),
            "area": b.area,
            "angle_deg": round(b.angle_deg, 1),
            "size_m": [round(v, 4) for v in b.size_m],
        }
        for b in blobs
    ]


@app.command()
def snapshot(live: bool = typer.Option(False, "--live/--dry-run")) -> None:
    """Swing the arm out of the camera's view, detect the tray objects, park."""
    from robot_manipulator.rig.arm import RigAbort, RigArm

    out = _run_dir("snapshot")
    arm = RigArm(live=live)
    rec: dict = {}
    try:
        rec["observe"] = arm.observe().reason
        rec["objects"] = detect(out, "obs")
    except RigAbort as e:
        rec["abort"] = str(e)
    finally:
        arm.close()
        (out / "result.json").write_text(json.dumps(rec, indent=1))
        typer.echo(json.dumps(rec, indent=1))


@app.command()
def pick(
    live: bool = typer.Option(False, "--live/--dry-run"),
    n: int = typer.Option(1, help="attempts (the cylinder refills the tray between them)"),
    grasp_dz: float = typer.Option(0.012, help="closed-fingertip height above the tray floor (m)"),
    hover_dz: float = 0.07,
    drop_z: float = typer.Option(0.16, help="fingertip height over the cylinder centre (m)"),
    return_s: float = typer.Option(4.0, help="wait for the object to come back to the tray (s)"),
    seed: int = 0,
    policy: Path = typer.Option(
        None, help="learned grasp run dir (sim-train-grasp); else scripted"
    ),
    residual: Path = typer.Option(None, help="residual SAC zip (sim-post-train / --learn)"),
    learn: bool = typer.Option(
        False, help="online residual SAC on the real arm (needs --policy; sim/post_train.py)"
    ),
) -> None:
    """Scripted pick-and-drop with a before/after tray check. A baseline and demo generator,
    not the task controller: the learned policy replaces the grasp part."""
    import cv2

    from robot_manipulator.rig.arm import GRIP_CLOSED, RigAbort, RigArm
    from robot_manipulator.rig.perception import RIG_CHANGED_MAX, load_rig, rig_changed
    from robot_manipulator.rig.scripted import grasp_drop, plan
    from robot_manipulator.vision.workspace import WorkspaceCamera

    rig, cam = load_rig(), WorkspaceCamera.from_config()
    rng = np.random.default_rng(seed)
    grasp = None
    if policy is not None:
        from robot_manipulator.rig.grasp_policy import LearnedGrasp

        grasp = LearnedGrasp(policy, residual=residual, learn=learn)
    elif learn or residual is not None:
        raise typer.BadParameter("--learn/--residual need --policy")
    out = _run_dir("pick")
    arm = RigArm(live=live)
    log = (out / "attempts.jsonl").open("a")
    rec: dict = {"attempts": 0, "success": 0}
    try:
        arm.home()
        q_empty = arm.grip(GRIP_CLOSED, wait_s=1.0)  # closed with nothing in the jaws
        rec["q_empty"] = q_empty
        arm.observe()
        before = [o for o in detect(out, "000_before") if _valid(o, rig)]
        for k in range(n):
            row: dict = {
                "k": k,
                "t": datetime.now().isoformat(timespec="seconds"),
                "n_before": len(before),
            }
            if not before:
                row["result"] = "no_objects"
                log.write(json.dumps(row) + "\n")
                break
            plans = [(o, plan(arm, o, rig, grasp_dz)) for o in before]
            row["skipped"] = [pl for _, pl in plans if isinstance(pl, str)]
            plans = [(o, pl) for o, pl in plans if not isinstance(pl, str)]
            if not plans:
                row["result"] = "no_graspable"  # near walls: needs a push primitive (not written)
                log.write(json.dumps(row) + "\n")
                break
            o, pl = plans[rng.integers(len(plans))]
            x, y = o["xy"]
            row["target"] = o
            arm.leave_observe()
            row.update(grasp_drop(arm, pl, rig, q_empty, hover_dz, drop_z, grasp=grasp))
            # a learned grasp that never lifted is an ordinary miss; anything else stops the run
            ok_lift = ("arrived", "timeout") if grasp is not None else ("arrived",)
            if row["lift"] not in ok_lift:
                row["result"] = f"{row['lift']}_abort"
                if grasp is not None:  # drag = something anchored grasped: the -5 event
                    grasp.finish(-5.0 if row["lift"] == "drag" else 0.0, True, out / "residual_sac")
                log.write(json.dumps(row) + "\n")
                break  # stop the run: something anchored was grasped; look at the frames
            holding = row.get("holding", False)
            arm.observe()
            t_wait = time.monotonic()
            pending = grasp is not None and grasp.learn
            time.sleep(return_s)
            after = [o2 for o2 in detect(out, f"{k:03d}_after") if _valid(o2, rig)]
            # against the run's first frame: the rig must never move, so drift can't accumulate
            ref, now = (cv2.imread(str(out / f)) for f in ("000_before.jpg", f"{k:03d}_after.jpg"))
            row["rig_changed"] = rc = rig_changed(ref, now, cam, rig)
            moved = (
                min((np.hypot(o2["xy"][0] - x, o2["xy"][1] - y) for o2 in after), default=1.0)
                > 0.015
            )
            row.update(n_after=len(after), target_moved=bool(moved))
            row["result"] = (
                "success"
                if holding and len(after) == len(before) and moved
                else ("lost" if holding else "miss")
            )
            if rc > RIG_CHANGED_MAX:
                row["result"] = "rig_disturbed"
            if pending:  # sparse reward from the verifier, as in the sim study (sparse_reward)
                rew = {"success": 10.0, "rig_disturbed": -5.0}.get(row["result"], 0.0)
                term = row["lift"] == "arrived"  # a timeout is a time limit, not an end state
                t_up = time.monotonic()
                row["grad_steps"] = grasp.finish(rew, term, out / "residual_sac")
                row["update_s"] = round(time.monotonic() - t_up, 2)
                row["cycle_s"] = round(time.monotonic() - t_wait, 2)
            rec["attempts"] += 1
            rec["success"] += row["result"] == "success"
            if grasp is not None and getattr(grasp, "trace", None):
                # (obs, action) per policy step + the verifier's label: the real-world RL buffer
                np.savez(
                    out / f"{k:03d}_trace.npz",
                    success=row["result"] == "success",
                    **{key: np.array(v) for key, v in grasp.trace.items()},
                )
            log.write(json.dumps(row) + "\n")
            log.flush()
            typer.echo(
                json.dumps(
                    {
                        k2: row[k2]
                        for k2 in (
                            "k",
                            "result",
                            "holding",
                            "q_closed",
                            "n_before",
                            "n_after",
                            "rig_changed",
                        )
                    }
                )
            )
            if row["result"] == "rig_disturbed":
                break  # never keep going on a moved rig: the reset no longer works
            before = after
    except RigAbort as e:
        rec["abort"] = str(e)
    finally:
        arm.close()
        log.close()
        (out / "result.json").write_text(json.dumps(rec, indent=1))
        typer.echo(json.dumps(rec))


@app.command()
def cube(
    place: str = typer.Option(None, help="destination x,y in the base frame (m)"),
    place_px: str = typer.Option(None, help="or the destination as a workspace pixel u,v"),
    policy: str = typer.Option("scripted", help="run dir of `sim-cube bc/ppo`, or 'scripted'"),
    live: bool = typer.Option(False, "--live/--look"),
    speed: float = typer.Option(0.4, help="1 = as trained (0.5 rad/s); start slow"),
    tries: int = typer.Option(1, min=1, max=3, help="after a miss: new photo, corrected aim"),
    aim: str = typer.Option(
        "searching", help="how: a rule of rig/retry.py or a `sim-retry fit` file"
    ),
) -> None:
    """Pick up the 24 mm black cube on the open table and put it at a point. One command per call.

    Without --live nothing moves: one photo, the cube it finds, and whether the command is allowed.
    With --live: stages 01-03 must have passed, and the operator types ENABLE for this command
    and stays for all its tries; an abort ends it."""
    import cv2

    from robot_manipulator.cameras import camera_path
    from robot_manipulator.rig import cube as rc
    from robot_manipulator.sim.envs.cube_place import TABLE_Z, Scripted
    from robot_manipulator.sim.train_cube import Policy
    from robot_manipulator.vision.workspace import WorkspaceCamera, grab

    if (place is None) == (place_px is None):
        raise typer.BadParameter("give --place or --place-px")
    cam = WorkspaceCamera.from_config()
    if place is not None:
        goal = np.array([float(v) for v in place.split(",")])
    else:
        goal = cam.pixel_to_plane([[float(v) for v in place_px.split(",")]], TABLE_Z)[0, :2]
    out, shots = _run_dir("cube"), []

    def photo():
        shots.append(grab(camera_path("workspace")))
        cv2.imwrite(str(out / f"photo{len(shots)}.jpg"), shots[-1])
        return shots[-1]

    if not live:
        fix = rc.locate(photo, cam)
        img = shots[-1].copy()
        dot = cam.project([[*goal, TABLE_Z]])[0]
        cv2.drawMarker(img, tuple(int(v) for v in dot), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        if fix is not None:
            cv2.polylines(img, [np.round(fix.outline).astype(int)], True, (0, 0, 255), 1)
        cv2.imwrite(str(out / "look.jpg"), img)
        why = "no single cube found (is the arm in the way?)" if fix is None else None
        why = why or rc.refuse(fix.xy, goal) or "ok"
        typer.echo(f"{why}  cube {None if fix is None else fix.xy.round(3)}  -> {out / 'look.jpg'}")
        return

    from robot_manipulator.assistant.follower import position_issues, read_only, trial_issues
    from robot_manipulator.rig.arm import RigAbort, RigArm
    from robot_manipulator.rig.retry import RULES
    from robot_manipulator.sim.train_retry import load_policy

    act = Scripted() if policy == "scripted" else Policy(policy)  # fail before torque, not after
    rule = RULES[aim] if aim in RULES else load_policy(Path(aim), "regression")
    issues = trial_issues()
    with read_only() as backend:
        issues += position_issues(backend._robot)
    if issues:
        raise typer.BadParameter("; ".join(issues))
    typer.echo(
        f"Up to {tries} live tries at {speed:.0%} speed with {policy}. Table clear except the cube?"
    )
    if input("Operator present, power switch in reach? Type ENABLE: ") != "ENABLE":
        raise typer.Abort()
    rec: dict = {"policy": policy, "speed": speed, "goal": goal.round(4).tolist(), "tries": []}
    rec["aim"] = aim
    arm = RigArm(live=True)

    def keep(a) -> None:
        rec["tries"].append({k: v for k, v in vars(a).items() if k != "trace"})
        np.savez(
            out / f"trace{len(rec['tries'])}.npz", **{k: np.array(v) for k, v in a.trace.items()}
        )

    try:
        done = rc.attempts(arm, act, photo, goal, cam, speed, tries, rule, report=keep)
        if len(done) > len(rec["tries"]):  # refused before moving
            keep(done[-1])
        rec["result"] = done[-1].result
    except RigAbort as e:
        rec["result"] = f"abort: {e}. Look at the arm before the next attempt."
    finally:
        arm.close()
        (out / "result.json").write_text(json.dumps(rec, indent=1, default=float))
        typer.echo(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    app()
