"""One fixed-size, single-use jog per encoder reading. The browser never owns torque."""

import secrets
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import numpy as np

from robot_manipulator.harness.backend import LeRobotBackend, clip_to_travel, travel_limits_deg
from robot_manipulator.harness.units import CMD_JOINTS, JointMap
from robot_manipulator.profile import ACTIVE, REPO

STEP = 0.02


@contextmanager
def read_only():
    port = Path(ACTIVE.port).resolve(strict=True)
    if subprocess.run(["fuser", "-s", str(port)]).returncode != 1:
        raise RuntimeError("Follower port unavailable or in use.")
    backend = LeRobotBackend(ACTIVE.port, JointMap.from_yaml(ACTIVE.joint_map), dry_run=True)
    try:
        yield backend
    finally:
        backend.close()


def position_issues(robot):
    """Report out-of-travel raw values before any target clipping or torque enable."""
    calibration = getattr(robot, "calibration", None)
    if not calibration:
        return ["Missing servo calibration"]
    raw = robot.bus.sync_read("Present_Position", normalize=False)
    issues = []
    for name in CMD_JOINTS:
        if name not in calibration or name not in raw:
            issues.append(f"{name} missing calibration or reading")
            continue
        limits = calibration[name]
        if not limits.range_min <= raw[name] <= limits.range_max:
            issues.append(
                f"{name} encoder {raw[name]} outside {limits.range_min}–{limits.range_max}"
            )
    return issues


def trial_issues():
    issues = []
    for stage in ("01_bench-check", "02_twin-calibration", "03_sim-experiment"):
        path = REPO / "stages" / stage / "output/check.md"
        if not path.is_file() or path.read_text().split("\n")[0].strip() != "pass":
            issues.append(f"No recorded pass for {stage}.")
    return issues


def require_trial():
    issues = trial_issues()
    if issues:
        raise RuntimeError(" ".join(issues))


@contextmanager
def supervised_session(transfer=False):
    """Only the local operator can start a physical session. Never called by HTTP."""
    require_trial()
    stages = REPO / "stages"
    bench = stages / "01_bench-check/output/check.md"
    protocol = stages / "04_real-trial/output/protocol.md"
    if date.fromtimestamp(bench.stat().st_mtime) != date.today():
        raise RuntimeError("Today's bench check is required.")
    if not protocol.is_file() or "embodied-assistant" not in protocol.read_text():
        raise RuntimeError("Missing embodied-assistant trial protocol.")
    if transfer and "cube-transfer" not in protocol.read_text():
        raise RuntimeError("Trial protocol does not cover cube-transfer.")
    from robot_manipulator.hw.telemetry import read_extras
    from robot_manipulator.rig.arm import TEMP_MAX_C, VOLT_MIN_V, RigArm

    with read_only() as backend:
        bus = backend._robot.bus
        if any(bus.sync_read("Torque_Enable", normalize=False).values()):
            raise RuntimeError("Unexpected torque. Inspect the arm.")
        issues = position_issues(backend._robot)
        if issues:
            raise RuntimeError("; ".join(issues))
        extras = read_extras(bus)
        if min(extras["voltage_v"]) < VOLT_MIN_V or max(extras["temp_c"]) > TEMP_MAX_C:
            raise RuntimeError("Check servo voltage and temperature.")
        dry = RigArm(live=False, backend=backend, max_vel=0.1)
        if not np.isfinite(dry.q).all() or dry.tip()[2] < 0.10:
            raise RuntimeError("Raised-tool session requires a verified raised starting pose.")
        if np.any(dry.q < dry.lo) or np.any(dry.q > dry.hi):
            raise RuntimeError("Start outside joint safety limits.")
        backend.command(dry.q)
        if not np.allclose(backend.joint_map.lerobot_to_sim(backend.last_command), dry.q):
            raise RuntimeError("Initial pose would be clipped.")
    if transfer:
        print("One physical 24 mm black cube transfer. Clear the table and keep hands away.")
    print("Joint cap 0.1 rad/s. Stop holds torque. Ctrl+C parks via HOME.")
    if input("Operator present, workspace and parking path clear? Type ENABLE: ") != "ENABLE":
        raise RuntimeError("Cancelled before torque enable.")
    require_trial()
    arm = RigArm(live=True, max_vel=0.1)
    panel = Panel(arm, transfer=transfer)
    try:
        if np.max(abs(arm.q - dry.q)) > 0.01:
            raise RuntimeError("Start changed after dry run.")
        yield panel
    finally:
        panel.aborted = True
        with panel.lock:
            arm.close()


class Panel:
    """Standalone server uses dry runs. A supervised trial can lend its existing RigArm."""

    def __init__(self, arm=None, *, transfer=False):
        self.transfer = transfer
        self.prepared = None
        self.arm = arm
        self.lock = threading.Lock()
        self.token = None
        self.aborted = False

    @contextmanager
    def connection(self):
        if self.arm is None:
            with read_only() as backend:
                yield backend
        else:
            require_trial()
            yield self.arm.be

    def cube_request(self, command, snapshot):
        from robot_manipulator.rig.arm import RigArm

        from .transfer import check_cube, execute, plan, targets, validate

        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Follower busy.")
        try:
            if self.aborted:
                raise RuntimeError("Trial halted. Operator inspection required.")
            prepared, self.prepared = self.prepared, None
            self.token = None
            if set(command) == {"action", "workspace_px"} and command["action"] == "plan":
                px = command["workspace_px"]
                xy, floor = targets(px)
                with self.connection() as backend:
                    arm = self.arm or RigArm(live=False, backend=backend, max_vel=0.1)
                    moves = plan(arm, xy, floor)
                    q = backend.read()["q"]
                    issues = position_issues(backend._robot)
                    if not np.all((q >= arm.lo) & (q <= arm.hi)):
                        issues.append("Start outside joint limits.")
                    if arm.tip(q)[2] < 0.10:
                        issues.append("Requires a raised starting pose.")
                    if not issues:
                        validate(arm, moves)
                    if backend.dry_run:
                        issues.extend(trial_issues())
                    result = dict(
                        targets_mm=(xy * 1000).round().astype(int).tolist(),
                        phases=[n for n, _ in moves],
                        issues=issues,
                        live=self.transfer,
                    )
                    if (
                        self.transfer
                        and self.arm is not None
                        and not backend.dry_run
                        and not issues
                    ):
                        check_cube(snapshot, px[0])
                        token = secrets.token_urlsafe(24)
                        self.prepared = (token, time.monotonic(), q.copy(), moves, px[0])
                        result["token"] = token
                    return result
            if set(command) != {"action", "token"} or command["action"] != "execute":
                raise ValueError("Expected a transfer plan or execution token.")
            if (
                not self.transfer
                or self.arm is None
                or not prepared
                or command["token"] != prepared[0]
            ):
                raise ValueError("No matching supervised transfer plan.")
            _, stamp, start, moves, source = prepared
            with self.connection() as backend:
                q = backend.read()["q"]
                torque = backend._robot.bus.sync_read("Torque_Enable", normalize=False)
                if (
                    backend.dry_run
                    or position_issues(backend._robot)
                    or not all(torque[j] for j in CMD_JOINTS)
                    or not np.isfinite(q).all()
                    or np.max(abs(q - start)) > 0.01
                    or np.max(abs(q - self.arm.cmd)) > 0.01
                    or self.arm.tip(q)[2] < 0.10
                ):
                    raise RuntimeError("Follower state changed. Inspect before continuing.")
                check_cube(snapshot, source)
                if time.monotonic() - stamp > 30:
                    raise ValueError("Transfer plan expired.")
                try:
                    execute(self.arm, moves, lambda: self.aborted)
                finally:
                    self.aborted = True
                return dict(completed=True)
        finally:
            self.lock.release()

    def request(self, command):
        if command == {"action": "stop"}:
            self.aborted = True
            return {"stopped": True}
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Another joint request is in progress.")
        try:
            if self.aborted:
                raise RuntimeError("Trial halted. Operator inspection required.")
            self.prepared = None
            jog = command != {"action": "read"}
            if jog and self.transfer:
                raise ValueError("Joint steps disabled during cube trial.")
            if jog:
                if (
                    set(command) != {"joint", "direction", "token"}
                    or command["joint"] not in CMD_JOINTS
                ):
                    raise ValueError("Expected one named joint.")
                if type(command["direction"]) is not int or command["direction"] not in (-1, 1):
                    raise ValueError("Expected one signed step.")
                if not self.token or command["token"] != self.token:
                    raise ValueError("Read encoders again before requesting another step.")
            self.token = None
            with self.connection() as backend:
                return self.exchange(backend, command if jog else None)
        except Exception:
            if self.arm is not None:
                self.aborted = True
            raise
        finally:
            self.lock.release()

    def exchange(self, backend, jog):
        q = backend.read()["q"]
        bus = backend._robot.bus
        torque = bus.sync_read("Torque_Enable", normalize=False)
        if not np.isfinite(q).all():
            raise RuntimeError("Invalid encoder reading.")
        issues = position_issues(backend._robot)
        target = None
        if jog:
            if issues:
                raise RuntimeError("; ".join(issues))
            if time.monotonic() - self.stamp > 30 or np.max(abs(q - self.last)) > 0.01:
                raise ValueError("Pose changed or expired. Refresh encoders.")
            target = q.copy()
            index = CMD_JOINTS.index(jog["joint"])
            target[index] += STEP * jog["direction"]
            jm = backend.joint_map
            travel = travel_limits_deg(backend._robot)
            mapped = jm.lerobot_to_sim(clip_to_travel(jm.sim_to_lerobot(target), travel))
            if not np.allclose(target, mapped, atol=1e-6):
                raise ValueError("Target would be clipped by calibrated travel.")
            if backend.dry_run:
                backend.command(target)
            else:
                arm = self.arm
                if arm is None or not all(torque[j] for j in CMD_JOINTS):
                    raise RuntimeError("No supervised torque session.")
                if (
                    np.any(target < arm.lo)
                    or np.any(target > arm.hi)
                    or np.max(abs(arm.cmd - q)) > 0.01
                ):
                    raise RuntimeError("Outside joint limits or unsettled arm.")
                if min(arm.tip(q)[2], arm.tip(target)[2]) < 0.10:
                    raise RuntimeError("Manual joint steps require a raised tool.")
                arm._guards()
                arm._next = time.monotonic()
                for waypoint in np.linspace(arm.cmd.copy(), target, 16)[1:]:
                    if self.aborted:
                        raise RuntimeError("Jogs stopped. Torque remains on.")
                    measured = arm.step(waypoint)
                    if np.max(abs(measured - waypoint)) > 0.04:
                        raise RuntimeError("Tracking error. Trial halted.")
                arm._guards()
                q = backend.read()["q"]
        self.last = q.copy()
        self.stamp = time.monotonic()
        self.token = secrets.token_urlsafe(16)
        return dict(
            issues=issues,
            names=CMD_JOINTS,
            measured=q.tolist(),
            torque=[bool(torque[j]) for j in CMD_JOINTS],
            target=None if target is None else target.tolist(),
            token=self.token,
            dry_run=backend.dry_run,
            step=STEP,
        )
