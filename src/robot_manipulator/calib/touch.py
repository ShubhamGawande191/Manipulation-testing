"""Check the arm model with the table as the ruler (torque off, a person moves the arm).

Rest the closed fingertips on the bare table in several poses. The model then has to put its lowest
finger point at 0 mm each time; what it says instead is the model's error at that pose. This never
enables torque and refuses to start if torque is on. Run ``uv run touch-check``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import typer
from rich.console import Console

from robot_manipulator.harness.units import JointMap
from robot_manipulator.profile import ACTIVE
from robot_manipulator.sim.envs.cube_place import TABLE_Z
from robot_manipulator.sim.model import JOINTS, apply_joint_couplings, joint_qpos_adr, load_model

app = typer.Typer(add_completion=False)
console = Console()
FIT = (1, 2, 3)  # shoulder_lift, elbow_flex, wrist_flex: the joints that set the height
PRIOR_DEG, PRIOR_TABLE_MM, NOISE_MM = 3.0, 2.0, 1.0  # expected size of each error
POSES = (
    "fingers straight down, close to the base",
    "fingers straight down, middle of the table",
    "fingers straight down, far out",
    "fingers leaning forward, middle",
    "folded as when parked",
    "folded, elbow a little more open",
)


class Fingers:
    """Lowest point of the fingers above the table (mm) for joints in rad, CMD order."""

    def __init__(self):
        import mujoco

        self._mj = mujoco
        self.m = m = load_model("so101_pinc.xml")
        self.d = mujoco.MjData(m)
        self.adr = joint_qpos_adr(m, JOINTS)
        self.parts = []
        for i in range(m.ngeom):
            k = m.geom_dataid[i]
            if k >= 0 and "finger" in m.body(m.geom_bodyid[i]).name:
                a = m.mesh_vertadr[k]
                self.parts.append((i, m.mesh_vert[a : a + m.mesh_vertnum[k]]))

    def lowest(self, q) -> np.ndarray:
        self.d.qpos[self.adr] = q
        apply_joint_couplings(self.m, self.d)
        self._mj.mj_forward(self.m, self.d)
        pts = [v @ self.d.geom_xmat[i].reshape(3, 3).T + self.d.geom_xpos[i] for i, v in self.parts]
        pts = np.vstack(pts)
        return 1e3 * (pts[pts[:, 2].argmin()] - [0, 0, TABLE_Z])

    def height(self, q, offset_deg=(0, 0, 0)) -> float:
        q = np.array(q, float)
        q[list(FIT)] += np.radians(offset_deg)
        return float(self.lowest(q)[2])


def fit(fingers: Fingers, qs) -> tuple[np.ndarray, float]:
    """Joint offsets (deg: lift, elbow, wrist) and table height (mm) that bring all touches to 0.
    Few touches cannot fix four numbers, so each is held near zero by its expected size."""
    x = np.zeros(4)
    prior = np.diag([1 / PRIOR_DEG] * 3 + [1 / PRIOR_TABLE_MM])
    for _ in range(5):
        r = np.array([fingers.height(q, x[:3]) - x[3] for q in qs]) / NOISE_MM
        steps = 0.2 * np.eye(3)
        jac = [
            [(fingers.height(q, x[:3] + s) - fingers.height(q, x[:3] - s)) / 0.4 for s in steps]
            for q in qs
        ]
        jac = np.c_[np.array(jac), -np.ones(len(qs))] / NOISE_MM
        x = x - np.linalg.lstsq(np.vstack([jac, prior]), np.r_[r, prior @ x], rcond=None)[0]
    return x[:3], float(x[3])


def left_out(fingers: Fingers, qs) -> list[float]:
    """Height error (mm) at each touch after fitting on the others only."""
    out = []
    for i, q in enumerate(qs):
        off, table = fit(fingers, [p for j, p in enumerate(qs) if j != i])
        out.append(fingers.height(q, off) - table)
    return out


def report(qs, names) -> dict:
    f = Fingers()
    raw = [f.height(q) for q in qs]
    for n, z, q in zip(names, raw, qs):
        x, y, _ = f.lowest(q)
        console.print(f"  {z:+6.1f} mm at x {x:.0f}, y {y:.0f}: {n}")
    out = {"height_mm": raw, "poses": list(names), "q_rad": [list(map(float, q)) for q in qs]}
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    console.print(f"model error over {len(qs)} touches: {rms(raw):.1f} mm rms (0 = perfect)")
    if len(qs) >= 5:
        off, table = fit(f, qs)
        held = left_out(f, qs)
        console.print(
            f"suggested extra offsets (deg) lift {off[0]:+.1f}, elbow {off[1]:+.1f}, wrist "
            f"{off[2]:+.1f}, table {table:+.1f} mm: {rms(held):.1f} mm rms on touches left out"
        )
        console.print("Nothing was changed in the config.")
        out |= {"offset_deg": off.tolist(), "table_mm": table, "left_out_mm": held}
    return out


@app.command()
def main(
    port: str = typer.Option(ACTIVE.port),
    robot_id: str = typer.Option(ACTIVE.robot_id),
    joint_map: Path = typer.Option(ACTIVE.joint_map),
    replay: Path | None = typer.Option(None, help="recompute from a saved touches.json, no arm"),
) -> None:
    if replay:
        old = json.loads(replay.read_text())
        report(old["q_rad"], old["poses"])
        return
    from lerobot.robots.so_follower import SOFollower

    from robot_manipulator.arm import build_follower_config

    jm = JointMap.from_yaml(joint_map)
    robot = SOFollower(build_follower_config(port=port, robot_id=robot_id, cameras=False))
    robot.bus.connect()
    qs, names = [], []
    try:
        if any(robot.bus.sync_read("Torque_Enable", normalize=False).values()):
            raise RuntimeError("follower torque is on: run `uv run teleop --park-only` first")
        f = Fingers()
        console.print("Torque is off. Clear the table, close the fingers and hold the arm.")
        for name in POSES:
            if input(f"{name}: let the fingertips rest, Enter to save, s to skip: ").strip():
                continue
            reads = []
            for _ in range(10):
                pos = robot.bus.sync_read("Present_Position")
                reads.append(jm.lerobot_to_sim({f"{j}.pos": float(pos[j]) for j in JOINTS}))
                time.sleep(0.03)
            if np.ptp(reads, axis=0).max() > np.radians(0.5):
                console.print("[yellow]the arm moved while reading: skipped, not saved[/]")
                continue
            qs.append(np.median(reads, axis=0))
            names.append(name)
            console.print(f"  saved, the model says {f.height(qs[-1]):+.1f} mm")
    finally:
        robot.bus.disconnect(disable_torque=False)
    if qs:
        path = Path("runs/touch") / time.strftime("%Y%m%d-%H%M%S") / "touches.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(report(qs, names), indent=1))
        console.print(f"saved {path}")


if __name__ == "__main__":
    app()
