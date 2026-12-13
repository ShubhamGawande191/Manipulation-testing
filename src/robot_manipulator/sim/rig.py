"""MuJoCo twin of the auto-reset rig: tray with sloped walls, the drop cylinder and the objects.

Geometry comes from ``config/rig.yaml`` (the overhead-camera / probe measurements), on top of the
bench scene (table, workspace camera, leader). Objects are primitives sized like the real ones
(cube, T-piece, ball, dome, pear). The cylinder's chute is not modelled as geometry: an object that
falls inside the tube below ``RETURN_DEPTH`` under the rim is "returned", i.e. teleported onto the
tray floor near the slot with pose noise (`RigSim.step_returns`). That is the auto-reset.

    from robot_manipulator.sim.rig import RigSim
    sim = RigSim(seed=0)            # model + data, objects scattered on the tray floor
    sim.render("workspace_cam")     # overhead view, same camera as the real one
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from robot_manipulator.rig.perception import load_rig
from robot_manipulator.sim.envs.reach import HOME_ARM
from robot_manipulator.sim.model import ASSET_DIR, JOINTS, joint_qpos_adr

WALL_H = 0.025  # tray wall height above its floor (m; estimate from the overhead image)
WALL_RUN = 0.018  # horizontal run of the sloped wall (outer rim ~2 cm beyond the inner floor)
WALL_T = 0.003
TUBE_WALL = 0.003
TUBE_SEGMENTS = 20
RETURN_DEPTH = 0.04  # below the rim inside the tube = dropped in
FRICTION = (0.6, 0.005, 0.0001)
# objects: condim 6 adds rolling resistance (with condim 4 a sphere never stops rolling)
OBJ_FRICTION = (0.6, 0.005, 0.002)
TIMESTEP = 0.002  # at the bench's 5 ms the fingers sink through a held cube (aperture reads closed)
# 1 ms removes the pinched-object blow-ups (T, dome, pear): scripted grasps 11/150 unstable at 2 ms,
# 0/150 at 1 ms, same success; ~20 % slower per step (2026-11-01)
TIMESTEP_STABLE = 0.001
TRAY_MASS = 0.3  # kg, estimate (light plastic tray)
TABLE_Z = -0.0275  # table top in the base frame


@dataclass(frozen=True)
class ObjSpec:
    name: str
    parts: tuple  # (type, size, pos) per geom, body frame
    mass: float
    rgba: tuple


OBJECTS = (
    ObjSpec("cube", (("box", (0.0175, 0.0175, 0.0175), (0, 0, 0)),), 0.03, (0.08, 0.08, 0.08, 1)),
    ObjSpec(
        "tpiece",
        (("box", (0.025, 0.0075, 0.01), (0, 0, 0)), ("box", (0.0075, 0.015, 0.01), (0, 0.0225, 0))),
        0.03,
        (0.05, 0.05, 0.05, 1),
    ),
    ObjSpec("ball", (("sphere", (0.015,), (0, 0, 0)),), 0.01, (0.9, 0.4, 0.2, 1)),
    ObjSpec("dome", (("ellipsoid", (0.022, 0.022, 0.016), (0, 0, 0)),), 0.03, (0.45, 0.5, 0.6, 1)),
    ObjSpec(
        "pear",
        (("sphere", (0.02,), (0, 0, 0)), ("sphere", (0.013,), (0, 0, 0.022))),
        0.03,
        (0.45, 0.5, 0.6, 1),
    ),
)


def _half_height(o: ObjSpec) -> float:
    t, size, pos = o.parts[0]
    return {"box": size[-1], "sphere": size[0], "ellipsoid": size[-1]}[t] - pos[2]


def build_spec(rig: dict | None = None, objects=OBJECTS, cylinder: bool = True) -> mujoco.MjSpec:
    rig = rig or load_rig()
    spec = mujoco.MjSpec.from_file(str(ASSET_DIR / "scene_bench.xml"))
    wb = spec.worldbody
    # the camera column's box is a rough estimate; the real arm clears it at HOME and at the
    # observation pose, the model's convex hulls touch it (2-5 mm). Visual only here.
    for g in spec.geoms:
        if g.name in ("column", "camera_arm"):
            g.contype = g.conaffinity = 0
    (x0, x1), (y0, y1), fz = rig["tray"]["x"], rig["tray"]["y"], rig["tray"]["floor_z"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    tray = wb.add_body(name="tray", pos=[cx, cy, fz])
    tray.add_freejoint(
        name="tray_free"
    )  # a loose tray on the table: grasps can drag it (2026-11-01)
    white = [0.95, 0.95, 0.93, 1]
    hx, hy = (x1 - x0) / 2 + WALL_RUN, (y1 - y0) / 2 + WALL_RUN
    tray.add_geom(
        name="tray_floor",  # from the table top up to the measured floor height, carries the mass
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[hx, hy, (fz - TABLE_Z) / 2],
        pos=[0, 0, -(fz - TABLE_Z) / 2],
        rgba=white,
        friction=FRICTION,
        mass=TRAY_MASS,
    )
    ang = np.arctan2(WALL_H, WALL_RUN)
    slant = np.hypot(WALL_H, WALL_RUN) / 2
    for k, (dx, dy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        along_x = dy != 0  # wall runs along x when it sits at +-y
        L = hx if along_x else hy
        off = ((y1 - y0) / 2 if along_x else (x1 - x0) / 2) + WALL_RUN / 2
        # tilt about the wall's long axis so the inner face slopes up and outwards
        axis = np.array([1.0, 0, 0]) if along_x else np.array([0, 1.0, 0])
        sgn = -dy if along_x else dx
        tilt = sgn * (np.pi / 2 - ang) if along_x else -sgn * (np.pi / 2 - ang)
        quat = np.zeros(4)
        mujoco.mju_axisAngle2Quat(quat, axis, tilt)
        tray.add_geom(
            name=f"tray_wall{k}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[L, WALL_T / 2, slant] if along_x else [WALL_T / 2, L, slant],
            pos=[dx * off, dy * off, WALL_H / 2],
            quat=quat.tolist(),
            rgba=white,
            friction=FRICTION,
        )
    c = rig["cylinder"]
    table_z = TABLE_Z
    # grasp training passes cylinder=False: the tube plays no part, and its 20 boxes cost contacts
    if cylinder:
        h = (c["rim_z"] - table_z) / 2
        r = c["radius"] + TUBE_WALL / 2
        tube = wb.add_body(name="cylinder", pos=[*c["rim_center_xy"], table_z + h])
        seg = 2 * r * np.tan(np.pi / TUBE_SEGMENTS)
        for k in range(TUBE_SEGMENTS):
            a = 2 * np.pi * k / TUBE_SEGMENTS
            q = np.zeros(4)
            mujoco.mju_axisAngle2Quat(q, np.array([0, 0, 1.0]), a)
            tube.add_geom(
                name=f"tube{k}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[TUBE_WALL / 2, seg / 2 + 0.0005, h],
                pos=[r * np.cos(a), r * np.sin(a), 0],
                quat=q.tolist(),
                rgba=[0.97, 0.97, 0.97, 0.6],
                friction=FRICTION,
            )
    types = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
        "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    }
    for o in objects:
        b = wb.add_body(name=o.name, pos=[cx, cy, fz + 0.05])
        b.add_freejoint(name=f"{o.name}_free")
        vol = []
        for t, size, pos in o.parts:
            s = list(size) + [0] * (3 - len(size))
            g = b.add_geom(
                type=types[t],
                size=s,
                pos=list(pos),
                rgba=list(o.rgba),
                friction=OBJ_FRICTION,
                condim=6,
                solref=[0.01, 1],  # as the PincOpen pads; 5 ms was unstable for light objects
            )
            vol.append(g)
        for g in vol:
            g.mass = o.mass / len(vol)
    return spec


class RigSim:
    """Model + data of the rig twin, with object scattering and the cylinder's auto-return."""

    def __init__(
        self,
        seed: int = 0,
        rig: dict | None = None,
        objects=OBJECTS,
        cylinder: bool = True,
        timestep: float = TIMESTEP,
    ) -> None:
        self.rig = rig or load_rig()
        self.objects = objects
        # the spec is not kept: it holds the mesh data again (~0.2 GB per training worker)
        self.model = build_spec(self.rig, objects, cylinder).compile()
        self.model.opt.timestep = timestep
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.arm_adr = joint_qpos_adr(self.model, JOINTS)
        self.obj_adr = {
            o.name: self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{o.name}_free")
            ]
            for o in objects
        }
        self.returns = 0
        self._renderer = None

    # ---------------------------------------------------------------- objects
    def obj_pos(self, name: str) -> np.ndarray:
        a = self.obj_adr[name]
        return self.data.qpos[a : a + 3].copy()

    def place(self, name: str, xy, yaw: float, drop: float = 0.002) -> None:
        o = next(o for o in self.objects if o.name == name)
        a = self.obj_adr[name]
        z = self.rig["tray"]["floor_z"] + _half_height(o) + drop
        self.data.qpos[a : a + 3] = [xy[0], xy[1], z]
        self.data.qpos[a + 3 : a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        da = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
        ]
        self.data.qvel[da : da + 6] = 0

    def scatter(self, margin: float = 0.03, min_gap: float = 0.05) -> None:
        """Objects at random non-overlapping poses on the tray floor."""
        (x0, x1), (y0, y1) = self.rig["tray"]["x"], self.rig["tray"]["y"]
        placed: list[np.ndarray] = []
        for o in self.objects:
            for _ in range(200):
                xy = self.rng.uniform([x0 + margin, y0 + margin], [x1 - margin, y1 - margin])
                if all(np.linalg.norm(xy - p) > min_gap for p in placed):
                    break
            placed.append(xy)
            self.place(o.name, xy, self.rng.uniform(-np.pi, np.pi))

    def settle(self, seconds: float = 0.5) -> None:
        for _ in range(int(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)

    def in_tube(self, name: str) -> bool:
        c = self.rig["cylinder"]
        p = self.obj_pos(name)
        return bool(
            np.hypot(*(p[:2] - c["rim_center_xy"])) < c["radius"]
            and p[2] < c["rim_z"] - RETURN_DEPTH
        )

    def step_returns(self) -> list[str]:
        """Teleport objects that fell into the tube back onto the tray (the chute), near the
        tray side facing the cylinder, with pose noise. Returns the names returned."""
        out = []
        (x0, x1), y0 = self.rig["tray"]["x"], self.rig["tray"]["y"][0]
        for o in self.objects:
            if self.in_tube(o.name):
                xy = self.rng.uniform([x0 + 0.03, y0 + 0.02], [x1 - 0.03, y0 + 0.07])
                self.place(o.name, xy, self.rng.uniform(-np.pi, np.pi), drop=0.02)
                self.returns += 1
                out.append(o.name)
        return out

    # ---------------------------------------------------------------- views
    def render(self, camera: str = "workspace_cam", size=(640, 480)) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, size[1], size[0])
        mujoco.mj_forward(self.model, self.data)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()


def _surface_points(model: mujoco.MjModel, data: mujoco.MjData, body: int) -> np.ndarray:
    """World-frame points on the body's geoms (box corners, sphere/ellipsoid rims)."""
    pts = []
    u = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body:
            continue
        size, R, c = model.geom_size[g], data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]
        t = model.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            local = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T * size
        else:
            r = np.array([size[0]] * 3) if t == mujoco.mjtGeom.mjGEOM_SPHERE else size
            v = np.linspace(-np.pi / 2, np.pi / 2, 7)
            uu, vv = np.meshgrid(u, v)
            local = (
                np.c_[
                    np.cos(vv.ravel()) * np.cos(uu.ravel()),
                    np.cos(vv.ravel()) * np.sin(uu.ravel()),
                    np.sin(vv.ravel()),
                ]
                * r
            )
        pts.append(c + local @ R.T)
    return np.vstack(pts)


def detect(sim: RigSim, noise_xy: float = 0.005, noise_yaw_deg: float = 5.0) -> list[dict]:
    """The overhead detector's output from the simulator state: the top-view silhouette of each
    object resting in the tray -> minimum-area rectangle (centre, long-axis angle, size), as
    `rig.perception.find_objects` does on the real image; plus the real detector's error
    (~5 mm, partial masks). Symmetric/tilted objects come out right, unlike a quaternion yaw."""
    import cv2

    (x0, x1), (y0, y1) = sim.rig["tray"]["x"], sim.rig["tray"]["y"]
    mujoco.mj_kinematics(sim.model, sim.data)
    out = []
    for o in sim.objects:
        p = sim.obj_pos(o.name)
        if not (x0 - 0.01 < p[0] < x1 + 0.01 and y0 - 0.01 < p[1] < y1 + 0.01 and p[2] < 0.03):
            continue
        pts = _surface_points(sim.model, sim.data, sim.model.body(o.name).id)[:, :2]
        (cx, cy), (w, h), ang = cv2.minAreaRect((pts * 1000).astype(np.float32))
        if w < h:
            ang += 90.0
        xy = np.array([cx, cy]) / 1000 + sim.rng.normal(0, noise_xy, 2)
        out.append(
            {
                "name": o.name,
                "xy": xy.round(4).tolist(),
                "area": 1000,
                "angle_deg": float(ang + sim.rng.normal(0, noise_yaw_deg)),
                "size_m": [max(w, h) / 1000, min(w, h) / 1000],
            }
        )
    return out


def tray_xy(sim: RigSim) -> np.ndarray:
    a = sim.model.jnt_qposadr[mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "tray_free")]
    return sim.data.qpos[a : a + 2].copy()


def scripted_episodes(
    n: int = 20,
    seed: int = 0,
    actuator_fit: str | None = None,
    play_deg=0.0,
    frames: str | None = None,
    policy: str | None = None,
) -> list[dict]:
    """Run the real arm's scripted grasp-and-drop (`rig.scripted`) on the twin, n attempts on a
    continuously auto-resetting tray. One row per attempt."""
    from robot_manipulator.harness.backend import SimBackend
    from robot_manipulator.rig.arm import GRIP_CLOSED, OBS_PAN, RigArm
    from robot_manipulator.rig.scripted import grasp_drop, plan

    sim = RigSim(seed=seed)
    be = SimBackend(model=sim.model, actuator_fit=actuator_fit, play_deg=play_deg, seed=seed)
    sim.data = be.data
    q_obs = np.r_[HOME_ARM, 0.0]
    q_obs[0] = OBS_PAN
    be.reset(q_obs)
    sim.scatter()
    for _ in range(50):
        be.command(q_obs)
    tray0 = tray_xy(sim)
    arm = RigArm(live=False, backend=be)
    arm.leave_observe()  # never a direct swing from the observation pose (the cylinder)
    q_empty = arm.grip(GRIP_CLOSED, wait_s=1.0)
    grasp = None
    if policy is not None:
        from robot_manipulator.rig.grasp_policy import LearnedGrasp

        grasp = LearnedGrasp(policy)
    rows = []
    for k in range(n):
        objs = detect(sim)
        plans = [(o, plan(arm, o, sim.rig)) for o in objs]
        ok = [(o, pl) for o, pl in plans if not isinstance(pl, str)]
        row: dict = {
            "k": k,
            "n_objects": len(objs),
            "skipped": [pl for _, pl in plans if isinstance(pl, str)],
        }
        if not ok:
            row["result"] = "no_graspable"
            rows.append(row)
            sim.scatter()  # stand-in for the push primitive we don't have yet
            continue
        o, pl = ok[sim.rng.integers(len(ok))]
        row["target"] = o["name"]
        before = sim.returns
        row.update(grasp_drop(arm, pl, sim.rig, q_empty, grasp=grasp))
        arm.home()
        for _ in range(100):  # 2 s for the object to fall
            arm.step(arm.cmd)
            sim.step_returns()
        row["returned"] = sim.returns - before
        row["tray_offset_mm"] = round(1000 * float(np.linalg.norm(tray_xy(sim) - tray0)), 1)
        row["result"] = (
            f"{row['lift']}_abort"
            if row["lift"] != "arrived"
            else "success"
            if row.get("holding") and row["returned"] == 1
            else "lost"
            if row.get("holding")
            else "miss"
        )
        if row["tray_offset_mm"] > 10:
            row["result"] = "rig_disturbed"
        rows.append(row)
        if frames:
            import cv2

            cv2.imwrite(f"{frames}/{k:03d}.jpg", cv2.cvtColor(sim.render(), cv2.COLOR_RGB2BGR))
        if row["result"] == "rig_disturbed":
            break
    return rows
