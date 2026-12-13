"""SO-101 + PincOpen in SuperDex (Meta): load, couple the four-bar, hold and grip.

Runs in SuperDex's own environment, not the repo's (no repo imports):

    uv run urdf-export                                   # -> runs/urdf/so101_pinc/*.urdf
    ~/tools/project_superdex/.venv/bin/python -I src/robot_manipulator/sim/superdex_so101.py \\
        runs/urdf/so101_pinc/so101_pinc_nomimic.urdf [--json out.json]

The URDF importer brings the PincOpen linkage in as four free revolute joints (arms + fingers).
Here they are tied to the gripper servo the way SuperDex ties the Robotiq 2F-85 linkage: one
linear transmission per joint, ``q_link - m * q_gripper = 0`` with the multipliers of our MJCF
equality constraints (arms -/+0.5, fingers +/-0.5, so the fingers stay parallel).

The check: hold a mid pose under gravity with a joint-space PD on the six servo joints only,
then close the gripper over 1 s and hold. Reported: arm tracking error, the largest transmission
residual (coupling), and finger parallelism (finger + arm angle, 0 = parallel). Pass criteria
(printed): residual < 0.02 rad, parallelism < 0.03 rad, arm error < 0.05 rad.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import superdex.physics as sdp
import superdex.robotics as sdr

SERVOS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# joint = multiplier * gripper (from sim/assets/so101/so101_pinc.xml <equality>)
COUPLING = {
    "pinc_right_arm": 0.5,
    "pinc_left_arm": -0.5,
    "pinc_right_finger": -0.5,
    "pinc_left_finger": 0.5,
}
# SuperDex ignores DOF forces on the shapeless 1 g "gripper" coupler of the MJCF, so the servo
# drives a real link of the four-bar instead (as the 2F-85 drives its knuckle): the right arm,
# q = DRIVE_GAIN * gripper. The other links (and the coupler) follow through transmissions.
DRIVE = "pinc_right_arm"
DRIVE_GAIN = COUPLING[DRIVE]
MID = {"shoulder_lift": -0.6, "elbow_flex": 0.8, "wrist_flex": 0.6}
GRIP_CLOSED = -1.5  # rad on the coupler (range -1.833..0)
KP_ARM, KD_ARM, TAU_MAX = 30.0, 1.0, 3.0  # STS3215 stall torque ~3 N m (12 V)
KP_GRIP, KD_GRIP = 2.0, 0.05
DT = 1.0 / 500.0
VERBOSE = False
# Joint dynamics from our MJCF defaults (sim/assets/so101/so101_pinc.xml). The reflected rotor
# inertia ("armature") is what keeps the light distal links (1 g gripper coupler) stable under the
# servo PD; without it the wrist and gripper oscillate.
SERVO_JOINT = {"inertia": 0.028, "viscous": 0.60, "coulomb": 0.052}
LINK_JOINT = {"inertia": 0.0001, "viscous": 0.005, "coulomb": 0.0}
GRIP_JOINT = {
    "inertia": 0.028,
    "viscous": 0.60,
    "coulomb": 0.052,
}  # servo inertia on the driven link


def build(urdf: str):
    prefab = sdr.load_bot_prefab_from_urdf_file(urdf)
    prefab.joints[0].type = sdp.ArticulatedJointType.HARD  # weld the base
    index = {prefab.joints[i].name: i for i in range(len(prefab.joints))}
    # every other four-bar joint (and the coupler, = gripper) follows the driven link:
    # q_j = (m_j / m_drive) * q_drive
    followers = {**{j: m for j, m in COUPLING.items() if j != DRIVE}, "gripper": 1.0}
    for name, m in followers.items():
        t = sdr.BotLinearTransmissionPrefab()
        t.name = f"pinc_{name}_coupling"
        t.joint_indices.extend([index[name], index[DRIVE]])
        t.joint_coefficients.extend([1.0, -m / DRIVE_GAIN])
        t.joint_axis_disps.extend([0.0, 0.0])
        t.stiffness = 1.0e5
        t.allow_compressive_force = True
        prefab.linear_transmissions.append(t)
    for i in range(len(prefab.joints)):
        j = prefab.joints[i]
        if j.type != sdp.ArticulatedJointType.REVOLUTE:
            continue
        d = SERVO_JOINT if j.name in SERVOS[:5] else (GRIP_JOINT if j.name == DRIVE else LINK_JOINT)
        j.inertia = d["inertia"]
        j.friction.viscous = d["viscous"]
        j.friction.coulomb = d["coulomb"]
    # Like the MuJoCo twin (arm geoms contype 0): no contact between the bot's own links, so the
    # PincOpen meshes (several not closed surfaces) cannot jam the linkage. World contact stays.
    names = [prefab.links[i].name for i in range(len(prefab.links))]
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            o = sdr.BotContactOverride()
            o.link_a, o.link_b, o.enable = names[a], names[b], False
            prefab.contact_overrides.append(o)
    dof, k = {}, 0
    for i in range(len(prefab.joints)):
        if prefab.joints[i].type == sdp.ArticulatedJointType.REVOLUTE:
            dof[prefab.joints[i].name] = k
            k += 1
    return prefab, dof


def run(urdf: str) -> dict:
    sdp.initialize(num_worker_threads=0)
    scene = sdp.create_scene("so101 pinc check")
    scene.set_gravity([0, 0, -9.81])
    prefab, dof = build(urdf)
    ctx = sdr.create_context()
    bot = sdr.create_bot(scene, prefab, ctx)
    actor = bot.get_articulated_actor()
    n = actor.get_num_dofs()
    root = actor.get_articulated_shape_info().dof_info[0].get_size()
    idx = {name: d + root for name, d in dof.items()}
    all_dofs = np.arange(n, dtype=np.int32)

    kp, kd = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for s in SERVOS[:5]:
        kp[idx[s]], kd[idx[s]] = KP_ARM, KD_ARM
    # gripper servo gains moved to the driven link: q_drive = G q_servo, tau_drive = tau_servo / G
    kp[idx[DRIVE]], kd[idx[DRIVE]] = KP_GRIP / DRIVE_GAIN**2, KD_GRIP / DRIVE_GAIN**2
    jsc = bot.create_controller("BASIC_JSC_PD")
    p = sdr.ControllerBasicJscPdParams()
    p.kp, p.kd = kp, kd
    p.saturation = np.full(n, TAU_MAX, np.float32)
    p.saturation[idx[DRIVE]] = TAU_MAX / abs(DRIVE_GAIN)
    p.deadband = np.zeros(n, np.float32)
    jsc.set_params(p)
    real = np.float64 if sdp.uses_double_precision() else np.float32

    pose = sdp.DynamicArrayReal(n)
    actor.get_articulated_pose(pose)
    target = np.array(pose, dtype=real)
    for j, v in MID.items():
        target[idx[j]] = v

    log = []
    t_hold, t_close, t_end = 2.0, 3.0, 4.5
    for k in range(int(t_end / DT)):
        t = k * DT
        g = 0.0 if t < t_hold else GRIP_CLOSED * min(1.0, (t - t_hold) / (t_close - t_hold))
        target[idx[DRIVE]] = DRIVE_GAIN * g
        obs = jsc.get_current_observations_from_mochi()
        obs.dt = DT
        tau = np.asarray(
            jsc.compute_output(obs, sdr.ControllerBasicJscPdTarget(target_pose=target)),
            dtype=np.float32,
        )
        actor.set_external_forces_on_dofs(dof_indices=all_dofs, force_values=tau)
        scene.step(DT)
        if k % 25 == 0:
            actor.get_articulated_pose(pose)
            q = np.array(pose, dtype=np.float64)
            log.append((t, q.copy(), target.copy()))
            if VERBOSE and k % 250 == 0:
                print(f"t={t:.2f} q={np.round(q, 3)} tau={np.round(tau, 2)}")

    def stats(t0, t1):
        rows = [(q, tg) for t, q, tg in log if t0 <= t < t1]
        arm = max(abs(q[idx[s]] - tg[idx[s]]) for q, tg in rows for s in SERVOS[:5])
        resid = max(
            abs(q[idx[j]] - m / DRIVE_GAIN * q[idx[DRIVE]])
            for q, _ in rows
            for j, m in COUPLING.items()
        )
        par = max(
            max(abs(q[idx["pinc_left_finger"]] + q[idx["pinc_left_arm"]]),
                abs(q[idx["pinc_right_finger"]] + q[idx["pinc_right_arm"]]))
            for q, _ in rows
        )  # fmt: skip
        grip = float(np.mean([q[idx[DRIVE]] / DRIVE_GAIN for q, _ in rows[-5:]]))
        return {"arm_err_rad": float(arm), "coupling_resid_rad": float(resid),
                "parallel_err_rad": float(par), "gripper_rad": grip}  # fmt: skip

    out = {
        "dofs": n,
        "hold": stats(1.0, t_hold),
        "closing": stats(t_hold, t_close),
        "closed": stats(t_close + 0.5, t_end),
    }
    out["gripper_closed_ok"] = abs(out["closed"]["gripper_rad"] - GRIP_CLOSED) < 0.05
    out["pass"] = out["gripper_closed_ok"] and all(
        s["coupling_resid_rad"] < 0.02 and s["parallel_err_rad"] < 0.03 and s["arm_err_rad"] < 0.05
        for s in (out["hold"], out["closed"])
    )
    sdr.destroy_bot(scene, bot)
    sdp.shutdown()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("urdf")
    ap.add_argument("--json", default=None, help="also write the result here")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    global VERBOSE
    VERBOSE = a.verbose
    res = run(a.urdf)
    print(json.dumps(res, indent=2))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
