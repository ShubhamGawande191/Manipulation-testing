"""Paired evaluation of the rig grasp: scripted (as published), scripted that waits for the jaws,
and the PPO policies; with/without detection error, pitch caps, and shapes PPO never saw.

    python grasp_headroom.py --runs runs/rig_grasp --out <file.json> --n 200 --workers 10

CPU only, no hardware. Gates and predictions: BLOG-NOTES.md, 2026-12-24.
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

SEED = 10_000
ARMS = (
    # label, policy, objects, exact detection, pitch cap (deg)
    [
        ("seen", p, "seen", False, None)
        for p in ("scripted", "wait", "ppo_2M_s0", "ppo_tilt_ft1M_s0")
    ]
    + [
        (f"cap{c}", p, "seen", False, c)
        for c in (70, 60)
        for p in ("wait", "ppo_2M_s0", "ppo_tilt_ft1M_s0")
    ]
    + [("exact", p, "seen", True, None) for p in ("wait", "ppo_2M_s0", "ppo_tilt_ft1M_s0")]
    + [
        ("unseen", p, "unseen", False, None)
        for p in ("scripted", "wait", "ppo_2M_s0", "ppo_tilt_ft1M_s0")
    ]
    # added after the smoke run, before any result below was read
    + [("seen", "servo", "seen", False, None), ("exact", "servo", "seen", True, None)]
    + [("cap70", "servo", "seen", False, 70), ("cap60", "servo", "seen", False, 60)]
    + [("unseen", "servo", "unseen", False, None)]
)


def unseen_objects():
    from robot_manipulator.sim.rig import ObjSpec

    c = (0.2, 0.5, 0.3, 1)
    z = (0, 0, 0)
    return (
        ObjSpec("stick", (("box", (0.035, 0.006, 0.006), z),), 0.02, c),
        ObjSpec("slab", (("box", (0.025, 0.018, 0.006), z),), 0.03, c),
        ObjSpec("tower", (("box", (0.011, 0.011, 0.025), z),), 0.03, c),
        ObjSpec("egg", (("ellipsoid", (0.028, 0.019, 0.019), z),), 0.03, c),
        ObjSpec("bigbox", (("box", (0.03, 0.021, 0.02), z),), 0.05, c),
    )


class Wait:
    """Down, close until the measured jaw stops, then lift. Same actions and limits as PPO."""

    def __init__(self):
        self.q, self.n, self.lift = [], 0, False

    def __call__(self, env, obs):
        a = np.zeros(5)
        if not self.n and env.tip_cmd[2] > env.target[2] + 1e-4:
            a[2] = -1.0
            return a
        a[4] = 1.0
        self.n += 1
        self.q.append(float(obs[9]))  # measured gripper angle
        if self.n > 3 and abs(self.q[-1] - self.q[-2]) < 0.01:
            self.lift = True
        a[2] = float(self.lift)
        return a


class Servo:
    """The fair script: aim the pads (not the IK tip) at the object, cancel the arm's sag with the
    encoder feedback PPO also sees, settle, close until the jaw stops, lift. Tuned on 20000+."""

    def __init__(self):
        self.wait, self.k, self.trim, self.off = Wait(), 0, np.zeros(3), None

    def pads(self, env):
        """Pad midpoint minus IK tip (base frame) with the jaws nearly shut, from the arm model."""
        from robot_manipulator.sim.model import JOINTS, apply_joint_couplings

        m, q = env.ik.fk.m, env.cmd.copy()
        q[5], d = -0.4, mujoco.MjData(m)
        d.qpos[[m.joint(j).qposadr[0] for j in JOINTS]] = q
        apply_joint_couplings(m, d)
        mujoco.mj_kinematics(m, d)
        ends = []
        for b in (m.body("pinc_left_finger").id, m.body("pinc_right_finger").id):
            pts = []
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == b and m.geom_contype[g]:
                    e = m.geom_dataid[g]
                    v = m.mesh_vert[m.mesh_vertadr[e] : m.mesh_vertadr[e] + m.mesh_vertnum[e]]
                    pts.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
            pts = np.vstack(pts)
            ends.append(pts[pts[:, 2] < pts[:, 2].min() + 0.015].mean(0))
        return (ends[0] + ends[1]) / 2 - env.ik.fk.tip(q)

    def __call__(self, env, obs):
        if self.wait.n:
            return self.wait(env, obs)
        if self.off is None:
            self.off = self.pads(env)
            self.off[2] = 0.0
        self.k += 1
        tip = env.tip_cmd + obs[3:6]
        goal = env.target - self.off
        err = goal - tip
        near = np.abs(env.tip_cmd - goal - self.trim) < 0.004  # per axis: height waits for xy
        self.trim = np.where(near, np.clip(self.trim + 0.5 * err, -0.02, 0.02), self.trim)
        if near.all() and np.linalg.norm(err) < 0.003 or self.k > 28:
            return self.wait(env, obs)
        a = np.zeros(5)
        a[:3] = np.clip((goal + self.trim - env.tip_cmd) / 0.006, -1, 1)
        if np.linalg.norm(err[:2]) > 0.006 and tip[2] - goal[2] < 0.035:
            a[2] = max(a[2], 0.0)  # line up above the object before going down beside it
        return a


def chunk(job):
    import robot_manipulator.sim.rig as rig
    from robot_manipulator.sim.envs.rig_grasp import GraspDR, RigGraspEnv
    from robot_manipulator.sim.train_grasp import load_policy, scripted_action

    (label, policy, objs, exact, cap), seeds, runs = job
    chunk.seen = getattr(chunk, "seen", rig.OBJECTS)  # workers are reused: always set the objects
    rig.OBJECTS = unseen_objects() if objs == "unseen" else chunk.seen
    dr = GraspDR(det_noise=0.0, det_bias=0.0, yaw_noise_deg=0.0) if exact else GraspDR()
    env = RigGraspEnv(dr=dr, seed=SEED)
    env.max_pitch = None if cap is None else float(np.radians(cap))
    if policy.startswith("ppo"):
        model, norm = load_policy(Path(runs) / policy)
    rows = []
    for s in seeds:
        obs, info = env.reset(seed=s)
        wait, done, peak = Servo() if policy == "servo" else Wait(), False, 0.0
        while not done:
            if policy == "scripted":
                a = scripted_action(env)
            elif policy in ("wait", "servo"):
                a = wait(env, obs)
            else:
                a, _ = model.predict(norm(obs), deterministic=True)
            obs, _, term, trunc, inf = env.step(a)
            peak, done = max(peak, float(inf["lift"])), term or trunc
        empty = float(obs[9]) > env.q_empty - 0.1
        end = (
            "success" if inf["success"]
            else "unstable" if inf["unstable"]
            else "tray_moved" if inf["tray_moved"] > 0.01
            else "lifted_then_lost" if peak > 0.01
            else "closed_empty" if empty
            else "not_lifted"
        )  # fmt: skip
        rows.append(
            dict(seed=s, target=info["target"], end=end, k=env.k,
                 pitch=round(float(np.degrees(env.pl["pitch"]))))
        )  # fmt: skip
    return (label, policy), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/rig_grasp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--only", help="comma-separated policies")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    arms = [x for x in ARMS if not a.only or x[1] in a.only.split(",")]
    jobs = [
        (arm, list(range(a.seed + i, a.seed + min(i + 25, a.n))), a.runs)
        for arm, i in itertools.product(arms, range(0, a.n, 25))
    ]
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for key, rows in ex.map(chunk, jobs):
            res.setdefault("/".join(key), []).extend(rows)
    Path(a.out).write_text(json.dumps(res))
    report(res)


def report(res):
    from collections import Counter

    from robot_manipulator.eval.stats import fmt_rate, mcnemar_p

    ok = {k: np.array([r["end"] == "success" for r in v]) for k, v in res.items()}
    for k, v in res.items():
        per = {}
        for r in v:
            c = per.setdefault(r["target"], [0, 0])
            c[0] += r["end"] == "success"
            c[1] += 1
        ends = dict(Counter(r["end"] for r in v))
        print(f"{k:28s} {fmt_rate(int(ok[k].sum()), len(v))}  {ends}")
        print(" " * 28, {t: f"{a}/{b}" for t, (a, b) in sorted(per.items())})

    def pair(x, y):
        if x in ok and y in ok:
            b, c = int((ok[x] & ~ok[y]).sum()), int((~ok[x] & ok[y]).sum())
            same = sum(p["target"] == q["target"] for p, q in zip(res[x], res[y], strict=True))
            print(f"{x} vs {y}: {b} vs {c}, p = {mcnemar_p(b, c):.2g} (same target in {same})")

    P, T = "ppo_2M_s0", "ppo_tilt_ft1M_s0"
    print("\npaired: only first succeeded vs only second succeeded")
    for g in ("seen", "unseen"):
        pair(f"{g}/wait", f"{g}/scripted")
    for g in ("seen", "unseen", "cap70", "cap60", "exact"):
        pair(f"{g}/{P}", f"{g}/wait")
        pair(f"{g}/{T}", f"{g}/{P}")
        pair(f"{g}/{T}", f"{g}/wait")
        pair(f"{g}/servo", f"{g}/wait")
        pair(f"{g}/{P}", f"{g}/servo")
    for p in ("wait", "servo", P, T):
        pair(f"exact/{p}", f"seen/{p}")


if __name__ == "__main__":
    main()
