"""Do the rig grasp results survive rigid finger contacts? Same seeds, soft vs stiff, 1 ms step.

python contact_check.py --policies ppo_2M_s0 --runs runs/rig_grasp --out <file.json>
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import grasp_headroom as gh
import numpy as np


def chunk(job):
    import robot_manipulator.sim.envs.rig_grasp as rg

    stiff, policy, objs, seeds, runs = job
    depth = []

    class Env(rg.RigGraspEnv.__mro__[1] if hasattr(rg.RigGraspEnv, "checked") else rg.RigGraspEnv):
        checked = True

        def __init__(self, **k):
            super().__init__(**k, timestep=0.001)
            m = self.sim.model
            own = ("pinc_left_finger", "pinc_right_finger")
            self.fg = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in own]
            if stiff:
                m.geom_solref[self.fg, 0] = 0.002
                m.geom_solimp[self.fg, :3] = [0.95, 0.99, 0.0005]

        def reset(self, **k):
            depth.append(0.0)
            return super().reset(**k)

        def step(self, a):
            out = super().step(a)
            m, d = self.sim.model, self.be.data
            goal = m.body(self.target_name).id
            for i in range(d.ncon):
                g = d.contact[i].geom
                if goal in m.geom_bodyid[g] and set(g.tolist()) & set(self.fg):
                    depth[-1] = max(depth[-1], -1000 * float(d.contact[i].dist))
            return out

    rg.RigGraspEnv = Env
    _, rows = gh.chunk((("", policy, objs, False, None), seeds, runs))
    return f"{'stiff' if stiff else 'soft'}/{objs}/{policy}", [
        dict(r, pen=round(p, 1)) for r, p in zip(rows, depth, strict=True)
    ]


if __name__ == "__main__":
    from robot_manipulator.eval.stats import fmt_rate, mcnemar_p

    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", default="wait,servo")
    ap.add_argument("--runs", default="runs/rig_grasp")
    ap.add_argument("--objects", default="seen,unseen")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [
        (s, p, o, list(range(gh.SEED + i, gh.SEED + min(i + 20, a.n))), a.runs)
        for s, p, o, i in itertools.product(
            (False, True), a.policies.split(","), a.objects.split(","), range(0, a.n, 20)
        )
    ]
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for k, rows in ex.map(chunk, jobs):
            res.setdefault(k, []).extend(rows)
    with open(a.out, "w") as f:
        json.dump(res, f)
    ok = {k: np.array([r["end"] == "success" for r in v]) for k, v in res.items()}
    for k, v in res.items():
        pen = np.percentile([r["pen"] for r in v], [50, 95])
        bad = sum(r["end"] == "unstable" for r in v)
        print(
            f"{k:24s} {fmt_rate(int(ok[k].sum()), len(v))} sinks {pen.round(1)} mm, unstable {bad}"
        )
        o = k.replace("stiff", "soft")
        if o != k:
            b, c = int((ok[k] & ~ok[o]).sum()), int((~ok[k] & ok[o]).sum())
            print(f"{'':24s} stiff-only {b}, soft-only {c}, p = {mcnemar_p(b, c):.2g}")
        print(" " * 24, "HEX", f"{int(''.join('01'[x] for x in ok[k].astype(int)), 2):x}")
