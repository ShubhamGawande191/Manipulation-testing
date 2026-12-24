"""One dot on a photo -> outline -> where the object is, how it lies, how tall. Simulation only.

Needs tracks/command-pick-place/bench.py (branch magical-tesla-daasr6, not merged yet)
on PYTHONPATH, transformers 4.57 and SAM2=<folder with facebook/sam2.1-hiera-tiny>. Results: issues/002.
    SET=fresh2 TURNS="(60,)" MUJOCO_GL=egl python dot_pose.py OUT START N sam
"""

import json
import os
import sys
import time

import cv2
import mujoco
import numpy as np
from bench import REACH, TABLE, Bench, Cfg
from scipy.optimize import minimize

from robot_manipulator.sim.model import JOINTS

OUT, START, N, SAM = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), len(sys.argv) > 4

BIG = 9000  # px: larger is table or arm, a 9 cm object fills about 6000
SET, TURNS = os.environ.get("SET", "dev"), eval(os.environ.get("TURNS", "()"))


def footprint(p):  # x y long short angle -> 4 corners
    x, y, a, b, t = p
    c, s = np.cos(t), np.sin(t)
    k = np.array([[a, b], [-a, b], [-a, -b], [a, -b]]) / 2
    return k @ np.array([[c, s], [-s, c]]) + [x, y]


class Cam:
    def __init__(s, B):
        c = B.m.camera("workspace_cam").id
        mujoco.mj_forward(B.m, B.d)
        s.o, s.R = B.d.cam_xpos[c].copy(), B.d.cam_xmat[c].reshape(3, 3).copy()
        s.f = 240 / np.tan(np.radians(B.m.cam_fovy[c]) / 2)

    def px(s, P):
        q = (P - s.o) @ s.R
        return np.c_[319.5 - s.f * q[:, 0] / q[:, 2], 239.5 + s.f * q[:, 1] / q[:, 2]]

    def plane(s, uv, z):
        d = np.c_[(uv[:, 0] - 319.5) / s.f, -(uv[:, 1] - 239.5) / s.f, -np.ones(len(uv))] @ s.R.T
        return (s.o + d * ((TABLE + z - s.o[2]) / d[:, 2])[:, None])[:, :2]


def miss(cam, mask, p, h):
    """1 - overlap of the drawn box (standing on the table) with the outline."""
    F = footprint(p)
    P = np.r_[np.c_[F, np.full(4, TABLE)], np.c_[F, np.full(4, TABLE + h)]]
    (x0, y0), im = mask
    k = 4
    hull = cv2.convexHull(((cam.px(P) - [x0, y0]) * k + k / 2 - 0.5).astype(np.float32))
    d = np.zeros_like(im)
    cv2.fillConvexPoly(d, np.round(hull).astype(np.int32), 1)
    i = np.count_nonzero(d & im)
    u = np.count_nonzero(d | im)
    return 1 - i / max(u, 1)


def crop(m):
    ys, xs = np.nonzero(m)
    x0, y0 = xs.min() - 12, ys.min() - 12
    c = m[max(y0, 0) : ys.max() + 13, max(x0, 0) : xs.max() + 13].astype(np.uint8)
    return (max(x0, 0), max(y0, 0)), np.kron(c, np.ones((4, 4), np.uint8))


def start(cam, m, h):
    ys, xs = np.nonzero(m)
    xy = cam.plane(np.c_[xs, ys].astype(float), h / 2)
    (x, y), (w, b), a = cv2.minAreaRect((1000 * xy).astype(np.float32))
    a = np.radians(a)
    if w < l:
        w, b, a = b, w, a + np.pi / 2
    return np.array([x / 1000, y / 1000, w / 1000, b / 1000, a])


def reg(a, b, h):
    return 40 * sum(
        max(0, lo - v) + max(0, v - hi)
        for v, lo, hi in ((a, 0.008, 0.13), (b, 0.008, 0.1), (h, 0.006, 0.1))
    )


def fit(cam, masks, h=None):
    """Fit one box to one photo (height given) or to several photos of the same box moved in between."""
    cs, best = [crop(m) for m in masks], None
    for h0 in [h] if h else [0.012, 0.024, 0.045]:
        s0 = [start(cam, m, h0) for m in masks]
        for turn in [0] if len(masks) == 1 else [0, np.pi / 2]:
            x0 = np.r_[s0[0], [h0], *[np.r_[s[:2], s[4] + turn] for s in s0[1:]]]

            def loss(v):
                H = h or v[5]
                L = miss(cam, cs[0], v[:5], H) + reg(v[2], v[3], H)
                for i, c in enumerate(cs[1:]):
                    q = v[6 + 3 * i : 9 + 3 * i]
                    L += miss(cam, c, np.r_[q[:2], v[2:4], q[2]], H)
                return L / len(cs)

            st = np.r_[
                0.004, 0.004, 0.006, 0.006, 0.2, 0.008, *[0.004, 0.004, 0.2] * (len(masks) - 1)
            ]
            for _ in range(2):
                sim = np.vstack([x0, x0 + np.diag(st)])
                r = minimize(
                    loss,
                    x0,
                    method="Nelder-Mead",
                    options=dict(initial_simplex=sim, maxiter=700, xatol=2e-5, fatol=1e-4),
                )
                x0 = r.x
            if best is None or r.fun < best.fun:
                best = r
    return best.x, best.x[5] if not h else h, best.fun


class Sam:
    def __init__(s):
        import torch
        from transformers import Sam2Model, Sam2Processor

        s.t = torch
        s.m = Sam2Model.from_pretrained(os.environ["SAM2"]).eval()
        s.p = Sam2Processor.from_pretrained(os.environ["SAM2"])

    def __call__(s, rgb, uv):
        t = time.time()
        i = s.p(
            images=rgb,
            input_points=[[[list(map(float, uv))]]],
            input_labels=[[[1]]],
            return_tensors="pt",
        )
        with s.t.no_grad():
            o = s.m(**i)
        M = s.p.post_process_masks(o.pred_masks, i["original_sizes"])[0][0].numpy()
        q = o.iou_scores[0, 0].numpy()
        return M, q, time.time() - t


def setup(B, s):
    B.reset(s)
    a = B.m.joint(JOINTS[0]).qposadr[0]
    B.d.qpos[a] = 1.9
    mujoco.mj_forward(B.m, B.d)


def shot(B, R):
    R.update_scene(B.d, camera="workspace_cam")
    return R.render().copy()


def truth(B):
    p = B.points(B.target)
    (x, y), wh, a = cv2.minAreaRect((1000 * p[:, :2]).astype(np.float32))
    return np.array([x, y]) / 1000, p[:, 2].max() - TABLE


def nudge(B, rng, turn):
    """Where a push leaves it: a few cm away and turned. The estimator is not told either number."""
    a = B.m.joint(B.target).qposadr[0]
    q = B.d.qpos[a : a + 7]
    t = turn * rng.choice([-1, 1])
    w = q[3:].copy()
    q[:2] = np.clip(q[:2] + rng.uniform(-0.03, 0.03, 2), REACH[0], REACH[1])
    mujoco.mju_mulQuat(q[3:], np.array([np.cos(t / 2), 0, 0, np.sin(t / 2)]), w)
    mujoco.mj_forward(B.m, B.d)


if __name__ == "__main__":
    B = Bench(Cfg(SET, yaw=True))
    cam = Cam(B)
    R = mujoco.Renderer(B.m, 480, 640)
    sam = Sam() if SAM else None
    rows = []
    for s in range(START, START + N):
        setup(B, s)
        rng = np.random.default_rng([s, 77])
        xy, h = truth(B)
        r = dict(seed=s, obj=B.target, h=h)
        m0 = B.mask()
        rgb = shot(B, R)
        ys, xs = np.nonzero(cv2.erode(m0.astype(np.uint8), np.ones((3, 3))))
        if len(xs) < 20:
            continue
        k = rng.integers(len(xs))
        uv = (int(xs[k]), int(ys[k]))
        masks = {"sim": m0}
        if sam:
            M, q, r["sam_s"] = sam(rgb, uv)
            masks["sam"] = M[q.argmax()]
            A = M.sum((1, 2))
            ok = [i for i in range(3) if 20 < A[i] < BIG]
            j = max(ok, key=lambda i: A[i]) if ok else q.argmax()
            masks["wide"] = M[j]
            r["iou_wide"] = float((M[j] & m0).sum() / (M[j] | m0).sum())
            ious = [(m & m0).sum() / (m | m0).sum() for m in M]
            r["iou"], r["iou_best"] = float(ious[q.argmax()]), float(max(ious))
            r["area"] = int(m0.sum())
            if s < START + 6:
                cv2.imwrite(
                    f"{OUT}.{s}.png",
                    np.hstack(
                        [
                            rgb,
                            cv2.circle(
                                np.where(masks["sam"][..., None], [0, 255, 0], rgb // 2)
                                .astype(np.uint8)
                                .copy(),
                                uv,
                                3,
                                (255, 0, 0),
                                -1,
                            ),
                        ]
                    )[:, :, ::-1],
                )

        def err(v, H):
            return [float(np.linalg.norm(v[:2] - xy) * 1e3), float((H - h) * 1e3)]

        r["dot"] = err(cam.plane(np.array([uv], float), 0)[0], 0)
        for n, m in masks.items():
            if m.sum() < 20 or m.sum() > 30000:
                r[n + "_bad"] = 1
                continue
            r[n + "_24"] = err(*fit(cam, [m], 0.024)[:2])
            r[n + "_true"] = err(*fit(cam, [m], h)[:2])
            r[n + "_one"] = err(*fit(cam, [m])[:2])
        for turn in TURNS:  # the nudge; error is of the final pose
            setup(B, s)
            nudge(B, np.random.default_rng([s, 78]), np.radians(turn))
            xy, h = truth(B)
            m1 = B.mask()
            if m1.sum() < 20:
                continue
            v, H, _ = fit(cam, [m0, m1])
            r[f"sim_two{turn}"] = err(v[6:8], H)
        rows.append(r)
        json.dump(rows, open(f"{OUT}.json", "w"))
