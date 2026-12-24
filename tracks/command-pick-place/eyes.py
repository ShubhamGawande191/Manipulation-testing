"""Outlines from pixels: one click, one photo, and one photo of the empty table. Simulation only.

`Eyes` paints the scene (random colours, light direction, drift, noise), takes the photos
and returns the target's outline and everything else on the table. SAM needs transformers 4.57 and
SAM2=<folder with facebook/sam2.1-hiera-tiny>; SAM_PKGS=<folder> if transformers is installed apart.
"""

import os
import sys

import cv2
import mujoco
import numpy as np

BIG = 9000  # px: larger is table or arm, a 9 cm object fills about 6000
_sam, _last = None, (None, None)


def sam_masks(rgb, uv):
    """SAM 2.1 tiny, one click: three outlines and its own score for each."""
    global _sam, _last
    key = (id(rgb), *uv)
    if _last[0] == key:
        return _last[1]
    import torch

    if _sam is None:
        torch.set_num_threads(1)
        if os.environ.get("SAM_PKGS"):
            sys.path.insert(0, os.environ["SAM_PKGS"])  # leave numpy out of that folder
        from transformers import Sam2Model, Sam2Processor

        where = os.environ["SAM2"]
        _sam = Sam2Model.from_pretrained(where).eval(), Sam2Processor.from_pretrained(where)
    model, proc = _sam
    x = proc(images=rgb, input_points=[[[[float(v) for v in uv]]]], input_labels=[[[1]]],
             return_tensors="pt")  # fmt: skip
    with torch.no_grad():
        o = model(**x)
    masks = proc.post_process_masks(o.pred_masks, x["original_sizes"])[0][0].numpy() > 0
    _last = key, (masks, o.iou_scores[0, 0].numpy())
    return _last[1]


def iou(a, b):
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


def blob(fore, uv):
    """The connected patch of ``fore`` under the click (or within 6 px of it)."""
    _, lab = cv2.connectedComponents(fore.astype(np.uint8))
    ys, xs = np.nonzero(fore)
    if not len(xs):
        return np.zeros_like(fore)
    d = np.hypot(xs - uv[0], ys - uv[1])
    i = d.argmin()
    return lab == lab[ys[i], xs[i]] if d[i] <= 6 else np.zeros_like(fore)


def deepest(mask):
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    y, x = np.unravel_index(d.argmax(), d.shape)
    return int(x), int(y)


def whole(mask, fore):
    """Could this be one object: right size, one piece, few dents, not bare table?"""
    size = np.count_nonzero(mask)
    if not 20 < size < BIG or np.count_nonzero(mask & fore) < 0.5 * size:
        return False
    _, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    edge, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.contourArea(cv2.convexHull(np.vstack(edge)))
    return st[1:, cv2.CC_STAT_AREA].max() > 0.95 * size and size > 0.85 * hull


def foreground(rgb, empty, area, thr=14):
    """What changed since the empty table; cast shadows count too."""
    a, b = (cv2.GaussianBlur(x, (3, 3), 0).astype(float) for x in (rgb, empty))
    gain = np.median((a[area] + 1) / (b[area] + 1), axis=0)  # the light may have drifted
    b = b * gain
    d = np.abs(a - b).max(-1) > thr
    d = cv2.morphologyEx((d & area).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(d)
    return np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 25])


class Eyes:
    def __init__(self, bench, seed):
        self.b, m = bench, bench.m
        rng = self.rng = np.random.default_rng([seed, 5])
        for n in bench.active:
            if rng.random() < 0.5:  # half coloured, half white to black
                c = cv2.cvtColor(
                    np.uint8([[[rng.integers(180), rng.integers(90, 256), rng.integers(70, 256)]]]),
                    cv2.COLOR_HSV2RGB,
                )[0, 0]
                c = c / 255
            else:
                c = np.full(3, rng.uniform(0.08, 0.95))
            m.geom_rgba[bench.geoms[n], :3] = c
        tilt, a = rng.uniform(0, 0.6), rng.uniform(-np.pi, np.pi)
        m.light_dir[:] = [np.sin(tilt) * np.cos(a), np.sin(tilt) * np.sin(a), -np.cos(tilt)]
        # exposure: a white table reads about 0.85-0.95; the scene's own lights clip it to white
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = 0.25, 0.2
        m.light_diffuse[:] = 0.45
        self.r = mujoco.Renderer(m, 480, 640)
        ys, xs = np.mgrid[:480, :640]
        o, ray = bench.cam_rays(np.c_[xs.ravel(), ys.ravel()].astype(float))
        from bench import TABLE

        p = o + ray * ((TABLE - o[2]) / ray[:, 2])[:, None]
        ok = (p[:, 0] > 0.10) & (p[:, 0] < 0.38) & (np.abs(p[:, 1]) < 0.22) & (ray[:, 2] < 0)
        self.area = ok.reshape(480, 640)
        self.empty = self.shot(parked=True)
        self.seen = None  # colour, size and place of the target when last seen

    def shot(self, parked=False):
        b = self.b
        d = b.see_scene(parked)
        self.r.update_scene(d, camera="workspace_cam")
        x = self.r.render().astype(float) * self.rng.uniform(0.94, 1.06)
        return np.clip(x + self.rng.normal(0, 3, x.shape), 0, 255).astype(np.uint8)

    def click(self, mask):
        """The person's click: a random pixel of the object, not on its very edge."""
        inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(inner if inner.any() else mask)
        k = self.rng.integers(len(xs))
        return int(xs[k]), int(ys[k])

    def remember(self, rgb, mask, uv):
        self.first = rgb if self.seen is None else self.first
        ys, xs = np.nonzero(mask)
        if len(xs):
            colour = np.median(rgb[mask], axis=0)
            self.seen = colour, len(xs), np.array([xs.mean(), ys.mean()]), mask, rgb

    def find_again(self, rgb, goal):
        """A pixel on the object after an attempt, or None. ``goal``: its destination, in pixels.

        By what must be true, not by looks: the destination was free in the first photo, so
        something new there is the object. If its old place has not changed, it is still there.
        Otherwise it is among the things that changed; colour and size only choose between those."""
        colour, size, at, mask, last = self.seen
        fore = foreground(rgb, self.empty, self.area)
        ys, xs = np.mgrid[:480, :640]
        round_goal = np.hypot(xs - goal[0], ys - goal[1]) < max(12, 0.6 * np.sqrt(size))
        new = foreground(rgb, self.first, self.area)
        if np.count_nonzero(new & round_goal) > 0.3 * size:
            return deepest(new & round_goal)
        moved = foreground(rgb, last, self.area)
        if np.count_nonzero(moved & mask) < 0.15 * size:
            return deepest(mask)
        n, lab, st, mid = cv2.connectedComponentsWithStats((fore & moved).astype(np.uint8))
        best = None
        for i in range(1, n):
            a = st[i, cv2.CC_STAT_AREA]
            if a < 0.2 * size:
                continue
            off = np.abs(np.median(rgb[lab == i], axis=0) - colour).max()
            cost = abs(np.log(a / size)) + np.linalg.norm(mid[i] - at) / 100 + off / 40
            if best is None or cost < best[0]:
                best = cost, i
        return deepest(lab == best[1]) if best else None

    def outline(self, rgb, uv, how):
        """(target outline, everything that changed since the empty table).

        diff: the changed patch under the click. sam: the outline SAM scores highest. sam-pick:
        the widest of its three that is one solid piece and not bare table; SAM's own favourite
        is often only the top face."""
        fore = foreground(rgb, self.empty, self.area)
        if how == "diff":
            return blob(fore, uv), fore
        masks, score = sam_masks(rgb, uv)
        ok = [k for k in range(3) if whole(masks[k], fore)] if how == "sam-pick" else []
        k = max(ok, key=lambda k: masks[k].sum()) if ok else score.argmax()
        return masks[k], fore

    def close(self):
        self.r.close()
