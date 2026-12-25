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

_sam, _last = None, (None, None, {})  # the photo itself, its embedding, answers per click


def sam_masks(rgb, uv):
    """SAM 2.1 tiny, one click: three outlines and its own score for each."""
    global _sam, _last
    if _last[0] is rgb and tuple(uv) in _last[2]:
        return _last[2][tuple(uv)]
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
        if _last[0] is not rgb:  # encoding takes 3 s, a click on the encoded photo 0.1 s
            _last = rgb, model.get_image_embeddings(x["pixel_values"]), {}
        o = model(
            image_embeddings=_last[1],
            input_points=x["input_points"],
            input_labels=x["input_labels"],
        )
    masks = proc.post_process_masks(o.pred_masks, x["original_sizes"])[0][0].numpy() > 0
    _last[2][tuple(uv)] = masks, o.iou_scores[0, 0].numpy()
    return _last[2][tuple(uv)]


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


def foreground(rgb, empty, area, thr=14):
    """What changed since the empty table; cast shadows count too."""
    a, b = (cv2.GaussianBlur(x, (3, 3), 0).astype(float) for x in (rgb, empty))
    gain = np.median((a[area] + 1) / (b[area] + 1), axis=0)  # the light may have drifted
    b = b * gain
    d = np.abs(a - b).max(-1) > thr
    d = cv2.morphologyEx((d & area).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(d)
    return np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 25])


def patches(fore, least=25):
    n, lab, st, _ = cv2.connectedComponentsWithStats(fore.astype(np.uint8))
    return [lab == i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= least]


def split(rgb, fore, target, tries=10):
    """The other things on the table, one outline each: click the middle of what is left, take
    SAM's answer, cross it off, repeat. Parts SAM cannot name stay in as plain patches."""
    grown = cv2.dilate(target.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    left, out, odd = fore & ~grown, [], np.zeros_like(fore)
    for _ in range(tries):
        left = (
            cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        )
        if np.count_nonzero(left) < 40:
            break
        x, y = deepest(left)
        masks, score = sam_masks(rgb, (x, y))
        good = None
        for i in np.argsort(-score):
            m = masks[i]
            a = np.count_nonzero(m)
            inside = np.count_nonzero(m & fore) > 0.6 * a
            if a >= 25 and m[y, x] and inside and np.count_nonzero(m & target) < 0.2 * a:
                good = m & ~target
                break
        if good is None:
            _, lab = cv2.connectedComponents(left.astype(np.uint8))
            good = lab == lab[y, x]
            odd |= good
        else:
            out.append(good & ~np.any(out, axis=0) if out else good)
        left &= ~(cv2.dilate(good.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    return [m for m in out if np.count_nonzero(m) >= 25] + patches(odd)


SHADOW = (0.42, 0.56)  # table brightness left in a shadow: room light / all light, one lamp here


def is_shadow(rgb, empty, area, m):
    """A shadow dims the table evenly, in every colour alike and by the lamp's fixed share. The
    band is this scene's; a real room has softer shadows and needs its own."""
    c = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    c = c if np.count_nonzero(c) > 8 else m
    q = (rgb[c].astype(float) + 1) / (empty[c].astype(float) + 1)
    q /= np.median((rgb[area].astype(float) + 1) / (empty[area].astype(float) + 1))
    dim, spread = np.median(q, axis=0), np.percentile(q.mean(1), [10, 90])
    return SHADOW[0] < dim.mean() < SHADOW[1] and np.ptp(dim) < 0.03 and np.ptp(spread) < 0.08


def same_order(new, old):
    """``new`` outlines in the order of the nearest ``old`` ones, so number 2 stays number 2."""
    mid = [np.argwhere(m).mean(0) for m in new]
    slots, free = [None] * len(old), set(range(len(new)))
    near = [(np.linalg.norm(p - q), i, j) for i, p in enumerate(mid) for j, q in enumerate(old)]
    for _, i, j in sorted(near):
        if i in free and slots[j] is None:
            slots[j] = i
            free.discard(i)
    order = [i for i in slots if i is not None] + sorted(free)
    return [new[i] for i in order], [mid[i] for i in order]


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
        self.costs = []  # how badly each candidate fits in `find_among`, best first
        self.order = []  # where the neighbours were in the last photo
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
            if self.seen is None:
                self.sure = colour, len(xs)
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

    def find_among(self, rgb, goal, gripped):
        """`find_again` for scenes in which the arm also moves the neighbours.

        Colour and size come from the first photo, the only one a person vouched for: updating
        them would make one wrong pick permanent. Where to expect it follows from what the arm just
        did: near its old place after a push or a lift of a neighbour; after a grip also at the
        goal, or, dropped, anywhere."""
        _, _, at, mask, last = self.seen
        colour, size = self.sure
        fore = foreground(rgb, self.empty, self.area)
        if np.count_nonzero(foreground(rgb, last, self.area) & mask) < 0.15 * np.count_nonzero(
            mask
        ):
            self.costs = []  # its old place has not changed
            return deepest(mask)
        found = []
        for m in split(rgb, fore, np.zeros_like(fore)):
            if is_shadow(rgb, self.empty, self.area, m):
                continue
            off = np.abs(np.median(rgb[m], axis=0) - colour).max() / 40
            mid = np.argwhere(m).mean(0)[::-1]
            far = np.linalg.norm(mid - at) / 40
            if gripped:
                far = min(far, np.linalg.norm(mid - goal) / 40, 2.0)
            found.append((abs(np.log(np.count_nonzero(m) / size)) + off + far, deepest(m)))
        found.sort()
        self.costs = [c for c, _ in found]
        return found[0][1] if found else None

    def outline(self, rgb, uv, how):
        """(target outline, everything that changed since the empty table).

        diff: the changed patch under the click. sam: the outline SAM scores highest. sam, sane:
        the best one that is not far bigger than the object can be, else the patch."""
        fore = foreground(rgb, self.empty, self.area)
        if how == "diff":
            return blob(fore, uv), fore
        masks, score = sam_masks(rgb, uv)
        if how == "sam, sane":  # a white thing on a white table: SAM's favourite is the table
            most = 2.5 * self.sure[1] if self.seen else 0.1 * np.count_nonzero(self.area)
            for i in np.argsort(-score):
                if np.count_nonzero(masks[i]) < most:
                    return masks[i], fore
            return blob(fore, uv), fore  # no sane answer: what changed there
        return masks[score.argmax()], fore

    def neighbours(self, rgb, fore, target, how):
        """The other things one by one. lump: connected patches. sam: split by SAM, no shadows."""
        if how == "lump":
            out = patches(fore & ~target)
        else:
            out = split(rgb, fore, target)
            out = [m for m in out if not is_shadow(rgb, self.empty, self.area, m)]
        out, self.order = same_order(out, self.order)
        return out

    def close(self):
        self.r.close()
