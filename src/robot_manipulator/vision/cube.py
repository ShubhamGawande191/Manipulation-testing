"""Find the black cube on the open table in one workspace-camera frame: position and yaw.

A dark blob is not enough: the camera looks at the cube at an angle, so the blob's centre is off by
several millimetres and its outline says little about yaw. The known cube is therefore projected
through the calibrated camera (lens distortion included) and moved until its outline covers the
blob. The remaining overlap is the confidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize

from robot_manipulator.vision.workspace import WorkspaceCamera

SEARCH_X, SEARCH_Y = (0.14, 0.31), (-0.16, 0.16)  # m, a little beyond the work area
MIN_IOU = 0.75
SCALE = 4  # sub-pixel outline drawing


@dataclass
class CubeFix:
    xy: np.ndarray  # centre, base frame (m)
    yaw: float  # rad, in [-pi/4, pi/4)
    iou: float  # overlap of the projected cube with the dark blob
    outline: np.ndarray  # projected silhouette (px)


def corners(xy, yaw: float, side: float, table_z: float) -> np.ndarray:
    c, s, h = np.cos(yaw), np.sin(yaw), side / 2
    b = np.array([[i, j] for i in (-h, h) for j in (-h, h)]) @ np.array([[c, s], [-s, c]])
    return np.vstack([np.c_[b + xy, np.full(4, z)] for z in (table_z, table_z + side)])


def find_cubes(
    bgr: np.ndarray,
    cam: WorkspaceCamera,
    side: float,
    table_z: float,
    dark: float = 0.45,
    grow: float = 0.0,
) -> list[CubeFix]:
    """All cube-sized dark blobs in the work area that the cube model explains, best first."""
    lum = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(float)
    xs = np.linspace(SEARCH_X[0] - grow, SEARCH_X[1] + grow, 9)  # grow: m around the work area
    ys = np.linspace(SEARCH_Y[0] - grow, SEARCH_Y[1] + grow, 9)
    grid = [[x, y, table_z] for x in xs for y in ys]
    area = np.zeros(lum.shape, np.uint8)
    cv2.fillConvexPoly(area, cv2.convexHull(cam.project(grid).astype(np.int32)), 1)
    # dark relative to the table around it, so a dim room or a soft shadow does not count
    table = cv2.medianBlur(cv2.resize(lum, None, fx=0.25, fy=0.25).astype(np.uint8), 41)
    table = cv2.resize(table, lum.shape[::-1]).astype(float)
    mask = ((lum < dark * np.maximum(table, 40)) & (area > 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    fixes = []
    for i in range(1, n):
        xy0 = cam.pixel_to_plane([centres[i]], table_z + side / 2)[0, :2]
        full = cv2.contourArea(_hull(cam, xy0, 0.0, side, table_z))
        if not 0.5 * full < stats[i, 4] < 2.0 * full:
            continue
        x, y, w, h = stats[i, :4]
        x0, y0 = x - 12, y - 12
        size = ((w + 24) * SCALE, (h + 24) * SCALE)
        pad = cv2.copyMakeBorder((labels == i).astype(np.uint8), 12, 12, 12, 12, 0)
        blob = cv2.resize(pad[y : y + h + 24, x : x + w + 24], size, interpolation=cv2.INTER_LINEAR)
        blob = blob > 0

        def miss(p, blob=blob, off=(x0, y0), size=size, xy0=xy0):
            hull = _hull(cam, xy0 + p[:2] / 1000, p[2] / 10, side, table_z)
            im = np.zeros(size[::-1], np.uint8)
            cv2.fillConvexPoly(im, np.round((hull - off + 0.5) * SCALE).astype(np.int32), 1)
            both = np.count_nonzero(blob & (im > 0))
            return 1 - both / max(np.count_nonzero(blob) + im.sum() - both, 1)

        best = None
        for yaw in np.radians([-34, -11, 11, 34]):
            start = np.array([0.0, 0.0, 10 * yaw])
            simplex = start + np.vstack([np.zeros(3), np.diag([4.0, 4.0, 2.0])])
            r = minimize(
                miss, start, method="Nelder-Mead",
                options=dict(initial_simplex=simplex, xatol=0.1, fatol=1e-3, maxiter=80),
            )  # fmt: skip
            if best is None or r.fun < best.fun:
                best = r
        yaw = float((best.x[2] / 10 + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        xy = xy0 + best.x[:2] / 1000
        if 1 - best.fun >= MIN_IOU:
            fixes.append(CubeFix(xy, yaw, 1 - best.fun, _hull(cam, xy, yaw, side, table_z)))
    return sorted(fixes, key=lambda f: -f.iou)


def _hull(cam, xy, yaw, side, table_z) -> np.ndarray:
    pts = cam.project(corners(xy, yaw, side, table_z)).astype(np.float32)
    return cv2.convexHull(pts)[:, 0]
