"""Overhead-camera perception for the rig: objects in the tray, and the success signal.

Classical first (light tray, dark/coloured objects): a pixel belongs to an object when it differs
from the local tray colour (CIELAB, 61 px median background): clearly darker (dL) or a clearly
different colour (dC). The tray is not neutral under sunlight (HSV saturation median ~74), so global
brightness/saturation thresholds fail; local differences don't. Soft shadows stay above the dL cut.
Open-vocabulary segmentation (SAM3 / YOLO-E) can replace `object_mask` later without changing
the callers.

Success of a pick-and-drop: the object leaves the tray with the gripper and comes back through the
cylinder's slot. So the verifier compares tray snapshots taken with the arm parked out of view:
before the pick (N blobs), after the drop + return time (N blobs again, and the picked blob's spot
changed). Grasp success alone comes from the gripper aperture (`rig.arm`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from robot_manipulator.vision.workspace import WorkspaceCamera

REPO = Path(__file__).resolve().parents[3]
RIG = REPO / "config" / "rig.yaml"
MIN_AREA_PX = 120
BG_WIN = 61  # px, median window for the local tray colour (objects are ~25-45 px across)
DL_MAX = -35.0  # object if L* is this much below the local background (0..255 OpenCV scale)
DC_MIN = 15.0  # or if the a*b* colour distance to the background exceeds this
RIG_DIFF = 30.0  # CIELAB distance for a rig pixel to count as changed (`rig_changed`)
RIG_CHANGED_MAX = 0.05  # more than this fraction of rig pixels changed: the rig was moved
MAX_OBJECT_PX = 2500  # largest tray object seen is ~1600 px at 640x480


def load_rig(path: Path = RIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


@dataclass
class Blob:
    uv: np.ndarray  # centroid pixel
    xy: np.ndarray  # base-frame xy on the tray floor plane (+ grasp height offset)
    area: int
    angle_deg: float  # long axis direction in the base frame (deg, about z)
    size_m: tuple[float, float]  # long, short extent on the floor plane (m)


def tray_polygon(cam: WorkspaceCamera, rig: dict, inset: float = -0.012) -> np.ndarray:
    """Tray floor outline in pixels, shrunk by ``inset`` (m); negative takes in the lower sloped
    walls, where objects come to rest against them."""
    (x0, x1), (y0, y1), z = rig["tray"]["x"], rig["tray"]["y"], rig["tray"]["floor_z"]
    c = [
        [x0 + inset, y0 + inset, z],
        [x1 - inset, y0 + inset, z],
        [x1 - inset, y1 - inset, z],
        [x0 + inset, y1 - inset, z],
    ]
    return cam.project(c).astype(np.int32)


def object_mask(bgr: np.ndarray, roi: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    bg = np.dstack([cv2.medianBlur(lab[..., i], BG_WIN) for i in range(3)]).astype(float)
    d = lab.astype(float) - bg
    inside = np.zeros(lab.shape[:2], np.uint8)
    cv2.fillPoly(inside, [roi], 1)
    m = ((d[..., 0] < DL_MAX) | (np.hypot(d[..., 1], d[..., 2]) > DC_MIN)) & (inside > 0)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def find_objects(bgr: np.ndarray, cam: WorkspaceCamera, rig: dict, grasp_dz: float = 0.015):
    """Blobs in the tray, largest first. ``grasp_dz``: height above the floor used to place the
    centroid ray (objects are 2-6 cm tall; their visible top is above the floor)."""
    roi = tray_polygon(cam, rig)
    m = object_mask(bgr, roi)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    z = rig["tray"]["floor_z"] + grasp_dz
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < MIN_AREA_PX:
            continue
        ys, xs = np.nonzero(lab == i)
        pts = cam.pixel_to_plane(np.column_stack([xs, ys])[:: max(1, len(xs) // 400)], z)
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts[:, :2].astype(np.float32) * 1000)
        long_, short = max(w, h) / 1000, min(w, h) / 1000
        if w < h:
            ang += 90.0
        area = int(stats[i, cv2.CC_STAT_AREA])
        xy = np.array([cx, cy]) / 1000
        out.append(Blob(uv=cent[i], xy=xy, area=area, angle_deg=float(ang), size_m=(long_, short)))
    return sorted(out, key=lambda b: -b.area), m


def draw(bgr: np.ndarray, blobs, cam: WorkspaceCamera, rig: dict) -> np.ndarray:
    img = bgr.copy()
    cv2.polylines(img, [tray_polygon(cam, rig)], True, (0, 200, 0), 1)
    for k, b in enumerate(blobs):
        u, v = map(int, b.uv)
        cv2.circle(img, (u, v), 4, (0, 0, 255), -1)
        cv2.putText(
            img,
            f"{k}:{100 * b.xy[0]:.1f},{100 * b.xy[1]:.1f}",
            (u + 5, v - 5),
            cv2.FONT_HERSHEY_PLAIN,
            0.8,
            (0, 0, 255),
            1,
        )
    return img


def rig_mask(cam: WorkspaceCamera, rig: dict, shape: tuple[int, int]) -> np.ndarray:
    """Pixels of the fixed rig: the tray walls and rim (the floor band where objects move is
    excluded) and the cylinder. If these change between snapshots the rig itself was moved."""
    outer = tray_polygon(cam, rig, inset=-0.035)
    inner = tray_polygon(cam, rig, inset=0.01)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [outer], 1)
    cv2.fillPoly(m, [inner], 0)
    c = rig["cylinder"]
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rim = np.column_stack(
        [
            c["rim_center_xy"][0] + c["radius"] * np.cos(ang),
            c["rim_center_xy"][1] + c["radius"] * np.sin(ang),
            np.full_like(ang, c["rim_z"]),
        ]
    )
    cv2.fillPoly(m, [cv2.convexHull(cam.project(rim).astype(np.int32))], 1)
    return m


def _object_sized(mask: np.ndarray) -> np.ndarray:
    """Keep only object-sized components (the rig's own changes are bigger than any object)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.r_[False, stats[1:, cv2.CC_STAT_AREA] <= MAX_OBJECT_PX]
    return keep[lab].astype(np.uint8)


def rig_changed(before: np.ndarray, after: np.ndarray, cam: WorkspaceCamera, rig: dict) -> float:
    """Fraction of rig pixels (``rig_mask``) whose colour changed clearly between two frames.

    Global brightness drift (sun) is removed first, estimated from the pixels *outside* the rig
    (estimated over the rig itself, a mostly-changed rig would cancel its own change). Objects
    against the walls (object-sized blobs in either frame, dilated) are left out: they move
    legitimately."""
    roi = tray_polygon(cam, rig)
    objs = _object_sized(object_mask(before, roi)) | _object_sized(object_mask(after, roi))
    objs = cv2.dilate(objs, np.ones((25, 25), np.uint8))
    rig_px = rig_mask(cam, rig, before.shape[:2]) > 0
    m = rig_px & (objs == 0)
    a = cv2.cvtColor(before, cv2.COLOR_BGR2LAB).astype(float)
    b = cv2.cvtColor(after, cv2.COLOR_BGR2LAB).astype(float)
    b[..., 0] += np.median(a[..., 0][~rig_px]) - np.median(b[..., 0][~rig_px])
    d = np.linalg.norm(a - b, axis=-1)
    return float(np.mean(d[m] > RIG_DIFF))
