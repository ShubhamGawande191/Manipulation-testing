"""Overhead (workspace) camera geometry in the follower base frame.

Pixel <-> base-frame conversions using the calibrated intrinsics (``config/camera_intrinsics/
workspace.yaml``, 640x480) and the extrinsics from ``camcal-wrist solve`` (``config/extrinsics/
workspace.yaml``, MuJoCo camera convention: ``xyaxes`` = camera x (right) and y (up) axes in the
base frame, the camera looks along its -z). Points on a known horizontal plane (the table, the tray
floor) are located by intersecting the pixel ray with that plane.

Always grab at the calibrated resolution (640x480): a 1280x720 frame is a different crop.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
INTRINSICS = REPO / "config" / "camera_intrinsics" / "workspace.yaml"
EXTRINSICS = REPO / "config" / "extrinsics" / "workspace.yaml"


@dataclass
class WorkspaceCamera:
    K: np.ndarray  # 3x3
    dist: np.ndarray  # OpenCV distortion
    size: tuple[int, int]  # (w, h)
    pos: np.ndarray  # camera centre, base frame (m)
    R: np.ndarray  # columns = OpenCV camera axes (x right, y down, z forward) in the base frame

    @classmethod
    def from_config(cls, intrinsics: Path = INTRINSICS, extrinsics: Path = EXTRINSICS):
        ki = yaml.safe_load(Path(intrinsics).read_text())
        ke = yaml.safe_load(Path(extrinsics).read_text())
        xa, ya = np.array(ke["xyaxes"][:3], float), np.array(ke["xyaxes"][3:], float)
        xa /= np.linalg.norm(xa)
        ya -= xa * (xa @ ya)
        ya /= np.linalg.norm(ya)
        za = np.cross(xa, ya)  # MuJoCo camera +z points back, out of the lens
        R = np.column_stack([xa, -ya, -za])  # OpenCV: y down, z forward
        return cls(
            K=np.array(ki["camera_matrix"], float),
            dist=np.array(ki["dist_coeffs"], float),
            size=tuple(ki["image_size"]),
            pos=np.array(ke["pos"], float),
            R=R,
        )

    def ray(self, uv) -> np.ndarray:
        """Unit ray direction(s) in the base frame for pixel(s) ``uv`` (N x 2, distorted image)."""
        pts = np.asarray(uv, float).reshape(-1, 1, 2)
        n = cv2.undistortPoints(pts, self.K, self.dist).reshape(-1, 2)
        d = np.column_stack([n, np.ones(len(n))]) @ self.R.T
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def pixel_to_plane(self, uv, z: float) -> np.ndarray:
        """Base-frame points (N x 3) where the pixel rays meet the horizontal plane at height z."""
        d = self.ray(uv)
        t = (z - self.pos[2]) / d[:, 2]
        return self.pos + t[:, None] * d

    def project(self, pts) -> np.ndarray:
        """Base-frame points (N x 3) -> distorted pixels (N x 2)."""
        p = np.asarray(pts, float).reshape(-1, 3)
        rvec, _ = cv2.Rodrigues(self.R.T)
        tvec = -self.R.T @ self.pos
        uv, _ = cv2.projectPoints(p, rvec, tvec, self.K, self.dist)
        return uv.reshape(-1, 2)


def grab(path: str, size: tuple[int, int] = (640, 480), warmup: int = 15) -> np.ndarray:
    """One BGR frame at ``size`` (the calibrated resolution) after a few warm-up frames."""
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    frame = None
    try:
        for _ in range(warmup):
            ok, f = cap.read()
            if ok:
                frame = f
    finally:
        cap.release()
    if frame is None:
        raise RuntimeError(f"no frame from {path}")
    if (frame.shape[1], frame.shape[0]) != size:
        raise RuntimeError(f"camera gave {frame.shape[1]}x{frame.shape[0]}, wanted {size}")
    return frame
