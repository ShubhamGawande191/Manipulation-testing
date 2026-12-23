"""Apply a real camera's calibrated lens model to a Blender pinhole render.

python -I sensor.py <render.png> <intrinsics.yaml> <out.png> [margin] [labels.npz]

The render is pinhole with focal fy (from the intrinsics) and `margin` times the output size, its
principal point in the centre. For every output pixel we undo the calibrated distortion
(cv2.undistortPoints) and sample the render there, so the output has the same barrel distortion,
principal point and size as frames from the real camera. Only measured properties are applied;
noise, white balance and compression belong to the augmentation study, not here.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

src, intr, out = sys.argv[1], sys.argv[2], sys.argv[3]
margin = float(sys.argv[4]) if len(sys.argv) > 4 else 1.4
cal = yaml.safe_load(open(intr))
K = np.array(cal["camera_matrix"], dtype=np.float64)
dist = np.array(cal["dist_coeffs"], dtype=np.float64)
w, h = cal["image_size"]
img = cv2.imread(src)
H, W = img.shape[:2]
f_r = K[1, 1]  # render focal in pixels (square pixels)
cx_r, cy_r = W / 2, H / 2
u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
pts = np.stack([u.ravel(), v.ravel()], axis=1)[:, None, :]
norm = cv2.undistortPoints(pts, K, dist).reshape(h, w, 2)  # ideal normalized coordinates
map_x = (f_r * norm[..., 0] + cx_r).astype(np.float32)
map_y = (f_r * norm[..., 1] + cy_r).astype(np.float32)
outside = (map_x < 0) | (map_x > W - 1) | (map_y < 0) | (map_y > H - 1)
res = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
cv2.imwrite(out, res)
print(f"{out}: {w}x{h}, {100 * outside.mean():.2f}% of pixels outside the render margin")

# Use the same coordinates as RGB, but never average across a depth or object edge.
if len(sys.argv) > 5:
    with np.load(sys.argv[5]) as labels:
        if labels["depth_m"].shape != (H, W) or labels["object_id"].shape != (H, W):
            raise ValueError("Geometry and RGB dimensions differ")
        if abs(float(labels["focal_px"]) - f_r) > 0.1:
            raise ValueError("Geometry focal length differs from camera calibration")
        ix, iy = np.rint(map_x).astype(int), np.rint(map_y).astype(int)
        ix[outside] = iy[outside] = 0
        depth = labels["depth_m"][iy, ix]
        ids = labels["object_id"][iy, ix]
        depth[outside] = np.nan
        ids[outside] = 0
        np.savez_compressed(
            Path(out).with_suffix(".npz"),
            depth_m=depth,
            object_id=ids,
            names=labels["names"],
            camera=labels["camera"],
            K=K,
            dist=dist,
        )
