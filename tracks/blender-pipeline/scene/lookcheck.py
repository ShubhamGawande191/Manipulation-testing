"""Verifier: do the lighting looks actually differ from neutral?

Prints mean RGB, warm-cool balance (R-B), left-right brightness and mean |diff| vs neutral.
A look that changes the image by under ~3 grey levels is not a lighting change worth training on.
"""

import sys

import cv2
import numpy as np

d, seed = sys.argv[1], sys.argv[2]
looks = ["neutral", "warm_left", "cool_right", "strong_light"]
ims = {k: cv2.imread(f"{d}/seed{seed}_{k}.png").astype(np.float32) for k in looks}
for k in looks:
    b, g, r = ims[k].reshape(-1, 3).mean(0)
    w = ims[k].shape[1]
    lr = ims[k][:, : w // 2].mean() - ims[k][:, w // 2 :].mean()
    diff = np.abs(ims[k] - ims["neutral"]).mean()
    clip = 100 * (ims[k].max(axis=2) >= 250).mean()  # % near-white pixels (overexposure)
    print(
        f"seed{seed} {k:12s} RGB ({r:5.1f},{g:5.1f},{b:5.1f}) R-B {r - b:+5.1f} "
        f"L-R {lr:+5.1f} |diff| {diff:5.1f}"
    )
