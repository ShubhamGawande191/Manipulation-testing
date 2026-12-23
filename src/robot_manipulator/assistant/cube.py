"""Find one dark cube candidate in the central area of the fixed workspace camera."""

import cv2
import numpy as np


def locate(jpeg: bytes) -> list[int]:
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (480, 640):
        raise ValueError("Expected a 640 × 480 workspace frame.")
    _, _, stats, _ = cv2.connectedComponentsWithStats((gray < 80).astype(np.uint8))
    candidates = []
    for x, y, w, h, area in stats[1:]:
        if not (230 < x < 440 and 175 < y < 340 and 20 <= w <= 48):
            continue
        # The dark front face and shadow extend below the roughly square top.
        if not (w <= h <= 1.9 * w and area > 0.74 * w * h):
            continue
        top = gray[y : y + 3, x : x + w] < 80
        if top.sum() < 1.4 * w:
            continue
        candidates.append([int(x + np.nonzero(top)[1].mean() + 0.5), int(y + 0.44 * w)])
    if len(candidates) != 1:
        raise ValueError("Could not isolate one dark cube in the center. Select it manually.")
    return candidates[0]
