"""Check calibrated paired kitchen outputs and write a preview. Run with ordinary Python."""

import sys
from pathlib import Path

import cv2
import numpy as np


def check(first, second, output):
    rgb = [cv2.imread(str(path)) for path in (first, second)]
    with np.load(first.with_suffix(".npz")) as a, np.load(second.with_suffix(".npz")) as b:
        for field in ("names", "object_id", "camera", "K", "dist"):
            np.testing.assert_array_equal(a[field], b[field])
        z = a["depth_m"]
        ids = a["object_id"]
        names = a["names"]
        np.testing.assert_allclose(z, b["depth_m"], rtol=0, atol=1e-6, equal_nan=True)
    if any(im is None or im.shape[:2] != ids.shape for im in rgb) or np.array_equal(*rgb):
        raise ValueError("Expected two distinct RGB frames matching the labels")
    valid = ids != 0
    if not valid.any() or not np.array_equal(valid, np.isfinite(z)) or np.any(z[valid] <= 0):
        raise ValueError("Missing or invalid depth")
    arm = np.isin(ids, [i for i, n in enumerate(names) if n.startswith("g") and n[1:].isdigit()])
    if not arm.any() or not np.any(names[ids] == "worktop"):
        raise ValueError("Expected the arm and counter in the workspace view")
    lo, hi = np.percentile(z[valid], [1, 99])
    scaled = np.clip((hi - np.nan_to_num(z)) / (hi - lo), 0, 1)
    color = cv2.applyColorMap((255 * scaled).astype("uint8"), cv2.COLORMAP_INFERNO)
    color[~valid] = 0
    palette = np.random.default_rng(42).integers(55, 225, (len(names), 3), dtype=np.uint8)
    palette[0] = 0
    mask = palette[ids]
    mask[arm] = (255, 240, 40)

    def tile(im, label):
        frame = cv2.copyMakeBorder(im, 44, 0, 0, 0, cv2.BORDER_CONSTANT, value=(32, 26, 22))
        cv2.putText(
            frame, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 1, cv2.LINE_AA
        )
        return frame

    sheet = np.vstack(
        [
            np.hstack(
                [tile(rgb[0], "Window slats"), tile(rgb[1], "Warm lamp and surface residue")]
            ),
            np.hstack(
                [
                    tile(color, f"Optical depth    bright {lo:.2f} m  /  dark {hi:.2f} m"),
                    tile(mask, "Object IDs    SO-101 links grouped in cyan"),
                ]
            ),
        ]
    )
    if not cv2.imwrite(str(output), sheet):
        raise OSError(output)
    print(
        f"{len(np.unique(ids[valid]))} visible objects, {arm.sum()} arm pixels, {valid.sum()} hits"
    )


if __name__ == "__main__":
    check(*(Path(p) for p in sys.argv[1:]))
