"""Check that paired long-tail / in-context scenes differ only in object class, and show them.

python -I pairs_report.py <batch_dir> <sheet.jpg>

Per pair: light, number of long-tail objects, how far each object's settled position differs
between the two versions, the target's visible fraction and the part hidden by the swapped
objects (overview camera), and mean image brightness. A pair is a fair test of "class" only if
positions and occlusion match closely; mismatches are flagged rather than silently used.
"""

import glob
import json
import math
import os
import sys

import cv2
import numpy as np

root, sheet = sys.argv[1], sys.argv[2]
rows, tiles = [], []
for lt_dir in sorted(glob.glob(os.path.join(root, "s*_longtail"))):
    ic_dir = lt_dir.replace("_longtail", "_incontext")
    a = json.load(open(os.path.join(lt_dir, "scene_meta.json")))
    b = json.load(open(os.path.join(ic_dir, "scene_meta.json")))
    shift = [
        math.dist(x["settled_xy"], y["settled_xy"]) for x, y in zip(a["longtail"], b["longtail"])
    ]
    va = a.get("target_visibility", {}).get("workspace_cam", {})
    vb = b.get("target_visibility", {}).get("workspace_cam", {})
    ims = [cv2.imread(os.path.join(d, "workspace.png")) for d in (lt_dir, ic_dir)]
    grey = [float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean()) for im in ims]
    seed = os.path.basename(lt_dir).split("_")[0]
    light = ("day", "evening", "night")[int(seed[1:]) % 3]  # as in batch.sh
    flag = []
    if shift and max(shift) > 0.03:
        flag.append(f"object moved {100 * max(shift):.0f} cm apart")
    if va and vb and abs(va["longtail"] - vb["longtail"]) > 0.10:
        flag.append("occlusion differs > 10 pts")
    rows.append(
        f"| {seed} | {light} | {len(a['longtail'])} | "
        + ", ".join(f"{m['class']}->{n['shown']}" for m, n in zip(a["longtail"], b["longtail"]))
        + f" | {100 * max(shift or [0]):.1f} | "
        + (f"{va['visible']:.2f} / {vb['visible']:.2f}" if va else "-")
        + " | "
        + (f"{va['longtail']:.2f} / {vb['longtail']:.2f}" if va else "-")
        + f" | {grey[0]:.0f} / {grey[1]:.0f} | {'; '.join(flag) or 'ok'} |"
    )
    small = [cv2.resize(im, (320, 240)) for im in ims]
    cv2.putText(small[0], f"{seed} long-tail", (6, 18), 0, 0.5, (0, 0, 255), 1)
    cv2.putText(small[1], f"{seed} in-context", (6, 18), 0, 0.5, (0, 160, 0), 1)
    tiles.append(np.hstack(small))
print(
    "| seed | light | n | swaps | max shift cm | target visible LT / IC "
    "| hidden by swapped LT / IC | grey LT / IC | check |"
)
print("|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
pairs_per_row = 2
blank = np.zeros_like(tiles[0])
grid = [
    np.hstack(
        tiles[i : i + pairs_per_row] + [blank] * (pairs_per_row - len(tiles[i : i + pairs_per_row]))
    )
    for i in range(0, len(tiles), pairs_per_row)
]
cv2.imwrite(sheet, np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 85])
