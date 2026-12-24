"""What the browser panel's simulated transfer does over the table, and what one click costs.

    MUJOCO_GL=egl uv run python tracks/command-pick-place/panel_probe.py

1. `assistant.twin.run` on random marker pairs in the physical planner's reach box: how often it has
   a plan, lifts and places its 24 mm cube. The cube starts exactly at marker 1, so this measures
   planning and grasping with perfect knowledge, not localisation.
2. Geometry only: the panel intersects the click ray with the table. A click on the top centre of an
   object of height h therefore lands off its true centre. Reports that offset.
"""

import numpy as np

from robot_manipulator.assistant.twin import run, setup
from robot_manipulator.eval.stats import fmt_rate


def main(n=200):
    _, _, cam = setup()
    floor = setup()[0].geom("floor").pos[2]
    rng = np.random.default_rng(0)
    no_plan = lifted = placed = 0
    err = []
    for _ in range(n):
        while True:
            xy = rng.uniform([0.16, -0.14], [0.29, 0.14], (2, 2))
            if np.linalg.norm(xy[0] - xy[1]) >= 0.06:
                break
        px = cam.project(np.c_[xy, [floor, floor]])
        try:
            r = run({"workspace_px": px.tolist()})
        except ValueError:
            no_plan += 1
            continue
        lifted += r["lifted"]
        placed += r["placed"]
        if r["lifted"]:
            err.append(r["error_mm"])
    print(f"no plan  {fmt_rate(no_plan, n)}\nlifted   {fmt_rate(lifted, n)}")
    print(f"placed   {fmt_rate(placed, n)}\nplace error of lifted cubes, mm:")
    print(f"  median {np.median(err):.0f}, p90 {np.percentile(err, 90):.0f}, max {max(err):.0f}")

    g = np.stack(np.meshgrid([0.16, 0.225, 0.29], [-0.14, 0.0, 0.14]), -1).reshape(-1, 2)
    for h in (0.012, 0.024, 0.05, 0.10):
        top = cam.project(np.c_[g, np.full(len(g), floor + h)])
        off = 1000 * np.linalg.norm(cam.pixel_to_plane(top, floor)[:, :2] - g, axis=1)
        print(f"click on the top of a {1000 * h:.0f} mm object: {off.min():.0f}-{off.max():.0f} mm")


if __name__ == "__main__":
    main()
