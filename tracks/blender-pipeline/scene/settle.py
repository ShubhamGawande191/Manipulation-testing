"""Settle the objects of interest of a Blender scene in MuJoCo, minimal physics everywhere else.

uv run python -I settle.py <phys.json> <poses.json> [seconds]

phys.json comes from `kitchen_counter.py ... stage=export`: static parts (room, worktop, arm,
background props) as world-space vertex clouds, and the dynamic objects (workspace products,
long-tail objects) as vertex clouds around their centre with a density. Every geom collides as the
convex hull of its vertices: cheap, and stable enough to drop a sock onto a box or let a bottle
tip. Rolling friction (condim 6) stops fruit rolling like ideal spheres. Concave objects
(a bowl) are solid hulls; that only matters for objects of interest, which
can get a convex decomposition later if a task needs it.

Writes poses.json: {name: {"c0": [...], "pos": [...], "quat_wxyz": [...]}} for every dynamic
object, plus how far each moved, so the Blender pass can apply the settled poses.
"""

import json
import sys

import mujoco
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
secs = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
ph = json.load(open(src))


def fmt(a):
    return " ".join(f"{v:.5f}" for v in np.asarray(a).ravel())


assets, world = [], []
for i, s in enumerate(ph["static"]):
    assets.append(f'<mesh name="s{i}" vertex="{fmt(s["verts"])}"/>')
    world.append(f'<geom name="S:{s["name"]}" type="mesh" mesh="s{i}"/>')
for i, d in enumerate(ph["dynamic"]):
    assets.append(f'<mesh name="d{i}" vertex="{fmt(d["verts"])}" inertia="convex"/>')
    pos = np.array(d["c0"]) + [0, 0, 0.002]
    world.append(
        f'<body name="b{i}" pos="{fmt(pos)}"><freejoint/>'
        f'<geom name="D:{d["name"]}" type="mesh" mesh="d{i}" density="{d["density"]}"/></body>'
    )
xml = f"""<mujoco>
<option timestep="0.001" integrator="implicitfast"/>
<default><geom friction="0.9 0.01 0.003" condim="6" solref="0.004 1"/></default>
<asset>{"".join(assets)}</asset>
<worldbody>{"".join(world)}</worldbody>
</mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
pen = {}
for c in d.contact[: d.ncon]:
    if c.dist < -0.003:
        pair = tuple(sorted((m.geom(c.geom1).name, m.geom(c.geom2).name)))
        pen[pair] = min(pen.get(pair, 0), c.dist)
for (a, b), dist in sorted(pen.items()):
    print(f"WARN start penetration {a} <> {b}: {1000 * dist:.1f} mm")
start = d.xpos.copy()
for _ in range(int(secs / m.opt.timestep)):
    mujoco.mj_step(m, d)
out = {}
for i, dyn in enumerate(ph["dynamic"]):
    b = i + 1
    moved = float(np.linalg.norm(d.xpos[b] - start[b]))
    speed = float(np.linalg.norm(d.cvel[b][3:]))
    out[dyn["name"]] = {
        "c0": dyn["c0"],
        "pos": d.xpos[b].tolist(),
        "quat_wxyz": d.xquat[b].tolist(),
        "moved_m": round(moved, 4),
        "speed_end": round(speed, 4),
    }
    lo = d.xpos[b][2] + min(
        (d.xmat[b].reshape(3, 3) @ np.asarray(v))[2] for v in dyn["verts"]
    )  # lowest hull point now
    escaped = lo < -0.004 or not (-0.12 < d.xpos[b][0] < 0.55) or speed > 0.05
    if escaped:  # fell off, tunnelled or still moving: keep the pre-settle pose instead
        out[dyn["name"]].update(pos=list(dyn["c0"]), quat_wxyz=[1, 0, 0, 0], escaped=True)
    flag = "  <-- ESCAPED, kept start pose" if escaped else ("  <-- moved" if moved > 0.03 else "")
    print(f"{dyn['name']:28s} moved {100 * moved:5.1f} cm  v_end {speed:.3f}{flag}")
json.dump(out, open(dst, "w"), indent=1)
print(f"settled {len(out)} objects against {len(ph['static'])} static hulls in {secs} s")
