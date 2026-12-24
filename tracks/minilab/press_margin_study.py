"""Issue 001: does re-aiming, a shallower press, knowing the keyboard pose or a narrower tip keep
the finger off the neighbouring keys?

uv run python tracks/minilab/press_margin_study.py out.json [variant ...]     (default: all)
"""

import json
import os
import sys
import tempfile
from math import comb
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from robot_manipulator.sim import minilab as ml
from robot_manipulator.sim.minilab_melody import MelodyParams, MelodyPlayer, load_song
from robot_manipulator.sim.minilab_press import make_backend, perturb_pose
from robot_manipulator.sim.model import load_model

POSES = 10
TIP_LENGTH, TIP_RADIUS = 0.012, 0.004  # m past the fingers; half the width
# aim: shift towards the high notes, m; over: commanded depth past bottom-out, m;
# registered: plan with the true keyboard pose; tip: add the slide-on tip
VARIANTS = {
    "baseline": dict(aim=0.0, over=0.004),
    "aim+1": dict(aim=0.001, over=0.004),
    "aim+2": dict(aim=0.002, over=0.004),
    "press2": dict(aim=0.0, over=0.002),
    "aim+1 press2": dict(aim=0.001, over=0.002),
    "registered aim+1": dict(aim=0.001, over=0.004, registered=True),
    "registered aim+1 press2": dict(aim=0.001, over=0.002, registered=True),
    "tip8": dict(aim=0.0, over=0.004, tip=True),
}


def load_with_tip(cfg: dict | None):
    """The scene with a round tip on the centreline of the closed fingers (their lowest point is
    x 0.1241 in the pinc_base frame)."""
    arm = (ml.ASSET_DIR / "so101_pinc.xml").read_text()
    anchor = '<body name="pinc_coupler"'
    end = 0.1241 + TIP_LENGTH - TIP_RADIUS
    geom = (
        f'<geom name="slide_on_tip" type="capsule" class="collision_gripper_mesh" '
        f'fromto="0.118 0 0 {end} 0 0" size="{TIP_RADIUS}"/>'
    )
    if arm.count(anchor) != 1:
        raise ValueError("so101_pinc.xml changed: cannot place the tip")
    paths = []
    try:
        for text in (arm.replace(anchor, geom + anchor), ml.scene_xml(cfg or ml.load_config())):
            fd, name = tempfile.mkstemp(prefix="_minilab_", suffix=".xml", dir=ml.ASSET_DIR)
            os.close(fd)
            paths.append(Path(name))
            if len(paths) == 2:
                if "so101_pinc.xml" not in text:
                    raise ValueError("the scene no longer includes so101_pinc.xml")
                text = text.replace("so101_pinc.xml", paths[0].name)
            paths[-1].write_text(text)
        return load_model(paths[1].name)
    finally:
        for path in paths:
            path.unlink(missing_ok=True)


def push(player: MelodyPlayer, cfg: dict) -> dict[str, float]:
    """Deepest push of an unplayed key, as a fraction of its trigger, split by the side of the
    note being played it is on."""
    model = ml.load_scene(cfg)
    keys = ml.keys(cfg)
    adr = [int(model.jnt_qposadr[model.joint(k.joint).id]) for k in keys]
    on = np.array([cfg["keys"]["on_frac"] * k.travel for k in keys])
    note = np.array([k.note for k in keys])
    pp = player.pp
    windows = [  # as in sim/minilab_audit.py
        (o - player.leads[i] - 0.02, o + d * pp.gate + pp.rise_s + 0.15, n)
        for i, (o, d, n) in enumerate(
            zip(player.onsets, player.durs, player.song.notes, strict=True)
        )
    ]
    worst = {"below": 0.0, "above": 0.0}

    def hook(_, d):
        now = [n for a, b, n in windows if a <= d.time <= b]
        if not now:
            return
        frac = np.where(np.isin(note, now), 0.0, d.qpos[adr] / on)
        worst["below"] = max(worst["below"], float(frac[note < min(now)].max(initial=0)))
        worst["above"] = max(worst["above"], float(frac[note > max(now)].max(initial=0)))

    _, q, _ = player.joint_trajectory()
    backend = make_backend(model, pp.hz, player.twin)
    backend.reset(q[0])
    backend.substep_hook = hook
    for row in q:
        backend.command(row)
    backend.close()
    return worst


def run(job) -> dict:
    variant, pose = job
    v = VARIANTS[variant]
    cfg = ml.load_config()
    rng = np.random.default_rng(0)
    true = cfg
    for _ in range(pose):  # pose 0 is the nominal keyboard
        true = perturb_pose(cfg, rng, 2.0, 1.0)
    plan = true if v.get("registered") else cfg
    p = MelodyPlayer(plan, load_song("jingle_bells"), 60.0, MelodyParams(overpress_m=v["over"]))
    p.shifts[:] = v["aim"]
    if v.get("tip"):  # one variant per process call; put the plain scene back afterwards
        for k in p._key.values():
            k["top"] = k["top"] + [0.0, 0.0, TIP_LENGTH]
        plain, ml.load_scene = ml.load_scene, load_with_tip
        try:
            return measure(variant, pose, p, true)
        finally:
            ml.load_scene = plain
    return measure(variant, pose, p, true)


def measure(variant: str, pose: int, p: MelodyPlayer, true: dict) -> dict:
    s = p.practise(6, true)[-1].summary()
    w = push(p, true)
    return {
        "variant": variant,
        "pose": pose,
        "on_time": s["on_time"],
        "extra": s["extra"],
        **w,
        "push": max(w.values()),
    }


def sign_p(a: int, b: int) -> float:
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2**n) if n else 1.0


def main() -> None:
    names = sys.argv[2:] or list(VARIANTS)
    jobs = [(v, i) for v in names for i in range(POSES + 1)]
    with get_context("spawn").Pool() as pool:
        rows = pool.map(run, jobs, chunksize=1)
    by = {(r["variant"], r["pose"]): r for r in rows}
    for v in names:
        r = [by[v, i] for i in range(POSES + 1)]
        base = [by.get(("baseline", x["pose"]), x)["push"] for x in r[1:]]
        less = sum(x["push"] < b for x, b in zip(r[1:], base, strict=True))
        more = sum(x["push"] > b for x, b in zip(r[1:], base, strict=True))
        print(
            f"{v:13s} nominal {r[0]['push']:.2f} | misplaced median "
            f"{np.median([x['push'] for x in r[1:]]):.2f} max {max(x['push'] for x in r[1:]):.2f}"
            f" | below 0.50: {sum(x['push'] < 0.5 for x in r)}/11 | lower/higher {less}/{more} "
            f"p {sign_p(less, more):.3f} | on time {sum(x['on_time'] for x in r)}/561 "
            f"extra {sum(x['extra'] for x in r)}"
        )
        print("   below", [round(x["below"], 2) for x in r])
        print("   above", [round(x["above"], 2) for x in r])
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
