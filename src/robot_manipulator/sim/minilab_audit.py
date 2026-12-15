"""Contact audit for a song on the twin: what does the arm touch besides the key it is playing?

    uv run minilab-sim contacts --bpm 60 --max-vel 1.0
    uv run minilab-sim contacts --bpm 120 --max-vel 2.0 --held-out 10

MIDI only reports presses deep enough to sound. A finger that brushes a neighbouring key, or a
gripper part that bumps the chassis, without triggering a note is invisible to the score but
matters on the real keyboard. This replays the practised performance and logs every contact
between an arm geom and a keyboard geom, sorted into: the key being played (expected), the same
key outside its press window, other keys, and the rest of the keyboard (chassis, cheeks, pads,
faders, knobs). It also reports the smallest gap between the arm and any key that is not being
played at that moment.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import typer

from robot_manipulator.sim import minilab as ml
from robot_manipulator.sim.minilab_melody import MelodyParams, MelodyPlayer, load_song
from robot_manipulator.sim.minilab_press import REPO, app, make_backend, perturb_pose


def audit(player: MelodyPlayer, true_cfg: dict | None = None, gap_every_s: float = 0.01) -> dict:
    cfg = true_cfg or player.cfg
    t, q, _ = player.joint_trajectory()
    model = ml.load_scene(None if true_cfg is None else cfg)
    backend = make_backend(model, player.pp.hz, player.twin)
    name = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"#{g}" for g in range(model.ngeom)
    ]
    arm = {g for g in range(model.ngeom) if model.geom_contype[g] == 1}
    kb = {
        g
        for g in range(model.ngeom)
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 1
    }
    key_of = {}
    for g in kb:
        n = name[g]
        if n.startswith("ml_key_"):
            key_of[g] = int(n.rsplit("_", 1)[1])
    keys = sorted(g for g in kb if g in key_of)
    kc = cfg["keys"]
    # unplayed keys: how far down, as a fraction of the angle at which the note fires
    trig = {
        k.note: (int(model.jnt_qposadr[model.joint(k.joint).id]), kc["on_frac"] * k.travel)
        for k in ml.keys(cfg)
    }
    worst_key = [0.0, None, None]
    depth: dict[str, float] = {}
    # press windows: from the plunge start to the end of the rise, per scheduled note
    pp, notes = player.pp, player.song.notes
    windows = [
        (float(o - player.leads[i]) - 0.02, float(o + d * pp.gate + pp.rise_s + 0.15), notes[i])
        for i, (o, d) in enumerate(zip(player.onsets, player.durs, strict=True))
    ]

    def playing(tt: float) -> set[int]:
        return {n for a, b, n in windows if a <= tt <= b}

    counts: Counter = Counter()
    first: dict[str, float] = {}
    min_gap = [np.inf, None, None]
    next_gap = [0.0]
    fromto = np.zeros(6)

    def hook(m, d):
        now = playing(d.time)
        for c in d.contact[: d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            a, k = (g1, g2) if g1 in arm else (g2, g1)
            if a not in arm or k not in kb:
                continue
            if k in key_of:
                kind = "played key" if key_of[k] in now else "other key"
            else:
                kind = "keyboard body"
            label = f"{kind}: {name[a]} - {name[k]}"
            counts[label] += 1
            first.setdefault(label, float(d.time))
            depth[label] = max(depth.get(label, 0.0), -float(c.dist))
        for note, (adr, on) in trig.items():
            if note in now:
                continue
            frac = float(d.qpos[adr]) / on
            if frac > worst_key[0]:
                worst_key[:] = [frac, note, float(d.time)]
        if d.time >= next_gap[0]:
            next_gap[0] += gap_every_s
            for k in keys:
                if key_of[k] in now:
                    continue
                for a in arm:
                    dist = mujoco.mj_geomDistance(m, d, a, k, 0.01, fromto)
                    if dist < min_gap[0]:
                        min_gap[:] = [dist, name[a], name[k]]

    backend.reset(q[0])
    backend.substep_hook = hook
    for row in q:
        backend.command(row)
    backend.close()
    steps = 1.0 / model.opt.timestep
    summary: dict = {"contact_s": {k: round(v / steps, 4) for k, v in counts.most_common()}}
    summary["first_t"] = first
    summary["unexpected_contact_s"] = round(
        sum(v for k, v in counts.items() if not k.startswith("played key")) / steps, 4
    )
    summary["min_gap_to_unplayed_key_mm"] = (
        None if not np.isfinite(min_gap[0]) else round(1000 * min_gap[0], 2)
    )
    summary["closest_pair"] = min_gap[1:]
    summary["max_penetration_mm"] = {k: round(1000 * v, 2) for k, v in depth.items()}
    summary["unplayed_key_max_frac_of_trigger"] = round(worst_key[0], 3)
    summary["unplayed_key_worst"] = worst_key[1:]
    return summary


@app.command()
def contacts(
    song: str = "jingle_bells",
    bpm: float = 60.0,
    max_vel: float = 1.0,
    practice: int = 6,
    held_out: int = typer.Option(
        0, help="also audit on this many misplaced keyboards (practised on each)"
    ),
    xy_mm: float = 2.0,
    yaw_deg: float = 1.0,
    seed: int = 0,
    out: Path | None = None,
) -> None:
    """Every arm-keyboard contact in a practised performance, and the closest call."""
    cfg, sng = ml.load_config(), load_song(song)
    pp = MelodyParams(max_vel=max_vel or None)
    runs = []
    p = MelodyPlayer(cfg, sng, bpm, pp)
    p.practise(practice)
    runs.append({"pose": "nominal", **audit(p)})
    rng = np.random.default_rng(seed)
    for i in range(held_out):
        c = perturb_pose(cfg, rng, xy_mm, yaw_deg)
        p = MelodyPlayer(cfg, sng, bpm, pp)
        p.practise(practice, c)
        runs.append({"pose": f"misplaced {i}", **audit(p, c)})
    for r in runs:
        typer.echo(
            f"{r['pose']:12s} unplayed key pushed to "
            f"{100 * r['unplayed_key_max_frac_of_trigger']:.0f} % "
            f"of its trigger (note {r['unplayed_key_worst'][0]}); "
            f"unexpected contact {r['unexpected_contact_s'] * 1000:6.1f} ms, "
            f"closest unplayed key {r['min_gap_to_unplayed_key_mm']} mm ({r['closest_pair'][0]} - "
            f"{r['closest_pair'][1]})"
        )
        for k, v in r["contact_s"].items():
            if not k.startswith("played key"):
                typer.echo(
                    f"             {k}: {v * 1000:.1f} ms from t={r['first_t'][k]:.2f} s, "
                    f"deepest {r['max_penetration_mm'][k]} mm"
                )
    out = out or REPO / "runs" / "minilab_sim" / time.strftime(
        f"contacts-{song}-{bpm:g}-%Y%m%d-%H%M%S.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(runs, indent=1))
    typer.echo(f"-> {out}")
