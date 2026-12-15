"""Static vertical key loads for comparison with a tared scale under the keyboard."""

from dataclasses import replace

import mujoco
import numpy as np

from robot_manipulator.sim import minilab as ml
from robot_manipulator.sim.minilab_press import app


def static_load(model, data, cfg, key, fraction):
    """Return displacement (m) and downward load (N) before any stop reaction.

    Uses scratch data at zero velocity. Positive key angle presses down. The gravity
    torque assists the press, while the preloaded spring opposes it.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("Expected travel fraction between 0 and 1")
    lever = key.press_x - cfg["keys"]["hinge_x"]
    angle = fraction * key.travel
    surface_x = (lever - (key.top_z - key.hinge_z) * np.sin(angle)) / np.cos(angle)
    p = cfg["keys"]["black" if key.black else "white"]
    x = surface_x + cfg["keys"]["hinge_x"]
    if lever <= 0 or not p.get("back_x", cfg["keys"]["hinge_x"] - 0.001) <= x <= p["front_x"]:
        raise ValueError("Vertical probe misses the key top")
    mujoco.mj_resetData(model, data)
    data.joint(key.joint).qpos[0] = angle
    mujoco.mj_forward(model, data)
    dof = model.joint(key.joint).dofadr[0]
    torque = data.qfrc_bias[dof] - data.qfrc_passive[dof]
    drop = ml.key_press_point(cfg, key)[2] - ml.key_press_point(cfg, key, fraction)[2]
    return float(drop), float(torque / lever)


@app.command("key-force")
def key_force(note: int = 60):
    """Print draft static loads at the planned press and two bench probe locations."""
    cfg = ml.load_config()
    key = next((k for k in ml.keys(cfg) if k.note == note), None)
    if key is None:
        raise ValueError(f"No MiniLab key for note {note}")
    model = ml.load_scene(cfg)
    data = mujoco.MjData(model)
    keys = cfg["keys"]
    front = keys["black" if key.black else "white"]["front_x"]
    print(f"Note {note}, measured={cfg['measured']}, vertical load excluding stop reaction")
    print("back_mm  phase        drop_mm  force_N  scale_g")
    for x in (key.press_x, front - 0.002, front - 0.040):
        probe = replace(key, press_x=x)
        for label, frac in (("start", 0), ("note-on", keys["on_frac"]), ("pre-stop", 1)):
            drop, force = static_load(model, data, cfg, probe, frac)
            print(
                f"{1000 * (front - x):7.2f}  {label:10}  {1000 * drop:7.3f}"
                f"  {force:7.3f}  {1000 * force / 9.80665:7.2f}"
            )
