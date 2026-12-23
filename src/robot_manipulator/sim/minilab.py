# ruff: noqa: E501  (the MJCF template is clearer unwrapped)
"""Arturia MiniLab 3 as MJCF, attached to the calibrated SO-101 twin.

    uv run minilab-sim build     # config/minilab.yaml -> sim/assets/so101/scene_minilab.xml

Keys are sprung hinges at the back of each key, faders are slide joints, encoders are endless
hinges. Collision geometry is boxes and cylinders sized from ``config/minilab.yaml``; the Isaac
Sim USD in ``assets/`` was used only as the source of the draft dimensions. Keyboard parts collide
with the arm but not with each other (``contype 0``), so 25 keys add no key-key contacts.

Frames: the keyboard frame (origin at the chassis centre on the table, +x at the player, +y
towards the high notes) is placed in the follower base frame by ``pose`` in the config.
``to_base`` converts points. MIDI comes from ``sim/minilab_midi.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from robot_manipulator.sim.model import ASSET_DIR

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "config" / "minilab.yaml"
SCENE = "scene_minilab.xml"
OUT = ASSET_DIR / SCENE
BLACK_SEMITONES = (1, 3, 6, 8, 10)
_WHITE_INDEX = {0: 0, 2: 1, 4: 2, 5: 3, 7: 4, 9: 5, 11: 6}


@dataclass(frozen=True)
class Key:
    note: int
    black: bool
    y: float  # centre line, keyboard frame
    travel: float  # hinge angle at bottom-out, rad
    press_x: float  # where a scripted press touches it
    top_z: float
    hinge_z: float

    @property
    def joint(self) -> str:
        return f"ml_key_{self.note}"


def load_config(path: str | Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def keys(cfg: dict) -> list[Key]:
    """The keys in note order. Key ``i`` plays note ``first_note + i``; key 0 is a C."""
    k = cfg["keys"]
    w, b = k["white"], k["black"]
    n = int(k["count"])
    n_white = sum(1 for i in range(n) if i % 12 not in BLACK_SEMITONES)
    out = []
    for i in range(n):
        octave, semi = divmod(i, 12)
        if semi in BLACK_SEMITONES:
            wi = 7 * octave + _WHITE_INDEX[semi - 1]  # the white key below it
            y = (wi + 0.5 - (n_white - 1) / 2) * w["pitch"] + b["offset_y"][semi]
            p = b
        else:
            wi = 7 * octave + _WHITE_INDEX[semi]
            y = (wi - (n_white - 1) / 2) * w["pitch"]
            p = w
        out.append(
            Key(
                note=int(k["first_note"]) + i,
                black=semi in BLACK_SEMITONES,
                y=float(y),
                travel=float(np.radians(p["travel_deg"])),
                press_x=float(p["press_x"]),
                top_z=float(p["top_z"]),
                hinge_z=float(p["hinge_z"]),
            )
        )
    return out


def fader_joint(i: int) -> str:
    return f"ml_fader_{i + 1}"


def encoder_joint(i: int) -> str:
    return f"ml_enc_{i + 1}"


def encoder_xy(cfg: dict) -> list[tuple[float, float]]:
    """Knob centres (keyboard frame): encoders 1-4 on the far row, 5-8 on the near row."""
    e = cfg["encoders"]
    return [(float(x), float(y)) for x in e["x"] for y in e["y"]]


def _yaw(cfg: dict) -> float:
    return float(np.radians(cfg["pose"]["yaw_deg"]))


def to_base(cfg: dict, p_kb) -> np.ndarray:
    """Keyboard-frame point(s) (..., 3) -> follower base frame."""
    p = np.asarray(p_kb, dtype=float)
    c, s = np.cos(_yaw(cfg)), np.sin(_yaw(cfg))
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    po = cfg["pose"]
    return p @ R.T + np.array([po["x"], po["y"], po["table_z"]])


def key_press_point(cfg: dict, key: Key, depth_frac: float = 0.0) -> np.ndarray:
    """Point on the key's top surface at its ``press_x``, in the base frame. ``depth_frac`` 0 is
    the key at rest, 1 is bottom-out (the surface drops as the key turns about its hinge)."""
    lever = key.press_x - cfg["keys"]["hinge_x"]
    # Intersect the rotated top plane with a vertical line at fixed keyboard x.
    angle = depth_frac * key.travel
    height = key.top_z - key.hinge_z
    drop = lever * np.tan(angle) - height * (1 / np.cos(angle) - 1)
    return to_base(cfg, [key.press_x, key.y, key.top_z - drop])


def _f(*v: float) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def _box(name: str, lo, hi, rgba: str, extra: str = "") -> str:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return (
        f'<geom name="{name}" type="box" pos="{_f(*((lo + hi) / 2))}" '
        f'size="{_f(*((hi - lo) / 2))}" rgba="{rgba}" class="minilab"{extra}/>'
    )


def keyboard_xml(cfg: dict) -> str:
    """The ``<body name="minilab">`` element (keyboard frame = body frame)."""
    ch, k, fd, en, pd = (cfg[n] for n in ("chassis", "keys", "faders", "encoders", "pads"))
    hx, hy = ch["size_x"] / 2, ch["size_y"] / 2
    white, black = k["white"], k["black"]
    layout = keys(cfg)
    key_half_span = max(abs(q.y) for q in layout) + white["width"] / 2
    dark, deck = "0.12 0.12 0.13 1", "0.92 0.92 0.9 1"
    parts = [
        _box("ml_deck", [-hx, -hy, 0], [0, hy, ch["deck_z"]], deck),
        _box("ml_bed", [0, -hy, 0], [hx, hy, ch["bed_z"]], dark),
        _box("ml_cheek_lo", [0, -hy, 0], [hx, -key_half_span - 0.0005, ch["deck_z"]], deck),
        _box("ml_cheek_hi", [0, key_half_span + 0.0005, 0], [hx, hy, ch["deck_z"]], deck),
        _box(
            "ml_lip",
            [white["front_x"] + 0.0005, -key_half_span, 0],
            [hx, key_half_span, white["top_z"] - white["thickness"]],
            deck,
        ),
    ]
    for i, y in enumerate(pd["y"]):
        sx, sy = pd["size"]
        parts.append(
            _box(
                f"ml_pad_{i + 1}",
                [pd["x"] - sx / 2, y - sy / 2, ch["deck_z"]],
                [pd["x"] + sx / 2, y + sy / 2, pd["top_z"]],
                "0.55 0.55 0.6 1",
            )
        )
    for q in layout:
        p = black if q.black else white
        back = p.get("back_x", k["hinge_x"] - 0.001)
        lo = np.array([back, -p["width"] / 2, q.top_z - p["thickness"]])
        hi = np.array([p["front_x"], p["width"] / 2, q.top_z])
        origin = np.array([k["hinge_x"], 0.0, q.hinge_z])
        geom = _box(
            q.joint,
            lo - origin,
            hi - origin,
            "0.08 0.08 0.08 1" if q.black else "0.97 0.97 0.95 1",
            f' mass="{p["mass"]}"',
        )
        parts.append(
            f'<body name="{q.joint}" pos="{_f(k["hinge_x"], q.y, q.hinge_z)}">'
            f'<joint name="{q.joint}" type="hinge" axis="0 1 0" range="0 {q.travel:.6g}" '
            f'stiffness="{p["stiffness"]}" springref="{-np.radians(p["preload_deg"]):.6g}" '
            f'damping="{p["damping"]}" armature="{p["armature"]}" solreflimit="0.01 1" '
            f'solimplimit="0.99 0.999 0.001"/>{geom}</body>'
        )
    cx, cy, cz = fd["cap"]
    for i, y in enumerate(fd["y"]):
        name = fader_joint(i)
        parts.append(
            f'<body name="{name}" pos="{_f(fd["near_x"], y, fd["cap_top_z"] - cz / 2)}">'
            f'<joint name="{name}" type="slide" axis="-1 0 0" range="0 {fd["travel"]}" '
            f'frictionloss="{fd["friction"]}" damping="{fd["damping"]}" solreflimit="0.01 1" '
            f'solimplimit="0.99 0.999 0.0001"/>'
            f'<geom name="{name}" type="box" size="{_f(cx / 2, cy / 2, cz / 2)}" '
            f'rgba="{dark}" class="minilab" mass="{fd["mass"]}"/></body>'
        )
    half = (en["top_z"] - en["base_z"]) / 2
    for i, (x, y) in enumerate(encoder_xy(cfg)):
        name = encoder_joint(i)
        parts.append(
            f'<body name="{name}" pos="{_f(x, y, en["base_z"] + half)}">'
            f'<joint name="{name}" type="hinge" axis="0 0 1" limited="false" '
            f'frictionloss="{en["friction"]}" damping="{en["damping"]}" armature="1e-6"/>'
            f'<geom name="{name}" type="cylinder" size="{_f(en["radius"], half)}" '
            f'rgba="{dark}" class="minilab" mass="{en["mass"]}"/></body>'
        )
    po = cfg["pose"]
    quat = _f(np.cos(_yaw(cfg) / 2), 0, 0, np.sin(_yaw(cfg) / 2))
    body = "\n      ".join(parts)
    return (
        f'<body name="minilab" pos="{_f(po["x"], po["y"], po["table_z"])}" quat="{quat}">\n'
        f"      {body}\n    </body>"
    )


def scene_xml(cfg: dict) -> str:
    """Full scene: the PincOpen follower on the table plus the keyboard."""
    return f"""<mujoco model="so101_pinc_minilab">
  <!-- GENERATED by `uv run minilab-sim build` from config/minilab.yaml; do not edit by hand. -->
  <include file="so101_pinc.xml"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="160" elevation="-25" offwidth="1280" offheight="960"/>
  </visual>
  <default>
    <!-- collides with the arm (its geoms are contype 1), never with other keyboard parts -->
    <default class="minilab">
      <geom contype="0" conaffinity="1" condim="3" group="1"/>
    </default>
  </default>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.35 0.3 0.25" rgb2="0.1 0.08 0.06" width="512" height="3072"/>
    <material name="table" rgba="0.93 0.93 0.91 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" directional="true" diffuse="0.7 0.7 0.7"/>
    <geom name="floor" type="plane" size="0 0 0.05" pos="0 0 {cfg["pose"]["table_z"]}" material="table"/>
    {keyboard_xml(cfg)}
  </worldbody>
</mujoco>
"""


def build(cfg: dict | str | Path = CONFIG, out: Path = OUT) -> Path:
    """Write the scene MJCF. It must sit beside ``so101_pinc.xml`` (the include is relative)."""
    cfg = cfg if isinstance(cfg, dict) else load_config(cfg)
    out.write_text(scene_xml(cfg))
    return out


def load_scene(cfg: dict | None = None):
    """The compiled scene. With ``cfg`` given, builds that variant to a temporary file first
    (pose sweeps, randomised parameters); without it, loads the checked-in scene."""
    from robot_manipulator.sim.model import load_model

    if cfg is None:
        return load_model(SCENE)
    import os
    import tempfile

    fd, name = tempfile.mkstemp(prefix="_minilab_", suffix=".xml", dir=ASSET_DIR)
    os.close(fd)
    try:
        return load_model(build(cfg, Path(name)).name)
    finally:
        Path(name).unlink(missing_ok=True)
