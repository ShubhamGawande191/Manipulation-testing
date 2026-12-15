"""Export a practised MiniLab performance for rendering elsewhere (Blender), plus its sound.

    uv run minilab-sim export-anim --bpm 120 --max-vel 2.0 --out runs/minilab_sim/anim/jb120

Writes to ``out``:
- ``scene.json``: every visual geom (mesh vertices/faces in the geom frame, or primitive type and
  size), its body, local pose and colour, plus the cameras of the model;
- ``frames.npz``: ``t`` (n,), ``pos`` (n, bodies, 3) and ``quat`` (n, bodies, 4, wxyz) of every
  body at ``fps``, from the same twin run that the MIDI comes from;
- ``performance.mid`` and ``performance.wav``: the MIDI the simulated keyboard emitted, and that
  MIDI played through FluidSynth with a General MIDI piano (`render_wav`);
- ``meta.json``: song, tempo, speed cap and the score of this run.

Nothing here is staged for the camera: the frames are the physics.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
from pathlib import Path

import mujoco
import numpy as np
import typer

from robot_manipulator.io.midi import NOTE_ON
from robot_manipulator.sim import minilab as ml
from robot_manipulator.sim.minilab_melody import MelodyParams, MelodyPlayer, load_song, save_mid
from robot_manipulator.sim.minilab_press import REPO, app, make_backend

SOUNDFONT = Path("/usr/share/sounds/sf2/TimGM6mb.sf2")


def render_wav(mid: Path, wav: Path, soundfont: Path = SOUNDFONT, gain: float = 0.8) -> Path:
    """MIDI file -> WAV through the system libfluidsynth (no Python wrapper needed)."""
    lib = ctypes.util.find_library("fluidsynth")
    if lib is None:
        raise RuntimeError("libfluidsynth not found")
    fs = ctypes.CDLL(lib)
    fs.new_fluid_settings.restype = ctypes.c_void_p
    fs.new_fluid_synth.restype = ctypes.c_void_p
    fs.new_fluid_synth.argtypes = [ctypes.c_void_p]
    fs.new_fluid_player.restype = ctypes.c_void_p
    fs.new_fluid_player.argtypes = [ctypes.c_void_p]
    fs.new_fluid_file_renderer.restype = ctypes.c_void_p
    fs.new_fluid_file_renderer.argtypes = [ctypes.c_void_p]
    for f in ("fluid_settings_setstr",):
        getattr(fs, f).argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    fs.fluid_settings_setnum.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
    fs.fluid_synth_sfload.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    fs.fluid_player_add.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    fs.fluid_player_play.argtypes = [ctypes.c_void_p]
    fs.fluid_player_get_status.argtypes = [ctypes.c_void_p]
    fs.fluid_file_renderer_process_block.argtypes = [ctypes.c_void_p]
    for f in (
        "delete_fluid_file_renderer",
        "delete_fluid_player",
        "delete_fluid_synth",
        "delete_fluid_settings",
    ):
        getattr(fs, f).argtypes = [ctypes.c_void_p]

    st = fs.new_fluid_settings()
    fs.fluid_settings_setstr(st, b"audio.file.name", str(wav).encode())
    fs.fluid_settings_setstr(st, b"audio.file.type", b"wav")
    fs.fluid_settings_setstr(st, b"player.timing-source", b"sample")
    fs.fluid_settings_setnum(st, b"synth.gain", gain)
    fs.fluid_settings_setnum(st, b"synth.sample-rate", 44100.0)
    syn = fs.new_fluid_synth(st)
    if fs.fluid_synth_sfload(syn, str(soundfont).encode(), 1) < 0:
        raise RuntimeError(f"cannot load {soundfont}")
    pl = fs.new_fluid_player(syn)
    fs.fluid_player_add(pl, str(mid).encode())
    fs.fluid_player_play(pl)
    ren = fs.new_fluid_file_renderer(syn)
    while fs.fluid_player_get_status(pl) == 1:  # FLUID_PLAYER_PLAYING
        if fs.fluid_file_renderer_process_block(ren) != 0:
            break
    for _ in range(int(1.5 * 44100 / 64)):  # let the last notes ring out
        fs.fluid_file_renderer_process_block(ren)
    fs.delete_fluid_file_renderer(ren)
    fs.delete_fluid_player(pl)
    fs.delete_fluid_synth(syn)
    fs.delete_fluid_settings(st)
    return wav


def _rgba(m, g) -> list[float]:
    mat = m.geom_matid[g]
    return (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).tolist()


def scene_geometry(m) -> dict:
    """Visual geoms (groups 0-2, not fully transparent), skipping the floor plane."""
    geoms = []
    for g in range(m.ngeom):
        if m.geom_group[g] > 2 or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        rgba = _rgba(m, g)
        if rgba[3] == 0:
            continue
        b = int(m.geom_bodyid[g])
        item = {
            "name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"g{g}",
            "body": b,
            "body_name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"b{b}",
            "material": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, m.geom_matid[g])
            if m.geom_matid[g] >= 0
            else None,
            "pos": m.geom_pos[g].tolist(),
            "quat": m.geom_quat[g].tolist(),
            "rgba": rgba,
            "type": int(m.geom_type[g]),
            "size": m.geom_size[g].tolist(),
        }
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            item["verts"] = np.round(m.mesh_vert[v0 : v0 + nv], 6).tolist()
            item["faces"] = m.mesh_face[f0 : f0 + nf].tolist()
            item["mesh"] = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid)
        geoms.append(item)
    return {"geoms": geoms, "nbody": int(m.nbody)}


@app.command("export-anim")
def export_anim(
    song: str = "jingle_bells",
    bpm: float = 120.0,
    max_vel: float = 2.0,
    practice: int = 6,
    fps: int = 30,
    out: Path | None = None,
) -> None:
    """Record the final practised performance on the twin for an offline renderer."""
    cfg, sng = ml.load_config(), load_song(song)
    player = MelodyPlayer(cfg, sng, bpm, MelodyParams(max_vel=max_vel or None))
    player.practise(practice)
    from robot_manipulator.sim.minilab_midi import SimMidiEmitter

    _, q, _ = player.joint_trajectory()
    model = ml.load_scene()
    backend = make_backend(model, player.pp.hz, player.twin)
    emitter = SimMidiEmitter(model, cfg)
    ts, pos, quat = [], [], []
    nxt = [0.0]

    def hook(m, d):
        emitter.step(d)
        if d.time + 1e-9 >= nxt[0]:
            ts.append(float(d.time))
            pos.append(d.xpos.copy())
            quat.append(d.xquat.copy())
            nxt[0] += 1.0 / fps

    backend.reset(q[0])
    backend.substep_hook = hook
    for row in q:
        backend.command(row)
    events = list(emitter.log.events)
    backend.close()
    perf_score = player.play().summary()  # same trajectory, scored the standard way

    out = out or REPO / "runs" / "minilab_sim" / "anim" / f"{song}-{bpm:g}bpm"
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene.json").write_text(json.dumps(scene_geometry(model)))
    np.savez_compressed(
        out / "frames.npz",
        t=np.array(ts),
        pos=np.array(pos, np.float32),
        quat=np.array(quat, np.float32),
    )
    mid = save_mid(events, out / "performance.mid", bpm=bpm)
    render_wav(mid, out / "performance.wav")
    keys_xyz = {str(n): player._key[n]["top"].tolist() for n in sorted(set(sng.notes))}
    meta = {
        "song": sng.title,
        "bpm": bpm,
        "max_vel": max_vel,
        "practice": practice,
        "fps": fps,
        "score": perf_score,
        "notes_on": [[e.t, e.number] for e in events if e.kind == NOTE_ON],
        "onsets": player.onsets.tolist(),
        "song_notes": list(sng.notes),
        "key_tops": keys_xyz,
        "keyboard_pose": cfg["pose"],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    typer.echo(
        f"{len(ts)} frames, {len(meta['notes_on'])} notes, "
        f"score {perf_score['on_time']}/51 -> {out}"
    )
