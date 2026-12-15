"""MiniLab 3 MJCF + sim MIDI + scripted press on the twin."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from robot_manipulator.eval.scorer import FaderTarget, PressKey, score  # noqa: E402
from robot_manipulator.sim import minilab as ml  # noqa: E402
from robot_manipulator.sim.minilab_midi import SimMidiEmitter  # noqa: E402
from robot_manipulator.sim.minilab_press import (  # noqa: E402
    PressParams,
    finger_heading,
    make_ik,
    plan_press,
    reach_table,
    run_press,
)
from robot_manipulator.sim.model import JOINTS  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return ml.load_config()


@pytest.fixture(scope="module")
def model():
    return ml.load_scene()


def test_checked_in_scene_matches_config(cfg):
    assert ml.OUT.read_text() == ml.scene_xml(cfg), "run `uv run minilab-sim build`"


def test_key_layout(cfg):
    ks = ml.keys(cfg)
    assert [k.note for k in ks] == list(range(48, 73))
    assert sum(not k.black for k in ks) == 15 and sum(k.black for k in ks) == 10
    assert ks[12].y == pytest.approx(0.0) and ks[0].y == pytest.approx(-ks[24].y)
    assert all(a.y < b.y for a, b in zip(ks, ks[1:]))
    pitch = cfg["keys"]["white"]["pitch"]
    whites = [k.y for k in ks if not k.black]
    assert np.allclose(np.diff(whites), pitch)


def test_pose_puts_low_notes_on_the_arms_left(cfg):
    ks = ml.keys(cfg)
    lo, hi = ml.key_press_point(cfg, ks[0]), ml.key_press_point(cfg, ks[-1])
    assert lo[1] > 0 > hi[1]  # +y is the follower's left
    assert ml.key_press_point(cfg, ks[12], 1.0)[2] < ml.key_press_point(cfg, ks[12], 0.0)[2]


def test_arm_layout_unchanged_and_keyboard_joints_present(model, cfg):
    assert model.nu == 6 and [model.actuator(i).name for i in range(6)] == list(JOINTS)
    assert [model.joint(i).name for i in range(6)][0] == "shoulder_pan"
    for k in ml.keys(cfg):
        assert model.joint(k.joint).range[1] == pytest.approx(k.travel)
    assert model.joint(ml.fader_joint(3)).type == mujoco.mjtJoint.mjJNT_SLIDE
    assert not model.jnt_limited[model.joint(ml.encoder_joint(7)).id]


def test_keys_rest_silent_and_a_pushed_key_plays_then_releases(model, cfg):
    d = mujoco.MjData(model)
    em = SimMidiEmitter(model, cfg)
    key = ml.keys(cfg)[12]
    jid = model.joint(key.joint).id
    adr, dof = model.jnt_qposadr[jid], model.jnt_dofadr[jid]
    for _ in range(200):
        mujoco.mj_step(model, d)
        em.step(d)
    key_adrs = [model.jnt_qposadr[model.joint(k.joint).id] for k in ml.keys(cfg)]
    assert np.abs(d.qpos[key_adrs]).max() < 1e-3 and em.log.events == []
    d.qfrc_applied[dof] = 0.2  # N.m, well above the return spring
    for _ in range(100):
        mujoco.mj_step(model, d)
        em.step(d)
    assert d.qpos[adr] == pytest.approx(key.travel, abs=2e-3)
    assert em.state.active_notes() == {key.note}
    d.qfrc_applied[dof] = 0.0
    for _ in range(200):
        mujoco.mj_step(model, d)
        em.step(d)
    assert em.state.active_notes() == set() and abs(d.qpos[adr]) < 1e-3
    assert score(PressKey(key.note), em.log.events).key_press_f1 == 1.0


def test_fader_stays_where_it_is_put_and_reports_cc(model, cfg):
    d = mujoco.MjData(model)
    em = SimMidiEmitter(model, cfg)
    jid = model.joint(ml.fader_joint(0)).id
    adr, dof = model.jnt_qposadr[jid], model.jnt_dofadr[jid]
    mujoco.mj_step(model, d)
    em.step(d)
    d.qfrc_applied[dof] = 1.0  # N, above the sliding friction
    for _ in range(400):
        mujoco.mj_step(model, d)
        em.step(d)
    d.qfrc_applied[dof] = 0.0
    for _ in range(200):
        mujoco.mj_step(model, d)
        em.step(d)
    assert d.qpos[adr] == pytest.approx(cfg["faders"]["travel"], abs=1e-3)
    assert score(FaderTarget(cc=cfg["faders"]["cc"][0], target=127), em.log.events).success


def test_substep_hook_runs_every_physics_step(model):
    from robot_manipulator.harness.backend import SimBackend

    be = SimBackend(model, hz=50.0)
    times = []
    be.substep_hook = lambda m, d: times.append(d.time)
    be.command(np.zeros(6))
    assert len(times) == be.n_substeps == 4


def test_plan_aligns_fingers_with_the_key(cfg):
    ik = make_ik()
    plan = plan_press(cfg, ml.keys(cfg)[2], ik)  # a key far to the side: the arm pans
    assert plan is not None and abs(plan.hover[0]) > 0.3
    heading = finger_heading(ik, plan.hover)
    assert abs((heading + np.pi / 2) % np.pi - np.pi / 2) < np.radians(2)
    assert plan_press(cfg, ml.keys(cfg)[2], ik, PressParams(align_roll=False)).hover[4] == 0.0


def test_reach_table_all_keys_at_configured_pose(cfg):
    row = reach_table(cfg, [cfg["pose"]["x"]], [cfg["pose"]["y"]])[0]
    assert row["keys"] == 25 and row["missing"] == []
    assert reach_table(cfg, [0.60], [0.0])[0]["keys"] < 25  # too far away, even tilted


@pytest.mark.parametrize("note", [48, 61, 72])
def test_scripted_press_on_the_twin_plays_only_the_target(cfg, note):
    r = run_press(cfg, note)
    assert r.planned and r.success and r.clean, r.notes_on
    assert r.notes_on == [note] and 1 <= r.velocity <= 127


@pytest.mark.parametrize("fraction", [0.0, 0.5, 0.85, 1.0])
def test_key_surface_and_static_equilibrium(model, cfg, fraction):
    from robot_manipulator.sim.minilab_force import static_load

    data = mujoco.MjData(model)
    for key in ml.keys(cfg):
        drop, force = static_load(model, data, cfg, key, fraction)
        point = ml.key_press_point(cfg, key, fraction)
        geom = data.geom(key.joint)
        local = geom.xmat.reshape(3, 3).T @ (point - geom.xpos)
        size = model.geom(key.joint).size
        assert np.all(np.abs(local[:2]) < size[:2])
        assert local[2] == pytest.approx(size[2], abs=1e-7)
        assert drop >= 0 and force > 0
        if 0 < fraction < 1:
            mujoco.mj_applyFT(
                model,
                data,
                np.array([0.0, 0.0, -force]),
                np.zeros(3),
                point,
                model.body(key.joint).id,
                data.qfrc_applied,
            )
            mujoco.mj_forward(model, data)
            assert data.joint(key.joint).qacc[0] == pytest.approx(0, abs=1e-6)
