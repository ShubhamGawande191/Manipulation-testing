"""NeDO vs SolverVBD on the same cloth scenes: step time and accuracy against a converged reference.

Runs in the newton-neural review venv (NeDO is an open PR, not on PyPI):
    /data/tools/review/nn-venv/bin/python -I tracks/nedo-solver/bench_nedo.py \
        [--scene hang|boxes] [--n 32] [--out results.json]

For each solver and iteration count: build the scene, record one step in a CUDA graph, time
`repeats` blocks of `steps` replays (median and 95 % bootstrap interval of ms/step), then simulate
`horizon` steps from the same start and compare final particle positions with SolverVBD at
`ref_iters` iterations (RMS and max error, mm). Same model, dt, start state and graph capture for
every row, so the comparison is paired on the scene.
"""

from __future__ import annotations

import argparse
import json
import time

import newton
import numpy as np
import warp as wp
from newton_neural.examples.nedo_scene import CLOTH, CLOTH_DENSITY, finish
from newton_neural.nedo import SolverNeDO

DT = 1.0 / 300.0
PRECISION = "fp32"
SCENE = "hang"
CONFIGS = {
    "sweep": [
        ("vbd", 5),
        ("vbd", 10),
        ("vbd", 20),
        ("vbd", 40),
        ("nedo", 2),
        ("nedo", 5),
        ("nedo", 10),
        ("nedo", 20),
    ],
    "large": [("vbd", 40), ("vbd", 100), ("vbd", 200), ("vbd", 400), ("nedo", 20), ("nedo", 40)],
}


def cloth_model(n: int) -> newton.Model:
    """The hanging cloth of example_nedo_cloth_hang with n x n cells (no contact)."""
    builder = newton.ModelBuilder()
    size, cell = 0.64, 0.64 / n
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 1.2),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        cell_x=cell,
        cell_y=cell,
        mass=CLOTH_DENSITY * cell * cell,
        fix_left=True,
        particle_radius=0.004,
        **CLOTH,
    )
    del size
    return finish(builder)


SELF_CONTACT = {
    "particle_enable_self_contact": True,
    "particle_self_contact_margin": 0.005,
    "particle_self_contact_gap": 0.005,
}


def boxes_model(n: int) -> newton.Model:
    """example_nedo_cloth_on_boxes: cloth dropped on boxes, body and self contact (n is ignored)."""
    from newton_neural.examples.example_nedo_cloth_on_boxes import build_model

    del n
    return build_model()


def make(kind: str, model: newton.Model, iters: int, contact: bool):
    """Returns (solver, collide): collide(state) fills the contacts VBD needs, or None."""
    if kind == "vbd":
        if not contact:
            return newton.solvers.SolverVBD(model, iterations=iters), None
        solver = newton.solvers.SolverVBD(model, iterations=iters, **SELF_CONTACT)
        pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.01)
        return solver, (pipeline, pipeline.contacts())
    if not contact:
        return SolverNeDO(model, iterations=iters, precision=PRECISION), None
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.01)
    return SolverNeDO(
        model, iterations=iters, precision=PRECISION, collision_pipeline=pipeline, **SELF_CONTACT
    ), None


def run(kind: str, iters: int, n: int, horizon: int, steps: int, repeats: int) -> dict:
    model = SCENES[SCENE](n)
    solver, collide = make(kind, model, iters, SCENE != "hang")
    s0, s1, ctrl = model.state(), model.state(), model.control()

    def step_pair():
        nonlocal s0, s1
        for _ in range(2):  # two steps so the graph ends in the arrays it began in
            s0.clear_forces()
            contacts = None
            if collide is not None:
                collide[0].collide(s0, collide[1])
                contacts = collide[1]
            solver.step(s0, s1, ctrl, contacts, DT)
            s0, s1 = s1, s0

    step_pair()  # compile and allocate outside the capture
    s0.particle_q.assign(model.particle_q)
    s0.particle_qd.zero_()
    with wp.ScopedCapture(device=model.device) as cap:
        step_pair()
    graph = cap.graph

    # accuracy: replay from the start for `horizon` steps
    s0.particle_q.assign(model.particle_q)
    s0.particle_qd.zero_()
    for _ in range(horizon // 2):
        wp.capture_launch(graph)
    wp.synchronize_device(model.device)
    final = s0.particle_q.numpy().copy()

    # timing
    per_step = []
    for _ in range(repeats):
        wp.synchronize_device(model.device)
        t = time.perf_counter()
        for _ in range(steps // 2):
            wp.capture_launch(graph)
        wp.synchronize_device(model.device)
        per_step.append((time.perf_counter() - t) / steps * 1e3)
    return {
        "solver": kind,
        "iters": iters,
        "ms": per_step,
        "final": final,
        "finite": bool(np.isfinite(final).all()),
    }


def ci(x: list[float], rng=np.random.default_rng(0)) -> tuple[float, float, float]:
    a = np.asarray(x)
    boots = [np.median(rng.choice(a, a.size)) for _ in range(2000)]
    return float(np.median(a)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


SCENES = {"hang": cloth_model, "boxes": boxes_model}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32, help="cloth cells per side")
    ap.add_argument("--horizon", type=int, default=300, help="steps for the accuracy check (1 s)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--ref-iters", type=int, default=200)
    ap.add_argument("--out", default="")
    ap.add_argument("--precision", default="fp32", help="NeDO precision: fp32|tf32|fp16")
    ap.add_argument("--scene", default="hang", choices=["hang", "boxes"])
    ap.add_argument("--configs", default="sweep", choices=sorted(CONFIGS))
    a = ap.parse_args()
    global PRECISION, SCENE
    PRECISION, SCENE = a.precision, a.scene
    ref = run("vbd", a.ref_iters, a.n, a.horizon, 2, 1)["final"]
    rows = []
    for kind, iters in CONFIGS[a.configs]:
        r = run(kind, iters, a.n, a.horizon, a.steps, a.repeats)
        err = np.linalg.norm(r["final"] - ref, axis=1) * 1e3 if r["finite"] else np.array([np.inf])
        med, lo, hi = ci(r["ms"])
        row = {
            "solver": kind,
            "iters": iters,
            "ms_median": med,
            "ms_ci95": [lo, hi],
            "err_rms_mm": float(np.sqrt((err**2).mean())),
            "err_max_mm": float(err.max()),
            "n_timed_blocks": a.repeats,
            "steps_per_block": a.steps,
        }
        rows.append(row)
        print(
            f"{kind:5s} it={iters:3d}  {med:7.3f} ms/step [{lo:.3f}, {hi:.3f}]  "
            f"err rms {row['err_rms_mm']:8.2f} mm  max {row['err_max_mm']:8.2f} mm"
        )
    meta = {
        "scene": a.scene,
        "particles": (a.n + 1) ** 2 if a.scene == "hang" else "example",
        "dt": DT,
        "horizon_steps": a.horizon,
        "reference": f"SolverVBD {a.ref_iters} iterations",
        "nedo_precision": a.precision,
        "gpu": wp.get_device().name,
    }
    print(json.dumps(meta))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"meta": meta, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
