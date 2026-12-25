"""Issue 008: teach a small policy from the script's or the MPC's recordings, then test it.

    uv run python tracks/agent-teleop/learn.py train --data runs/demos --skill pick --teacher mpc
    MUJOCO_GL=egl uv run python tracks/agent-teleop/learn.py test runs/demos/*.pt --start 77000

The policy sees what the arm can measure (joints, last commands, where its fingertip is) and one
look at the thing (outline, height) or at the goal. Ten times a second it gets that and predicts the
commands of the next 1.6 s; the first 0.4 s are sent.
"""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

EVERY, AHEAD, SEND = 5, 16, 4  # ticks per step, steps predicted, steps sent
SIDES = np.radians(np.arange(0, 360, 15))
LONGEST = {"pick": 14, "place": 16}  # s


class Senses:
    """The observation, built the same way from a recording and on the arm."""

    def __init__(self, skill, outline, height, goal, held):
        from robot_manipulator.ik.analytic import AnalyticIK

        self.fk, self.skill, self.height, self.goal = AnalyticIK().fk, skill, height, goal
        self.held, self.middle = held, (outline.min(0) + outline.max(0)) / 2
        # how far the outline reaches in each direction: any shape becomes 24 numbers
        way = np.array([np.cos(SIDES), np.sin(SIDES)])
        self.reach = ((outline - self.middle) @ way).max(0)

    def __call__(self, q, cmd, before):
        """``before``: joints 0.2 s ago."""
        from robot_manipulator.sim.envs.cube_place import PAN_X, TABLE_Z

        tip = self.fk.tip(q) - [0, 0, TABLE_Z]
        jaw = 2 * (q[4] - q[0])  # the same grip after half a turn
        own = [q, 5 * (cmd - q), 5 * (q - before), 5 * tip, [np.cos(jaw), np.sin(jaw)]]
        if self.skill == "pick":
            see = [10 * (self.middle - tip[:2]), 5 * self.middle, 30 * self.reach]
        else:
            a = np.arctan2(tip[1], tip[0] - PAN_X) - self.held[2]
            c, s = np.cos(a), np.sin(a)
            aim = self.goal + np.array([[c, -s], [s, c]]) @ self.held[:2]
            see = [10 * (aim - tip[:2]), 5 * self.goal]
        return np.concatenate([*own, *see, [20 * self.height]]).astype("f4")


def table(files, skill):
    """Observations and the commands that followed, from recordings."""
    X, Y = [], []
    for f in files:
        z = np.load(f)
        sense = Senses(skill, z["outline"], float(z["height"]), z["goal"], z["held"])
        q, cmd = z["q"], z["cmd"]
        # `cmd` row k was sent after `q` row k was read
        last = np.vstack([cmd[:1], cmd[:-1]])
        for k in range(0, len(q), EVERY):
            X.append(sense(q[k], last[k], q[max(0, k - 2 * EVERY)]))
            then = np.minimum(k + EVERY * np.arange(1, AHEAD + 1) - 1, len(q) - 1)
            Y.append(cmd[then] - last[k])
    return np.array(X, "f4"), np.array(Y, "f4").reshape(len(Y), -1)


def pairs(data, skill, n):
    """The first ``n`` scenes in which both teachers succeeded."""
    good = {}
    for t in ("script", "mpc"):
        for f in Path(data).glob(f"{skill}-{t}-train-*.npz"):
            if json.loads(str(np.load(f)["row"]))["success"]:
                good.setdefault(int(f.stem.split("-")[-1]), {})[t] = f
    both = sorted(k for k, v in good.items() if len(v) == 2)
    if len(both) < n:
        raise SystemExit(f"Only {len(both)} scenes with both teachers, {n} asked for.")
    return [good[k] for k in both[:n]]


def net(n_in):
    from torch import nn

    parts, width = [], n_in
    for _ in range(3):
        parts += [nn.Linear(width, 512), nn.GELU(), nn.LayerNorm(512)]
        width = 512
    return nn.Sequential(*parts, nn.Linear(width, 6 * AHEAD))


def train(a):
    import torch

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    X, Y = table([p[a.teacher] for p in pairs(a.data, a.skill, a.n)], a.skill)
    mean, std = X.mean(0), X.std(0) + 1e-3
    scale = np.abs(Y).mean() + 1e-6
    x, y = torch.as_tensor((X - mean) / std), torch.as_tensor(Y / scale)
    model = net(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps)
    for k in range(a.steps):
        i = torch.randint(len(x), (512,))
        noisy = x[i] + a.noise * torch.randn(512, x.shape[1])
        loss = (model(noisy) - y[i]).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        if k % 2000 == 0 or k == a.steps - 1:
            print(k, round(loss.item(), 4), flush=True)
    out = Path(a.data) / f"{a.skill}-{a.teacher}-n{a.n}-s{a.seed}.pt"
    torch.save(dict(net=model.state_dict(), mean=mean, std=std, scale=scale, skill=a.skill,
                    teacher=a.teacher, n=a.n, seed=a.seed), out)  # fmt: skip
    print(out, len(X), "steps of data")


def episode(job):
    import torch
    from collect import PAN_X, held_up, outline, pick, scene_for

    from robot_manipulator.assistant.teleop import Session

    path, seed, families, twin = job
    torch.set_num_threads(1)
    z = torch.load(path, weights_only=False)
    model = net(len(z["mean"]))
    model.load_state_dict(z["net"])
    skill = z["skill"]
    scene = scene_for(seed, families, twin)
    s, env = Session(scene), scene.env
    pts, height = outline(scene)
    held = np.zeros(3)
    row = dict(seed=seed, twin=twin, thing=env.thing.name, policy=Path(path).stem)
    try:
        if skill == "place":
            from collect import go

            said, at = pick(s, pts, height)
            if held_up(scene):
                held = np.r_[at - env.cube_est[:2], np.arctan2(at[1], at[0] - PAN_X)]
                r = np.random.default_rng([seed, 6])
                start = np.array([r.uniform(0.17, 0.27), r.uniform(-0.11, 0.11)])
                go(s, start, r.uniform(50, 80))
            if not held_up(scene):
                return {**row, "success": None}
        sense = Senses(skill, pts, height, env.place_est[:2], held)
        past = [s.arm.q.copy()] * (2 * EVERY + 1)
        for _ in range(int(LONGEST[skill] * 50 / (EVERY * SEND))):
            x = (sense(s.arm.q, s.arm.cmd, past[-1 - 2 * EVERY]) - z["mean"]) / z["std"]
            with torch.no_grad():
                y = model(torch.as_tensor(x)[None])[0].numpy().reshape(AHEAD, 6) * z["scale"]
            path_q, a = s.arm.cmd + y, s.arm.cmd.copy()
            for b in path_q[:SEND]:
                for k in range(EVERY):
                    s._tick(a + (k + 1) / EVERY * (b - a))
                    past.append(s.arm.q.copy())
                a = b
        if skill == "pick":
            return {**row, "success": held_up(scene), "press_n": float(scene.press)}
        out = s.command({"do": "done"})
        return {**row, "success": out["success"], "error_mm": out["error_mm"],
                "press_n": float(scene.press)}  # fmt: skip
    except (RuntimeError, ValueError) as exc:
        return {**row, "success": False, "said": str(exc)}


def test(a):
    from robot_manipulator.eval.stats import fmt_rate
    from robot_manipulator.sim.objects import HELD_OUT, TRAIN

    families = TRAIN if a.objects == "train" else HELD_OUT
    jobs = [(p, s, families, a.twin) for p in a.policy for s in range(a.start, a.start + a.n)]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=25) as pool:
        rows = pool.map(episode, jobs, 5)
    for p in a.policy:
        mine = [r["success"] for r in rows if r["policy"] == Path(p).stem]
        mine = [v for v in mine if v is not None]
        print(Path(p).stem, a.objects, a.twin, fmt_rate(sum(mine), len(mine)), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, default=float))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="do", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--skill", choices=["pick", "place"], required=True)
    t.add_argument("--teacher", choices=["script", "mpc"], required=True)
    t.add_argument("--n", type=int, default=400)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, default=12000)
    t.add_argument("--noise", type=float, default=0.02)
    t.add_argument("--threads", type=int, default=2)
    e = sub.add_parser("test")
    e.add_argument("policy", nargs="+")
    e.add_argument("--start", type=int, required=True)
    e.add_argument("--n", type=int, default=100)
    e.add_argument("--objects", choices=["train", "held_out"], default="train")
    e.add_argument("--twin", default="train")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--out")
    a = p.parse_args()
    (train if a.do == "train" else test)(a)


if __name__ == "__main__":
    main()
