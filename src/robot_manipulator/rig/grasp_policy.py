"""Run the learned grasp (trained in `sim/envs/rig_grasp.py`) on a `RigArm`: real or twin.

Parity with training: the observation and the command update are the env's own `build_obs` and
`integrate`; joint targets come from the same IK; each policy step is TICKS control ticks through
`RigArm.step`, which applies the same `rate_limit` at the same 0.5 rad/s. Measured state comes from
the arm (encoders), never from the simulator.

Safety on top of the policy (not in training): once the gripper has closed and the commanded tip
rises, the lag-growth drag check of the scripted lift aborts (release, back off).

Post-training (`sim/post_train.py`): with ``residual`` / ``learn`` a residual SAC is added on top
of the frozen policy, exactly as in the sim study; ``finish(reward, terminated)`` stores the
attempt and runs the between-attempt update.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from robot_manipulator.rig.arm import GRIP_OPEN
from robot_manipulator.sim.envs.rig_grasp import EP_STEPS, TICKS, build_obs, integrate

DRAG_LAG = 0.006  # m lag growth while lifting a closed gripper (same as the scripted lift)
HOLD_MARGIN = 0.12  # rad short of the empty-close angle = something is in the jaws (scripted.py)


class LearnedGrasp:
    def __init__(
        self,
        run: str | Path,
        deterministic: bool = True,
        residual: str | Path | None = None,
        learn: bool = False,
        utd: int = 4,
    ) -> None:
        from stable_baselines3 import PPO

        run = Path(run)
        self.model = PPO.load(run / "model", device="cpu")
        vn = pickle.loads((run / "vecnormalize.pkl").read_bytes())
        self.mean, self.var = vn.obs_rms.mean, vn.obs_rms.var
        self.eps, self.clip = vn.epsilon, vn.clip_obs
        self.deterministic = deterministic
        self.learn = learn
        self.learner = None
        if residual is not None or learn:
            from robot_manipulator.sim.post_train import ResidualLearner

            dim = self.mean.shape[0] + 5
            # learning_starts 0: a real attempt is expensive, every one is used at once
            kw = dict(utd=utd, learning_starts=0)
            self.learner = (
                ResidualLearner.load(residual, dim, **kw)
                if residual is not None
                else ResidualLearner(dim, **kw)
            )

    def _res_obs(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.clip((obs - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        a, _ = self.model.predict(z.astype(np.float32), deterministic=self.deterministic)
        return np.r_[z, a].astype(np.float32), np.asarray(a, float)

    def act(self, obs: np.ndarray) -> np.ndarray:
        from robot_manipulator.sim.post_train import RESIDUAL_SCALE

        ro, a = self._res_obs(obs)
        if self.learner is None:
            return a
        d = self.learner.act(ro, deterministic=not self.learn)
        self.trace["res_obs"].append(ro)
        self.trace["residual"].append(np.asarray(d, np.float32))
        return np.clip(a + RESIDUAL_SCALE * d, -1, 1)

    def finish(self, reward: float, terminated: bool, save: str | Path | None = None) -> int:
        """Store the last attempt (reward on its final step) and update; returns grad steps."""
        if self.learner is None or not self.learn or not self.trace["residual"]:
            return 0
        res, T = self.trace["residual"], len(self.trace["residual"])
        rewards = [0.0] * (T - 1) + [float(reward)]
        self.learner.add_episode(
            self.trace["res_obs"][:T], res, rewards, self._final_res_obs, terminated
        )
        g = self.learner.update(T)
        if save is not None:
            self.learner.save(save)
        return g

    def __call__(self, arm, pl: dict, rig: dict, q_empty: float) -> dict:
        floor = rig["tray"]["floor_z"]
        target = np.array([pl["x"], pl["y"], floor + pl["grasp_dz"]])
        size = np.asarray(pl.get("size_m", (0.04, 0.04)), float)
        tip_cmd, d_roll, grip_cmd = arm.tip(arm.cmd), 0.0, float(arm.cmd[5])
        last_a = np.zeros(5)
        # Drag baseline = the free-air lag at the hover (gravity sag, ~9-11 mm on this arm), not the
        # lag while pressed on the floor (1-5 mm): 2026-11-14, two empty closes tripped a 6 mm
        # growth threshold on the floor-to-free-air transition alone (shoulder current < 50 mA).
        lag_free = float(np.linalg.norm(arm.tip() - arm.tip(arm.cmd)))
        lag0 = None
        row: dict = {"policy_steps": 0, "lift": "timeout"}
        # real-world RL buffer
        self.trace = {
            "obs": [],
            "action": [],
            "tip": [],
            "grip_q": [],
            "res_obs": [],
            "residual": [],
        }
        for k in range(EP_STEPS):
            obs = build_obs(
                arm.tip(),
                tip_cmd,
                target,
                d_roll,
                size,
                arm.q[5],
                grip_cmd,
                last_a,
                k / EP_STEPS,
                floor,
                q_empty,
            )
            a = np.clip(self.act(obs), -1, 1)
            for key, v in (("obs", obs), ("action", a), ("tip", arm.tip()), ("grip_q", arm.q[5])):
                self.trace[key].append(np.asarray(v, np.float32))
            new_tip, d_roll, grip_cmd = integrate(tip_cmd, d_roll, grip_cmd, a, target, floor)
            q_t = arm.ik.solve(new_tip, pl["pitch"], pl["roll"] + d_roll, seed=arm.cmd, margin=0.05)
            if q_t is None:
                q_t = arm.cmd.copy()
                new_tip = arm.tip(q_t)
            q_t[5] = grip_cmd
            rising = new_tip[2] > tip_cmd[2] + 1e-4
            tip_cmd, last_a = new_tip, a
            for _ in range(TICKS):
                arm.step(q_t)
            lag = float(np.linalg.norm(arm.tip() - arm.tip(arm.cmd)))
            closed = grip_cmd > -0.3
            # an anchored load needs something between the jaws: a fully closed (empty) gripper
            # cannot drag the tray; the 2026-11-01 wall catch stopped the jaws part-open
            holding = arm.q[5] < q_empty - HOLD_MARGIN
            if closed and rising and holding:
                lag0 = max(lag, lag_free) if lag0 is None else lag0
                if lag - lag0 > DRAG_LAG:
                    row["lift"] = "drag"
                    break
            row["policy_steps"] = k + 1
            if closed and tip_cmd[2] > target[2] + 0.04:
                row["lift"] = "arrived"
                break
        final = build_obs(
            arm.tip(),
            tip_cmd,
            target,
            d_roll,
            size,
            arm.q[5],
            grip_cmd,
            last_a,
            min(k + 1, EP_STEPS) / EP_STEPS,
            floor,
            q_empty,
        )
        self._final_res_obs = self._res_obs(final)[0]
        row["q_closed"] = float(arm.q[5])
        row["grasp_tip"] = arm.tip().round(4).tolist()
        if row["lift"] == "drag":
            arm.grip(GRIP_OPEN, wait_s=0.8)
        return row
