import numpy as np

from robot_manipulator.calib.touch import Fingers, fit, left_out

TRUE = np.array([1.0, -2.5, 0.8])  # deg the encoders are off, table exact


def touches(f, noise_mm=0.0, seed=0):
    """Encoder readings with the closed fingertips really on the table, for spread-out poses."""
    rng = np.random.default_rng(seed)
    out = []
    for lift, wrist in [(-103, 74), (-95, 60), (-40, 75), (-20, 60), (0, 60), (10, 40)]:
        z = rng.normal(0, noise_mm)
        q = np.radians([0.0, lift, 0, wrist, 0, 0])
        lo, hi = np.radians([-30, 97])  # opening the elbow raises the fingers
        for _ in range(40):
            q[2] = (lo + hi) / 2
            lo, hi = (q[2], hi) if f.height(q, TRUE) > z else (lo, q[2])
        assert abs(f.height(q, TRUE) - z) < 0.1, (lift, wrist)
        out.append(q.copy())
    return out


def test_touches_reveal_and_repair_a_joint_error():
    f = Fingers()
    qs = touches(f, noise_mm=0.5)
    raw = np.array([f.height(q) for q in qs])
    assert np.abs(raw).max() > 4  # the model is visibly wrong before the fit
    off, table = fit(f, qs)
    after = np.array([f.height(q, off) - table for q in qs])
    assert np.abs(after).max() < 1.5
    held = left_out(f, qs)
    assert np.sqrt(np.mean(np.square(held))) < 0.5 * np.sqrt(np.mean(raw**2))
