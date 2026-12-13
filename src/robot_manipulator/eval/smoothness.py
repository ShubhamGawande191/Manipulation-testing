"""Motion smoothness from logged trajectories (50 Hz joint commands / velocities).

- ``reversals_per_s``: command direction changes per second, summed over joints (what the
  closed-loop twin check uses for hunting; small steps don't count as a direction).
- ``sparc``: spectral arc length of a speed profile (Balasubramanian et al. 2012/2015); closer
  to 0 is smoother, more negative is jerkier/more oscillatory. Dimensionless, length-independent.
- ``log_dimensionless_jerk``: -ln(T^3 / v_peak^2 * integral jerk^2); also more negative = jerkier.
"""

from __future__ import annotations

import numpy as np


def reversals_per_s(cmd: np.ndarray, hz: float, min_step: float = 1e-4) -> float:
    """Direction reversals of each command column, summed, per second of data."""
    step = np.diff(np.asarray(cmd, dtype=float), axis=0)
    if step.ndim == 1:
        step = step[:, None]
    sign = np.where(np.abs(step) < min_step, 0.0, np.sign(step))
    flips = 0
    for j in range(sign.shape[1]):
        s = sign[:, j][sign[:, j] != 0]
        flips += int(np.sum(s[1:] != s[:-1]))
    return flips / max(len(step) / hz, 1e-9)


def sparc(
    speed: np.ndarray, hz: float, pad: int = 4, fc: float = 10.0, amp_th: float = 0.05
) -> float:
    """Spectral arc length of a (non-negative) speed profile. ``fc`` Hz: upper cut-off;
    ``amp_th``: the spectrum is cut where it stays below this fraction of its peak."""
    v = np.asarray(speed, dtype=float)
    if v.size < 3 or not np.any(v > 0):
        return 0.0
    nfft = int(2 ** (np.ceil(np.log2(v.size)) + pad))
    f = np.arange(nfft) * hz / nfft
    mag = np.abs(np.fft.fft(v, nfft))
    mag = mag / mag.max()
    sel = f <= fc
    f, mag = f[sel], mag[sel]
    above = np.nonzero(mag >= amp_th)[0]
    f, mag = f[: above[-1] + 1], mag[: above[-1] + 1]
    df, dm = np.diff(f) / max(f[-1] - f[0], 1e-12), np.diff(mag)
    return -float(np.sum(np.sqrt(df**2 + dm**2)))


def log_dimensionless_jerk(pos: np.ndarray, hz: float) -> float:
    """For a trajectory ``pos`` (T x d): -ln(duration^3 / v_peak^2 * int |jerk|^2 dt)."""
    p = np.asarray(pos, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    dt = 1.0 / hz
    v = np.gradient(p, dt, axis=0)
    j = np.gradient(np.gradient(v, dt, axis=0), dt, axis=0)
    speed = np.linalg.norm(v, axis=1)
    dur = (len(p) - 1) * dt
    vpk = speed.max()
    if vpk <= 0:
        return 0.0
    return -float(np.log(dur**3 / vpk**2 * np.sum(np.sum(j**2, axis=1)) * dt))
