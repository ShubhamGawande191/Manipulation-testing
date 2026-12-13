"""Small, exact statistics for lab results: every rate gets an interval, comparisons are paired.

Used by the insertion study, the harness summaries and the closed-loop twin table, so a number
printed anywhere in the repo comes with its n and a 95 % interval (see the so101-experiments
skill for when to use which).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import comb

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson interval for k successes out of n (good at 0 % and 100 %, unlike k/n +- 2se)."""
    if n <= 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fmt_rate(k: int, n: int) -> str:
    """'34 % [25-44] (n=100)'."""
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f} % [{100 * lo:.0f}-{100 * hi:.0f}] (n={n})" if n else "- (n=0)"


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant pairs (b: only A ok, c: only B ok)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[np.ndarray], float] = np.median,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval of ``stat`` (default: the median)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.choice(v, v.size)) for _ in range(n_boot)])
    a = (1 - level) / 2
    return float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))
