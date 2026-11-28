"""Detection rate (power) and false-alarm rate of shift tests as a function of sample size.

A *scenario* is a function ``draw(n, rng) -> (reference, test)`` that returns two feature arrays of
size ``n``. :func:`detection_rate` repeats a test over ``n_reps`` draws and reports the share of
rejections with a Wilson 95% confidence interval. With a no-shift scenario this is the empirical
false-alarm (type I error) rate; with a shift scenario it is the detection rate (power).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .detectors import run_test

Scenario = Callable[[int, np.random.Generator], tuple[np.ndarray, np.ndarray]]


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must be in [0, n]")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    # guard against floating-point round-off so the interval always contains k / n
    return max(0.0, min(p, centre - half)), min(1.0, max(p, centre + half))


def detection_rate(
    scenario: Scenario,
    method: str,
    n: int,
    n_reps: int = 100,
    alpha: float = 0.05,
    seed: int = 0,
    **test_kwargs,
) -> dict:
    """Share of ``n_reps`` replicates in which ``method`` rejects at level ``alpha``."""
    if n_reps < 1:
        raise ValueError("n_reps must be >= 1")
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_reps):
        ref, test = scenario(n, rng)
        res = run_test(method, ref, test, alpha=alpha, rng=rng, **test_kwargs)
        hits += res.detected
    lo, hi = wilson_interval(hits, n_reps)
    return {"method": method, "n": n, "n_reps": n_reps, "alpha": alpha, "detections": hits,
            "rate": hits / n_reps, "ci_low": lo, "ci_high": hi}


def power_curve(scenario: Scenario, method: str, sample_sizes, n_reps: int = 100, alpha: float = 0.05,
                seed: int = 0, **test_kwargs) -> list[dict]:
    """:func:`detection_rate` for each sample size (seeds offset per size for independence)."""
    return [detection_rate(scenario, method, int(n), n_reps, alpha, seed + 1009 * i, **test_kwargs)
            for i, n in enumerate(sample_sizes)]


def min_detectable_n(curve: list[dict], target: float = 0.8) -> int | None:
    """Smallest sample size in ``curve`` whose detection rate reaches ``target`` (``None`` if none)."""
    for row in sorted(curve, key=lambda r: r["n"]):
        if row["rate"] >= target:
            return int(row["n"])
    return None


__all__ = ["Scenario", "detection_rate", "min_detectable_n", "power_curve", "wilson_interval"]
