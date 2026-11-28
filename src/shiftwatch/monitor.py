"""Batch-wise monitoring: test each incoming batch against a fixed reference sample.

Each batch is tested at level ``alpha``. Over many batches without shift, about ``alpha`` of them
raise a false alarm; ``consecutive`` > 1 requires several rejections in a row before an alarm,
which lowers false alarms at the cost of a delay. Note that ``c2st`` balances the two samples, so each
batch is compared with a random subset of the reference of the batch's size.
Results are plain dicts so they can be logged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detectors import METHODS, run_test


@dataclass
class Monitor:
    """Compare every batch with ``reference`` using one of :data:`~shiftwatch.detectors.METHODS`."""

    reference: np.ndarray
    method: str = "c2st"
    alpha: float = 0.05
    consecutive: int = 1
    seed: int = 0
    history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}")
        if self.consecutive < 1:
            raise ValueError("consecutive must be >= 1")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.reference = np.asarray(self.reference, dtype=float)
        self._rng = np.random.default_rng(self.seed)
        self._run = 0

    def update(self, batch, label: str | None = None) -> dict:
        """Test one batch; returns a record with p-value, rejection and alarm state."""
        res = run_test(self.method, self.reference, batch, alpha=self.alpha, rng=self._rng)
        self._run = self._run + 1 if res.detected else 0
        rec = {"batch": len(self.history), "label": label, "method": self.method,
               "statistic": res.statistic, "p_value": res.p_value, "rejected": res.detected,
               "alarm": self._run >= self.consecutive, "n": res.n_test}
        if self.method == "c2st":
            rec["n_used_per_sample"] = res.details["n_used_per_sample"]
        self.history.append(rec)
        return rec

    def first_alarm(self, start: int = 0) -> int | None:
        """Index of the first alarm at or after batch ``start``."""
        for rec in self.history[start:]:
            if rec["alarm"]:
                return int(rec["batch"])
        return None


__all__ = ["Monitor"]
