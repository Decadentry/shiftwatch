"""Two-sample tests for distribution shift between a reference sample and a test sample.

Three families, following the comparison in Koch, Baumgartner & Berens (npj Digit Med 2024):

* :func:`muks_test` - multiple univariate Kolmogorov-Smirnov tests, one per feature, combined with a
  Bonferroni correction (the "MUKS" test of Rabanser et al. 2019).
* :func:`mmd_test` - kernel maximum mean discrepancy with a Gaussian kernel (median-heuristic
  bandwidth) and a permutation p-value. The original paper trains a *deep* kernel on images; here the
  kernel acts on whatever features are given (for example a model's embeddings).
* :func:`c2st_test` - classifier two-sample test: a domain classifier is trained on half of the pooled
  data and its held-out accuracy is compared with chance by an exact one-sided binomial test.

All tests take two 2-D arrays ``(n_samples, n_features)`` and return a :class:`ShiftResult`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import stats
from sklearn.base import ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METHODS = ("muks", "mmd", "c2st")


@dataclass
class ShiftResult:
    """Outcome of one two-sample test."""

    method: str
    statistic: float
    p_value: float
    alpha: float
    n_reference: int
    n_test: int
    details: dict = field(default_factory=dict)

    @property
    def detected(self) -> bool:
        """``True`` when the null hypothesis of no shift is rejected at level ``alpha``."""
        return bool(self.p_value <= self.alpha)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["detected"] = self.detected
        return d


def _as_2d(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got shape {a.shape}")
    if a.shape[1] == 0:
        raise ValueError(f"{name} has no features")
    if a.shape[0] < 2:
        raise ValueError(f"{name} needs at least 2 samples, got {a.shape[0]}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return a


def _check_pair(reference, test) -> tuple[np.ndarray, np.ndarray]:
    r, t = _as_2d(reference, "reference"), _as_2d(test, "test")
    if r.shape[1] != t.shape[1]:
        raise ValueError(f"feature mismatch: reference has {r.shape[1]}, test has {t.shape[1]}")
    return r, t


def _check_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")


def muks_test(reference, test, alpha: float = 0.05) -> ShiftResult:
    """Bonferroni-combined univariate two-sample KS tests (one per feature).

    The p-value is ``min(1, d * min_j p_j)`` for ``d`` features (exact KS p-values fall back to the
    asymptotic method for large samples). With discrete features (ties) the
    KS test is conservative, so the false-alarm rate stays at or below ``alpha``.
    """
    _check_alpha(alpha)
    r, t = _check_pair(reference, test)
    d = r.shape[1]
    stat = np.empty(d)
    p = np.empty(d)
    for j in range(d):
        if np.ptp(r[:, j]) == 0 and np.ptp(t[:, j]) == 0 and r[0, j] == t[0, j]:
            stat[j], p[j] = 0.0, 1.0
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="ks_2samp: Exact calculation unsuccessful")
            res = stats.ks_2samp(r[:, j], t[:, j])
        stat[j], p[j] = res.statistic, res.pvalue
    j_min = int(np.argmin(p))
    return ShiftResult(
        "muks", float(stat.max()), float(min(1.0, d * p[j_min])), alpha, len(r), len(t),
        {"n_features": d, "most_shifted_feature": j_min, "per_feature_p": p.tolist()},
    )


def _sq_dists(x: np.ndarray) -> np.ndarray:
    sq = np.sum(x * x, axis=1)
    d = sq[:, None] + sq[None, :] - 2.0 * x @ x.T
    np.maximum(d, 0.0, out=d)
    return d


def median_bandwidth(x: np.ndarray, max_points: int = 1000, rng=None) -> float:
    """Median pairwise Euclidean distance (the usual Gaussian-kernel bandwidth heuristic)."""
    rng = np.random.default_rng(rng)
    x = np.asarray(x, dtype=float)
    if len(x) > max_points:
        x = x[rng.choice(len(x), max_points, replace=False)]
    d = _sq_dists(x)
    iu = np.triu_indices(len(x), 1)
    med = float(np.sqrt(np.median(d[iu])))
    return med if med > 0 else 1.0


def mmd_test(
    reference,
    test,
    alpha: float = 0.05,
    n_permutations: int = 200,
    bandwidth: float | None = None,
    standardize: bool = True,
    rng=None,
) -> ShiftResult:
    """Gaussian-kernel MMD^2 (biased V-statistic) with a permutation p-value.

    Features are standardised with the pooled mean and SD (``standardize=True``); pooling keeps the
    permutation test exact. The p-value is
    ``(1 + #{perm stat >= observed}) / (1 + n_permutations)``.
    """
    _check_alpha(alpha)
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")
    rng = np.random.default_rng(rng)
    r, t = _check_pair(reference, test)
    z = np.vstack([r, t])
    if standardize:
        # pooled statistics keep the transformation permutation-invariant, so the test stays exact
        mu, sd = z.mean(axis=0), z.std(axis=0)
        sd[sd == 0] = 1.0
        z = (z - mu) / sd
    h = float(bandwidth) if bandwidth is not None else median_bandwidth(z, rng=rng)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("bandwidth must be a positive finite number")
    k = np.exp(-_sq_dists(z) / (2.0 * h * h))
    n, m = len(r), len(t)

    def stat_for(labels: np.ndarray) -> float:
        w = np.where(labels, -1.0 / m, 1.0 / n)
        return float(w @ k @ w)

    base = np.zeros(n + m, dtype=bool)
    base[n:] = True
    observed = stat_for(base)
    perm = np.array([stat_for(rng.permutation(base)) for _ in range(n_permutations)])
    p = (1.0 + np.sum(perm >= observed - 1e-15)) / (1.0 + n_permutations)
    return ShiftResult("mmd", observed, float(p), alpha, n, m,
                       {"bandwidth": h, "n_permutations": n_permutations})


def default_domain_classifier() -> ClassifierMixin:
    """Standardised L2 logistic regression (fast, deterministic)."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def c2st_test(
    reference,
    test,
    alpha: float = 0.05,
    classifier: ClassifierMixin | Callable[[], ClassifierMixin] | None = None,
    train_fraction: float = 0.5,
    rng=None,
) -> ShiftResult:
    """Classifier two-sample test with an exact one-sided binomial p-value.

    The two samples are balanced to the smaller size, pooled, split into a training and a held-out
    part (stratified by origin), and a domain classifier is fitted. The held-out number of correct
    predictions is compared with Binomial(n_holdout, 0.5); with balanced hold-out labels this test is
    valid and slightly conservative. Balancing discards rows of the larger sample (``details`` records
    the sizes used); ``n_reference``/``n_test`` are the input sizes.
    """
    _check_alpha(alpha)
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    rng = np.random.default_rng(rng)
    r, t = _check_pair(reference, test)
    n_ref_in, n_test_in = len(r), len(t)
    n = min(len(r), len(t))
    r = r[rng.choice(len(r), n, replace=False)]
    t = t[rng.choice(len(t), n, replace=False)]
    n_tr = int(round(n * train_fraction))
    if n_tr < 1 or n - n_tr < 1:
        raise ValueError("samples too small for a train/hold-out split")
    ir, it = rng.permutation(n), rng.permutation(n)
    x_tr = np.vstack([r[ir[:n_tr]], t[it[:n_tr]]])
    y_tr = np.r_[np.zeros(n_tr), np.ones(n_tr)]
    x_te = np.vstack([r[ir[n_tr:]], t[it[n_tr:]]])
    y_te = np.r_[np.zeros(n - n_tr), np.ones(n - n_tr)]
    if classifier is None:
        clf = default_domain_classifier()
    elif isinstance(classifier, type) or (callable(classifier) and not hasattr(classifier, "fit")):
        clf = classifier()
    else:
        clf = clone(classifier)
    clf.fit(x_tr, y_tr)
    correct = int(np.sum(clf.predict(x_te) == y_te))
    total = len(y_te)
    p = stats.binomtest(correct, total, 0.5, alternative="greater").pvalue
    return ShiftResult("c2st", correct / total, float(p), alpha, n_ref_in, n_test_in,
                       {"n_holdout": total, "n_correct": correct, "n_used_per_sample": n})


def run_test(method: str, reference, test, alpha: float = 0.05, rng=None, **kwargs) -> ShiftResult:
    """Dispatch by name: ``"muks"``, ``"mmd"`` or ``"c2st"``."""
    if method == "muks":
        return muks_test(reference, test, alpha=alpha, **kwargs)
    if method == "mmd":
        return mmd_test(reference, test, alpha=alpha, rng=rng, **kwargs)
    if method == "c2st":
        return c2st_test(reference, test, alpha=alpha, rng=rng, **kwargs)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


__all__ = ["METHODS", "ShiftResult", "c2st_test", "default_domain_classifier", "median_bandwidth",
           "mmd_test", "muks_test", "run_test"]
