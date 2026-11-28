"""Subgroup performance of a binary classifier (sensitivity, specificity, AUROC with bootstrap CIs).

Koch et al. (2024) motivate shift monitoring by performance gaps between subgroups; this module
reports the same kind of table for any model with scores and a decision threshold.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    pred = s >= thr
    pos, neg = y == 1, y == 0
    out = {"n": int(len(y)), "prevalence": float(pos.mean()) if len(y) else float("nan")}
    out["sensitivity"] = float(pred[pos].mean()) if pos.any() else float("nan")
    out["specificity"] = float((~pred[neg]).mean()) if neg.any() else float("nan")
    out["auroc"] = float(roc_auc_score(y, s)) if pos.any() and neg.any() else float("nan")
    return out


def subgroup_table(y_true, scores, groups, threshold: float, n_boot: int = 1000, seed: int = 0) -> list[dict]:
    """Metrics per subgroup value (plus ``"all"``) with percentile bootstrap 95% CIs."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    g = np.asarray(groups)
    if not (len(y) == len(s) == len(g)):
        raise ValueError("y_true, scores and groups must have the same length")
    if not np.all(np.isin(y, (0, 1))):
        raise ValueError("y_true must be 0/1")
    rng = np.random.default_rng(seed)
    rows = []
    for name, mask in [("all", np.ones(len(y), bool))] + [(str(v), g == v) for v in np.unique(g)]:
        yy, ss = y[mask], s[mask]
        row = {"group": name, **_metrics(yy, ss, threshold)}
        boots = {k: [] for k in ("sensitivity", "specificity", "auroc")}
        for _ in range(n_boot):
            i = rng.integers(0, len(yy), len(yy))
            m = _metrics(yy[i], ss[i], threshold)
            for k in boots:
                boots[k].append(m[k])
        for k, v in boots.items():
            v = np.asarray(v)
            v = v[np.isfinite(v)]
            row[f"{k}_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None
        rows.append(row)
    return rows


__all__ = ["subgroup_table"]
