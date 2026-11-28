"""Imaging demonstration on RetinaMNIST (28x28 colour fundus images, DR grade 0-4, CC BY 4.0).

Model: a one-hidden-layer MLP (128 ReLU units) trained on the official training split. Detector
features: the 128-unit embedding (MMD, C2ST) and the 5-class softmax output (MUKS), mirroring the
paper's use of model representations and outputs. Shifts are applied to the test sample only:
acquisition-like degradations (blur, noise, brightness, contrast, down-sampling) and a prevalence
shift of referable DR (grade >= 2).

Outputs: results/retina_model.json, results/retina_power.json.
Usage: python experiments/run_retina.py [data/retina/retinamnist.npz] [--quick]
"""

from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from shiftwatch.detectors import run_test
from shiftwatch.power import wilson_interval
from shiftwatch.retina import load_retinamnist, referable
from shiftwatch.simulate import degrade_images, subgroup_sample

warnings.filterwarnings("ignore", message="ks_2samp: Exact calculation unsuccessful")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEED = 20261128
SCENARIOS = [
    ("no shift", None, None),
    ("blur sigma 0.5", "blur", 0.5),
    ("blur sigma 1.0", "blur", 1.0),
    ("noise SD 0.03", "noise", 0.03),
    ("noise SD 0.10", "noise", 0.10),
    ("brightness -0.05", "brightness", -0.05),
    ("brightness -0.15", "brightness", -0.15),
    ("contrast x0.8", "contrast", 0.8),
    ("downsample x2", "downsample", 2),
    ("referable DR 80%", "prevalence", 0.8),
]
METHODS = [("muks", "softmax"), ("mmd", "embedding"), ("c2st", "embedding")]
SIZES = [10, 25, 50, 100, 200]
_G: dict = {}


class Featurizer:
    """Standardise pixels, then return (embedding, softmax) from a fitted MLP."""

    def __init__(self, scaler: StandardScaler, mlp: MLPClassifier):
        self.scaler, self.mlp = scaler, mlp

    def __call__(self, images):
        z = self.scaler.transform(images.reshape(len(images), -1))
        emb = np.maximum(z @ self.mlp.coefs_[0] + self.mlp.intercepts_[0], 0.0)
        return emb, self.mlp.predict_proba(z)


def train_model(x, y):
    scaler = StandardScaler().fit(x.reshape(len(x), -1))
    mlp = MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=300, early_stopping=True,
                        random_state=SEED).fit(scaler.transform(x.reshape(len(x), -1)), y)
    return Featurizer(scaler, mlp)


def _init(state):
    _G.update(state)


def cell(args):
    (name, kind, sev), (method, fset), n, n_reps, seed = args
    rng = np.random.default_rng(seed)
    x, y, feat = _G["x"], _G["y"], _G["feat"]
    hits = 0
    for _ in range(n_reps):
        idx = rng.permutation(len(x))
        h1, h2 = idx[: len(x) // 2], idx[len(x) // 2:]
        ri = h1[rng.choice(len(h1), n, replace=False)]
        if kind == "prevalence":
            try:
                ti = h2[subgroup_sample(referable(y[h2]), n, sev, rng)]
            except ValueError:
                return {"scenario": name, "method": method, "features": fset, "n": n, "feasible": False}
        else:
            ti = h2[rng.choice(len(h2), n, replace=False)]
        xr, xt = x[ri], x[ti]
        if kind not in (None, "prevalence"):
            xt = degrade_images(xt, kind, sev, rng)
        er, pr = feat(xr)
        et, pt = feat(xt)
        a, b = (pr, pt) if fset == "softmax" else (er, et)
        kw = {"n_permutations": 200} if method == "mmd" else {}
        hits += run_test(method, a, b, rng=rng, **kw).detected
    lo, hi = wilson_interval(hits, n_reps)
    return {"scenario": name, "method": method, "features": fset, "n": n, "feasible": True,
            "n_reps": n_reps, "detections": int(hits), "rate": hits / n_reps, "ci_low": lo, "ci_high": hi}


def main(path="data/retina/retinamnist.npz", quick=False):
    OUT.mkdir(exist_ok=True)
    d = load_retinamnist(path)
    xtr, ytr = d["train"]
    feat = train_model(xtr, ytr)
    xte, yte = d["test"]
    rng = np.random.default_rng(SEED)
    model = {"n_train": len(xtr), "n_test": len(yte), "architecture": "MLP 2352-128-5, ReLU",
             "per_shift_on_test": []}
    for name, kind, sev in SCENARIOS:
        if kind == "prevalence":
            continue
        xs = xte if kind is None else degrade_images(xte, kind, sev, rng)
        _, p = feat(xs)
        model["per_shift_on_test"].append({
            "scenario": name, "accuracy_5class": float(accuracy_score(yte, p.argmax(1))),
            "auroc_referable": float(roc_auc_score(referable(yte), p[:, 2:].sum(1))),
            "mean_max_softmax": float(p.max(1).mean())})
    (OUT / "retina_model.json").write_text(json.dumps(model, indent=2))

    xv, yv = d["val"]
    pool_x, pool_y = np.concatenate([xv, xte]), np.concatenate([yv, yte])
    n_reps = 20 if quick else 100
    sizes = SIZES[:3] if quick else SIZES
    jobs = []
    for si, sc in enumerate(SCENARIOS):
        for mi, me in enumerate(METHODS):
            for ni, n in enumerate(sizes):
                jobs.append((sc, me, n, n_reps, SEED + 100000 * si + 1000 * mi + ni))
    with ProcessPoolExecutor(2, initializer=_init, initargs=({"x": pool_x, "y": pool_y, "feat": feat},)) as ex:
        rows = list(ex.map(cell, jobs, chunksize=1))
    (OUT / "retina_power.json").write_text(json.dumps(
        {"sizes": sizes, "n_reps": n_reps, "alpha": 0.05, "mmd_permutations": 200,
         "pool": f"RetinaMNIST val+test (n={len(pool_y)}), random halves per replicate",
         "natural_referable_share": float(referable(pool_y).mean()), "rows": rows}, indent=2))
    print("RetinaMNIST experiments written to", OUT)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--quick"]
    main(*(args or ["data/retina/retinamnist.npz"]), quick="--quick" in sys.argv)
