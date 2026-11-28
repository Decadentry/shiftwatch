"""Dental demonstration on NHANES 2009-2014: can shift tests see population shifts that the
detector cannot observe directly?

Model: logistic regression for periodontitis (deepest pocket >= 4 mm) from eight self-reported
oral-health items + age, trained on a random half of 2009-2010. Detector features: the nine model
inputs and the model's predicted probability. Sex, ethnicity, diabetes and age group are used only to
*simulate* shifts (they are not detector features, except age, which is a model input).

Outputs: results/nhanes_power.json, results/nhanes_subgroups.json, results/nhanes_temporal.json,
results/nhanes_monitor.json. Usage: python experiments/run_nhanes.py [data/nhanes] [--quick]
"""

from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from shiftwatch.detectors import run_test
from shiftwatch.monitor import Monitor
from shiftwatch.nhanes import build_cohort, feature_matrix
from shiftwatch.power import wilson_interval
from shiftwatch.simulate import flip_binary, subgroup_sample
from shiftwatch.subgroups import subgroup_table

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEED = 20261128
warnings.filterwarnings("ignore", message="ks_2samp: Exact calculation unsuccessful")
BINARY_COLS = [0, 2, 3, 4, 5]  # q1, q3, q4, q5, q6
SCENARIOS = [
    ("no shift", None, None),
    ("female 75%", "female", 0.75),
    ("female 100%", "female", 1.0),
    ("non-Hispanic Black 50%", "nh_black", 0.5),
    ("non-Hispanic Black 100%", "nh_black", 1.0),
    ("diabetes 50%", "diabetes", 0.5),
    ("diabetes 100%", "diabetes", 1.0),
    ("age 65+ 50%", "age65", 0.5),
    ("answer noise 10%", "noise", 0.1),
    ("answer noise 20%", "noise", 0.2),
]
METHODS = [("muks", "inputs+output"), ("mmd", "inputs+output"), ("c2st", "inputs+output"),
           ("muks", "output")]
SIZES = [50, 100, 200, 500, 1000]

_G: dict = {}


def fit_model(df):
    x, y = feature_matrix(df), df["perio"].to_numpy()
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(x, y)
    fpr, tpr, thr = roc_curve(y, m.predict_proba(x)[:, 1])
    return m, float(thr[np.argmax(tpr - fpr)])


def features(model, x):
    p = model.predict_proba(x)[:, 1]
    return np.c_[x, p]


def _init(state):
    _G.update(state)


def draw(n, rng, attr, prev):
    pool, x = _G["pool"], _G["x"]
    idx = rng.permutation(len(x))
    half = len(x) // 2
    h1, h2 = idx[:half], idx[half:]
    ri = h1[rng.choice(len(h1), n, replace=False)]
    if attr is None or attr == "noise":
        ti = h2[rng.choice(len(h2), n, replace=False)]
    else:
        ti = h2[subgroup_sample(pool[attr].to_numpy()[h2], n, prev, rng)]
    xr, xt = x[ri], x[ti]
    if attr == "noise":
        xt = flip_binary(xt, BINARY_COLS, prev, rng)
    return features(_G["model"], xr), features(_G["model"], xt)


def cell(args):
    (name, attr, prev), (method, fset), n, n_reps, seed = args
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_reps):
        try:
            fr, ft = draw(n, rng, attr, prev)
        except ValueError:
            return {"scenario": name, "method": method, "features": fset, "n": n, "feasible": False}
        if fset == "output":
            fr, ft = fr[:, -1:], ft[:, -1:]
        kw = {"n_permutations": 200} if method == "mmd" else {}
        hits += run_test(method, fr, ft, rng=rng, **kw).detected
    lo, hi = wilson_interval(hits, n_reps)
    return {"scenario": name, "method": method, "features": fset, "n": n, "feasible": True,
            "n_reps": n_reps, "detections": int(hits), "rate": hits / n_reps, "ci_low": lo, "ci_high": hi}


def run_monitor(pool, x, model, quick=False):
    """10 natural batches, then 10 batches with diabetes 50% (shift arm) or natural (control arm).

    Delay = index of the first alarm among batches 10-19 minus 10 (0 = first shifted batch).
    """
    mon = {"batch_size": 200, "reference_size": 1000, "batches_before": 10, "batches_after": 10,
           "shift": "diabetes 50%", "method": "c2st", "runs": 10 if quick else 50,
           "note": "C2ST balances samples: each batch is compared with a random 200 of the 1000 reference cases",
           "delay_definition": "first alarm index among batches 10-19 minus 10 (0 = first shifted batch)",
           "settings": []}
    g = pool["diabetes"].to_numpy()
    for consec in (1, 2):
        rec = {"consecutive": consec}
        for arm, seed in (("shift", SEED + consec), ("control", SEED + 100 + consec)):
            fa, delays = 0, []
            r_rng = np.random.default_rng(seed)
            for _ in range(mon["runs"]):
                idx = r_rng.permutation(len(x))
                h1, h2 = idx[:1000], idx[1000:]
                m = Monitor(features(model, x[h1]), method="c2st", consecutive=consec,
                            seed=int(r_rng.integers(1e9)))
                for b in range(20):
                    if b < 10 or arm == "control":
                        ti = h2[r_rng.choice(len(h2), 200, replace=False)]
                    else:
                        ti = h2[subgroup_sample(g[h2], 200, 0.5, r_rng)]
                    m.update(features(model, x[ti]))
                fa += sum(r["alarm"] for r in m.history[:10])
                first = m.first_alarm(start=10)
                delays.append(None if first is None else first - 10)
            found = [d for d in delays if d is not None]
            if arm == "shift":
                rec.update({"false_alarms_per_batch_before_shift": fa / (10 * mon["runs"]),
                            "share_runs_alarm_after_shift": len(found) / mon["runs"],
                            "median_delay_batches": float(np.median(found)) if found else None})
            else:
                rec["control_share_runs_alarm_in_batches_10_19"] = len(found) / mon["runs"]
        mon["settings"].append(rec)
    (OUT / "nhanes_monitor.json").write_text(json.dumps(mon, indent=2))


def main(raw="data/nhanes", quick=False):
    OUT.mkdir(exist_ok=True)
    df = build_cohort(raw)
    rng = np.random.default_rng(SEED)
    f = df[df["cycle"] == "2009-2010"].reset_index(drop=True)
    perm = rng.permutation(len(f))
    train, refb = f.iloc[perm[: len(f) // 2]], f.iloc[perm[len(f) // 2:]]
    model, thr = fit_model(train)
    pool = df[df["cycle"] != "2009-2010"].reset_index(drop=True)
    x = feature_matrix(pool)
    p = model.predict_proba(x)[:, 1]

    # 1. subgroup performance on the 2011-2014 pool
    y = pool["perio"].to_numpy()
    sub = {"threshold_youden_train": thr, "n_train": len(train), "n_pool": len(pool),
           "auroc_pool": float(roc_auc_score(y, p)), "tables": {}}
    for attr in ("female", "nh_black", "diabetes", "age65"):
        sub["tables"][attr] = subgroup_table(y, p, pool[attr].to_numpy(), thr, n_boot=1000, seed=SEED)
    sub["natural_prevalence"] = {a: float(pool[a].mean()) for a in ("female", "nh_black", "diabetes",
                                                                     "age65")}
    (OUT / "nhanes_subgroups.json").write_text(json.dumps(sub, indent=2))

    # 2. power curves
    n_reps = 20 if quick else 100
    sizes = SIZES[:3] if quick else SIZES
    jobs = []
    for si, sc in enumerate(SCENARIOS):
        for mi, me in enumerate(METHODS):
            for ni, n in enumerate(sizes):
                jobs.append((sc, me, n, n_reps, SEED + 100000 * si + 1000 * mi + ni))
    with ProcessPoolExecutor(2, initializer=_init, initargs=({"pool": pool, "x": x, "model": model},)) as ex:
        rows = list(ex.map(cell, jobs, chunksize=1))
    (OUT / "nhanes_power.json").write_text(json.dumps(
        {"sizes": sizes, "n_reps": n_reps, "alpha": 0.05, "mmd_permutations": 200,
         "pool": "NHANES 2011-2014 (random halves per replicate: reference vs test)",
         "rows": rows}, indent=2))

    # 3. real cycle-to-cycle comparison (no simulation): held-out 2009-10 half vs 2011-12 / 2013-14
    _init({"pool": pool, "x": x, "model": model})
    fref = features(model, feature_matrix(refb))
    temporal = {"reference": f"2009-2010 held-out half (n={len(refb)})", "comparisons": []}
    for cyc in ("2011-2012", "2013-2014"):
        c = df[df["cycle"] == cyc]
        fc = features(model, feature_matrix(c))
        rec = {"cycle": cyc, "n": len(c), "full_sample": {}, "n500_rejection_rate": {}}
        for i, m in enumerate(("muks", "mmd", "c2st")):
            kw = {"n_permutations": 200} if m == "mmd" else {}
            if m == "mmd":  # full-sample MMD kernel would be large; use n=1500 random subsamples
                r_rng = np.random.default_rng(SEED + i)
                a = fref[r_rng.choice(len(fref), 1500, replace=False)]
                b = fc[r_rng.choice(len(fc), 1500, replace=False)]
                res = run_test(m, a, b, rng=SEED + i, **kw)
                rec["full_sample"][m] = {"p_value": res.p_value, "note": "n=1500 per side"}
            else:
                res = run_test(m, fref, fc, rng=SEED + i, **kw)
                rec["full_sample"][m] = {"p_value": res.p_value, "statistic": res.statistic}
            hits = 0
            r_rng = np.random.default_rng(SEED + 10 + i)
            reps = 10 if quick else 50
            for _ in range(reps):
                a = fref[r_rng.choice(len(fref), 500, replace=False)]
                b = fc[r_rng.choice(len(fc), 500, replace=False)]
                hits += run_test(m, a, b, rng=r_rng, **kw).detected
            rec["n500_rejection_rate"][m] = hits / reps
        rec["attribute_means"] = {a: float(c[a].mean()) for a in ("female", "nh_black", "diabetes", "age65",
                                                                   "perio")}
        rec["auroc"] = float(roc_auc_score(c["perio"], fc[:, -1]))
        temporal["comparisons"].append(rec)
    temporal["reference_attribute_means"] = {a: float(refb[a].mean()) for a in
                                             ("female", "nh_black", "diabetes", "age65", "perio")}
    temporal["reference_auroc"] = float(roc_auc_score(refb["perio"], fref[:, -1]))
    (OUT / "nhanes_temporal.json").write_text(json.dumps(temporal, indent=2))

    # 4. batch monitoring
    run_monitor(pool, x, model, quick)
    print("NHANES experiments written to", OUT)


def monitor_only(raw="data/nhanes", quick=False):
    """Re-run only the monitoring experiment (same model and seeds as main)."""
    df = build_cohort(raw)
    rng = np.random.default_rng(SEED)
    f = df[df["cycle"] == "2009-2010"].reset_index(drop=True)
    perm = rng.permutation(len(f))
    model, _ = fit_model(f.iloc[perm[: len(f) // 2]])
    pool = df[df["cycle"] != "2009-2010"].reset_index(drop=True)
    run_monitor(pool, feature_matrix(pool), model, quick)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fn = monitor_only if "--monitor-only" in sys.argv else main
    fn(*(args or ["data/nhanes"]), quick="--quick" in sys.argv)
