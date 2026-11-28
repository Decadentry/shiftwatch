"""Command-line interface: ``shiftwatch test | power | demo``.

Exit codes: 0 = success (no shift, or shift without ``--fail-on-shift``), 1 = shift detected with
``--fail-on-shift``, 2 = usage or input error.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from . import __version__
from .detectors import METHODS, run_test
from .power import power_curve
from .simulate import subgroup_sample


def _fail(msg: str):
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def _load(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        _fail(f"file not found: {path}")
    except IsADirectoryError:
        _fail(f"{path} is a directory, not a CSV file")
    except pd.errors.EmptyDataError:
        _fail(f"{path} is empty")
    except (pd.errors.ParserError, UnicodeDecodeError) as e:
        _fail(f"could not parse {path} as CSV ({type(e).__name__})")


def _read(path: str, columns: list[str] | None) -> pd.DataFrame:
    df = _load(path)
    if columns:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            _fail(f"{path}: missing columns {missing}")
        df = df[columns]
    non_num = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_num:
        _fail(f"{path}: non-numeric columns {non_num}; select columns with --columns")
    if df.isna().any().any():
        _fail(f"{path}: missing values present; impute or drop them first")
    return df


def _cols(s: str | None) -> list[str] | None:
    return [c.strip() for c in s.split(",") if c.strip()] if s else None


def _methods(s: str) -> list[str]:
    ms = list(METHODS) if s == "all" else [m.strip() for m in s.split(",")]
    bad = [m for m in ms if m not in METHODS]
    if bad:
        _fail(f"unknown method(s) {bad}; choose from {list(METHODS)} or 'all'")
    return ms


def cmd_test(a: argparse.Namespace) -> int:
    cols = _cols(a.columns)
    ref, test = _read(a.reference, cols), _read(a.test, cols)
    if set(ref.columns) != set(test.columns):
        _fail("reference and test have different columns; use --columns")
    test = test[list(ref.columns)]
    out = []
    for m in _methods(a.method):
        try:
            # the seed depends on the method name only, so results do not change with --method order
            r = run_test(m, ref.to_numpy(float), test.to_numpy(float), alpha=a.alpha,
                         rng=a.seed + METHODS.index(m))
        except ValueError as e:
            _fail(f"{m}: {e}")
        d = r.to_dict()
        d["details"].pop("per_feature_p", None)
        if m == "muks":
            d["details"]["most_shifted_feature"] = str(ref.columns[d["details"]["most_shifted_feature"]])
        out.append(d)
    if a.json:
        print(json.dumps(out, indent=2))
    else:
        for d in out:
            flag = "SHIFT DETECTED" if d["detected"] else "no shift detected"
            print(f"{d['method']:5s} statistic={d['statistic']:.4g} p={d['p_value']:.4g} "
                  f"(alpha={d['alpha']}) -> {flag}")
    return 1 if (a.fail_on_shift and any(d["detected"] for d in out)) else 0


def cmd_power(a: argparse.Namespace) -> int:
    cols = _cols(a.columns)
    pool = _load(a.pool)
    if a.group not in pool.columns:
        _fail(f"group column {a.group!r} not in {a.pool}")
    g = pool[a.group].to_numpy()
    if not np.all(np.isin(g, (0, 1))):
        _fail("group column must be 0/1")
    feats = _read(a.pool, cols if cols else [c for c in pool.columns if c != a.group])
    x = feats.to_numpy(float)
    try:
        sizes = [int(s) for s in a.sizes.split(",")]
    except ValueError:
        _fail(f"--sizes must be comma-separated integers, got {a.sizes!r}")

    def scenario(n, rng):
        idx = rng.permutation(len(x))
        half = len(x) // 2
        ri, ti = idx[:half], idx[half:]
        r = x[ri[rng.choice(len(ri), n, replace=False)]]
        t = x[ti[subgroup_sample(g[ti], n, a.prevalence, rng)]]
        return r, t

    rows = []
    for m in _methods(a.method):
        try:
            rows += power_curve(scenario, m, sizes, n_reps=a.reps, alpha=a.alpha,
                                seed=a.seed + 7919 * METHODS.index(m))
        except ValueError as e:
            _fail(f"{e}")
    if a.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"subgroup shift: share of {a.group}=1 in test samples = {a.prevalence} "
              f"(pool: {g.mean():.3f}); {a.reps} replicates; alpha={a.alpha}")
        for r in rows:
            print(f"{r['method']:5s} n={r['n']:<6d} detection rate {r['rate']:.2f} "
                  f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]")
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    rng = np.random.default_rng(a.seed)
    ref = rng.normal(size=(300, 5))
    same = rng.normal(size=(300, 5))
    shifted = rng.normal(size=(300, 5))
    shifted[:, 0] += 0.4
    print("Synthetic demo: 5 Gaussian features, n=300 per sample, alpha=0.05")
    for label, test in (("no shift", same), ("mean of feature 0 shifted by 0.4 SD", shifted)):
        print(f"- {label}")
        for i, m in enumerate(METHODS):
            r = run_test(m, ref, test, rng=a.seed + i)
            print(f"    {m:5s} p={r.p_value:.4g} -> {'shift' if r.detected else 'no shift'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shiftwatch", description="Distribution-shift tests for monitoring "
                                "medical AI. Research and education use only; not a medical device.")
    p.add_argument("--version", action="version", version=f"shiftwatch {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("test", help="test a reference CSV against a test CSV")
    t.add_argument("reference")
    t.add_argument("test")
    t.add_argument("--method", default="all", help="muks, mmd, c2st, comma list or 'all' (default)")
    t.add_argument("--columns", help="comma-separated feature columns (default: all columns)")
    t.add_argument("--alpha", type=float, default=0.05)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--json", action="store_true")
    t.add_argument("--fail-on-shift", action="store_true", help="exit code 1 if any test rejects")
    t.set_defaults(func=cmd_test)

    w = sub.add_parser("power", help="detection rate of a simulated subgroup shift by sample size")
    w.add_argument("--pool", required=True, help="CSV with features and a 0/1 group column")
    w.add_argument("--group", required=True, help="0/1 column defining the subgroup (not a feature)")
    w.add_argument("--prevalence", type=float, required=True, help="share of group=1 in test samples")
    w.add_argument("--sizes", default="50,100,200")
    w.add_argument("--reps", type=int, default=100)
    w.add_argument("--method", default="all")
    w.add_argument("--columns")
    w.add_argument("--alpha", type=float, default=0.05)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--json", action="store_true")
    w.set_defaults(func=cmd_power)

    d = sub.add_parser("demo", help="synthetic example")
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if hasattr(a, "alpha") and not 0 < a.alpha < 1:
        _fail("--alpha must be in (0, 1)")
    if a.seed < 0:
        _fail("--seed must be a non-negative integer")
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
