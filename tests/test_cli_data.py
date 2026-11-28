import json

import numpy as np
import pandas as pd
import pytest

from shiftwatch.cli import main
from shiftwatch.nhanes import feature_matrix, max_probing_depth, recode_ohq
from shiftwatch.retina import load_retinamnist, referable


@pytest.fixture
def csvs(tmp_path):
    rng = np.random.default_rng(0)
    ref = pd.DataFrame(rng.normal(size=(150, 3)), columns=["a", "b", "c"])
    test = pd.DataFrame(rng.normal(size=(150, 3)), columns=["a", "b", "c"])
    test["a"] += 2
    ref["site"] = "x"
    test["site"] = "y"
    p1, p2 = tmp_path / "ref.csv", tmp_path / "test.csv"
    ref.to_csv(p1, index=False)
    test.to_csv(p2, index=False)
    return str(p1), str(p2)


def test_cli_test_json(csvs, capsys):
    code = main(["test", *csvs, "--columns", "a,b,c", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and len(out) == 3 and all(d["detected"] for d in out)
    assert out[0]["details"]["most_shifted_feature"] == "a"


def test_cli_fail_on_shift_and_text(csvs, capsys):
    assert main(["test", *csvs, "--columns", "a", "--method", "muks", "--fail-on-shift"]) == 1
    assert "SHIFT DETECTED" in capsys.readouterr().out


def _err(capsys, argv, match):
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2
    assert match in capsys.readouterr().err


def test_cli_errors(csvs, tmp_path, capsys):
    _err(capsys, ["test", *csvs], "non-numeric")
    _err(capsys, ["test", *csvs, "--columns", "zz"], "missing columns")
    _err(capsys, ["test", *csvs, "--columns", "a", "--method", "ks"], "unknown method")
    _err(capsys, ["test", str(tmp_path / "none.csv"), csvs[1]], "not found")
    _err(capsys, ["test", *csvs, "--columns", "a", "--alpha", "2"], "alpha")
    _err(capsys, ["test", *csvs, "--columns", "a", "--seed", "-1"], "seed")
    _err(capsys, ["test", str(tmp_path), csvs[1]], "directory")
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    _err(capsys, ["test", str(empty), csvs[1]], "empty")
    bad = tmp_path / "nan.csv"
    pd.DataFrame({"a": [1.0, np.nan, 3.0]}).to_csv(bad, index=False)
    _err(capsys, ["test", str(bad), csvs[1], "--columns", "a"], "missing values")


def test_cli_seed_independent_of_method_list(csvs, capsys):
    main(["test", *csvs, "--columns", "a,b", "--json"])
    all_out = {d["method"]: d["p_value"] for d in json.loads(capsys.readouterr().out)}
    main(["test", *csvs, "--columns", "a,b", "--method", "c2st", "--json"])
    one = json.loads(capsys.readouterr().out)[0]
    assert one["p_value"] == all_out["c2st"]


def test_cli_column_order_ignored(tmp_path, capsys):
    rng = np.random.default_rng(3)
    a = pd.DataFrame(rng.normal(size=(50, 2)), columns=["x", "y"])
    b = a[["y", "x"]]
    pa, pb = tmp_path / "a.csv", tmp_path / "b.csv"
    a.to_csv(pa, index=False)
    b.to_csv(pb, index=False)
    assert main(["test", str(pa), str(pb), "--method", "muks", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["p_value"] == 1.0


def test_cli_power(tmp_path, capsys):
    rng = np.random.default_rng(1)
    g = (rng.random(600) < 0.3).astype(int)
    df = pd.DataFrame({"x": rng.normal(size=600) + 1.5 * g, "g": g})
    p = tmp_path / "pool.csv"
    df.to_csv(p, index=False)
    assert main(["power", "--pool", str(p), "--group", "g", "--prevalence", "1.0", "--sizes", "40",
                 "--reps", "10", "--method", "muks", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["rate"] >= 0.9
    _err(capsys, ["power", "--pool", str(p), "--group", "zz", "--prevalence", "0.5"], "group column")
    _err(capsys, ["power", "--pool", str(p), "--group", "g", "--prevalence", "0.5", "--sizes", "10,abc"],
         "--sizes")
    _err(capsys, ["power", "--pool", str(tmp_path / "no.csv"), "--group", "g", "--prevalence", "0.5"],
         "not found")


def test_cli_demo(capsys):
    assert main(["demo"]) == 0
    assert "shift" in capsys.readouterr().out


def test_recode_ohq_and_depth():
    ohq = pd.DataFrame({"SEQN": [1.0, 2.0], "OHQ835": [1, 9], "OHQ845": [3, 7], "OHQ850": [2, 1],
                        "OHQ855": [1, 2], "OHQ860": [2, 2], "OHQ865": [1, 2], "OHQ870": [7, 99],
                        "OHQ875": [0, 3]})
    r = recode_ohq(ohq)
    assert r.loc[0, "q1"] == 1 and np.isnan(r.loc[1, "q1"])
    assert np.isnan(r.loc[1, "q2"]) and np.isnan(r.loc[1, "q7"]) and r.loc[1, "q8"] == 3
    per = pd.DataFrame({"OHX02PCD": [3, 99], "OHX03PCM": [5, 99], "OHX02LAD": [9, 9]})
    d = max_probing_depth(per)
    assert d[0] == 5 and np.isnan(d[1])
    df = pd.DataFrame({c: [1.0] for c in ("q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "age")})
    assert feature_matrix(df).shape == (1, 9)


def test_retina_loader(tmp_path):
    rng = np.random.default_rng(0)
    arrays = {}
    for s, n in (("train", 6), ("val", 2), ("test", 3)):
        arrays[f"{s}_images"] = rng.integers(0, 256, (n, 28, 28, 3), dtype=np.uint8)
        arrays[f"{s}_labels"] = rng.integers(0, 5, (n, 1))
    p = tmp_path / "r.npz"
    np.savez(p, **arrays)
    d = load_retinamnist(p)
    x, y = d["test"]
    assert x.shape == (3, 28, 28, 3) and x.max() <= 1 and y.shape == (3,)
    np.testing.assert_array_equal(referable([0, 1, 2, 4]), [0, 0, 1, 1])
