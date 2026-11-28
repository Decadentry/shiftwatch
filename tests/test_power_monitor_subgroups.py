import numpy as np
import pytest

from shiftwatch.monitor import Monitor
from shiftwatch.power import detection_rate, min_detectable_n, power_curve, wilson_interval
from shiftwatch.subgroups import subgroup_table


def scen(shift):
    def draw(n, rng):
        a = rng.normal(size=(n, 2))
        b = rng.normal(size=(n, 2))
        b[:, 0] += shift
        return a, b
    return draw


def test_wilson_known_values():
    lo, hi = wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    assert wilson_interval(0, 20)[0] == 0.0
    assert wilson_interval(20, 20)[1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        wilson_interval(3, 0)
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_detection_rate_and_curve():
    r = detection_rate(scen(2.0), "muks", 50, n_reps=20)
    assert r["rate"] == 1.0 and r["ci_low"] <= 1.0
    c = power_curve(scen(0.5), "c2st", [20, 400], n_reps=20, seed=1)
    assert c[0]["rate"] <= c[1]["rate"]
    assert min_detectable_n(c, 0.8) == 400
    assert min_detectable_n(c, 1.1) is None
    with pytest.raises(ValueError):
        detection_rate(scen(0), "muks", 10, n_reps=0)


def test_detection_rate_reproducible():
    a = detection_rate(scen(0.3), "mmd", 30, n_reps=5, seed=3, n_permutations=19)
    b = detection_rate(scen(0.3), "mmd", 30, n_reps=5, seed=3, n_permutations=19)
    assert a == b


def test_monitor_alarms_after_shift():
    rng = np.random.default_rng(0)
    m = Monitor(rng.normal(size=(300, 2)), method="muks", consecutive=2)
    for _ in range(5):
        m.update(rng.normal(size=(100, 2)), label="before")
    for _ in range(3):
        b = rng.normal(size=(100, 2))
        b[:, 0] += 1.5
        m.update(b, label="after")
    # alarm needs two consecutive rejections; it can include a chance rejection in batch 4
    assert m.first_alarm(start=5) in (5, 6)
    assert m.history[7]["alarm"]
    assert len(m.history) == 8 and m.history[0]["label"] == "before"


def test_monitor_validation():
    with pytest.raises(ValueError):
        Monitor(np.zeros((5, 2)), method="ks")
    with pytest.raises(ValueError):
        Monitor(np.zeros((5, 2)), consecutive=0)
    assert Monitor(np.zeros((5, 1))).first_alarm() is None


def test_subgroup_table():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    g = np.where(rng.random(400) < 0.5, "a", "b")
    s = y + rng.normal(0, np.where(g == "a", 0.3, 1.5))
    rows = subgroup_table(y, s, g, threshold=0.5, n_boot=100)
    names = [r["group"] for r in rows]
    assert names == ["all", "a", "b"]
    a, b = rows[1], rows[2]
    assert a["auroc"] > b["auroc"]
    assert a["auroc_ci"][0] <= a["auroc"] <= a["auroc_ci"][1]
    assert rows[0]["n"] == 400


def test_subgroup_table_single_class_and_errors():
    rows = subgroup_table([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.2], ["x", "x", "y", "y"], 0.5, n_boot=10)
    assert np.isnan(rows[1]["auroc"]) and np.isnan(rows[1]["specificity"])
    with pytest.raises(ValueError):
        subgroup_table([1, 0], [0.5], ["a", "b"], 0.5)
    with pytest.raises(ValueError):
        subgroup_table([2, 0], [0.5, 0.1], ["a", "b"], 0.5)
