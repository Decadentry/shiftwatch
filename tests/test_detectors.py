import numpy as np
import pytest
from scipy import stats

from shiftwatch.detectors import (
    ShiftResult,
    c2st_test,
    median_bandwidth,
    mmd_test,
    muks_test,
    run_test,
)


def gauss(n, d=3, shift=0.0, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, d))
    x[:, 0] += shift
    return x


@pytest.mark.parametrize("method", ["muks", "mmd", "c2st"])
def test_large_shift_detected(method):
    r = run_test(method, gauss(200, seed=1), gauss(200, shift=1.5, seed=2), rng=0)
    assert isinstance(r, ShiftResult)
    assert r.detected and r.p_value < 0.01


@pytest.mark.parametrize("method", ["muks", "mmd", "c2st"])
def test_false_alarm_rate_near_alpha(method):
    rng = np.random.default_rng(5)
    hits = sum(run_test(method, rng.normal(size=(60, 2)), rng.normal(size=(60, 2)), rng=rng,
                        **({"n_permutations": 99} if method == "mmd" else {})).detected
               for _ in range(200))
    # 200 replicates at alpha 0.05: expected 10; allow generous binomial range
    assert hits <= 22


def test_muks_matches_scipy_bonferroni():
    a, b = gauss(80, d=4, seed=3), gauss(90, d=4, shift=0.3, seed=4)
    r = muks_test(a, b)
    ps = [stats.ks_2samp(a[:, j], b[:, j]).pvalue for j in range(4)]
    assert r.p_value == pytest.approx(min(1.0, 4 * min(ps)))
    assert r.details["most_shifted_feature"] == int(np.argmin(ps))


def test_muks_constant_identical_feature():
    a = np.c_[np.ones(10), np.arange(10.0)]
    b = np.c_[np.ones(12), np.arange(12.0)]
    r = muks_test(a, b)
    assert r.details["per_feature_p"][0] == 1.0


def test_mmd_statistic_matches_naive():
    a, b = gauss(15, d=2, seed=6), gauss(12, d=2, shift=1, seed=7)
    h = 1.3
    r = mmd_test(a, b, bandwidth=h, standardize=False, n_permutations=5, rng=0)

    def k(x, y):
        return np.exp(-np.sum((x[:, None] - y[None]) ** 2, -1) / (2 * h * h))

    naive = k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean()
    assert r.statistic == pytest.approx(naive, rel=1e-10)


def test_mmd_pvalue_bounds_and_reproducible():
    a, b = gauss(30, seed=8), gauss(30, seed=9)
    r1 = mmd_test(a, b, n_permutations=49, rng=1)
    r2 = mmd_test(a, b, n_permutations=49, rng=1)
    assert 1 / 50 <= r1.p_value <= 1
    assert r1.p_value == r2.p_value


def test_median_bandwidth_positive_for_constant():
    assert median_bandwidth(np.zeros((5, 2))) == 1.0


def test_c2st_binomial_pvalue():
    r = c2st_test(gauss(100, seed=10), gauss(100, shift=2, seed=11), rng=0)
    k, n = r.details["n_correct"], r.details["n_holdout"]
    assert r.statistic == pytest.approx(k / n)
    assert r.p_value == pytest.approx(stats.binomtest(k, n, 0.5, alternative="greater").pvalue)


def test_c2st_custom_classifier_and_factory():
    from sklearn.tree import DecisionTreeClassifier

    a, b = gauss(80, seed=12), gauss(80, shift=2, seed=13)
    assert c2st_test(a, b, classifier=DecisionTreeClassifier(max_depth=3), rng=0).detected
    assert c2st_test(a, b, classifier=lambda: DecisionTreeClassifier(max_depth=3), rng=0).detected


def test_c2st_unequal_sizes_balanced():
    r = c2st_test(gauss(50, seed=14), gauss(200, seed=15), rng=0)
    assert (r.n_reference, r.n_test) == (50, 200)
    assert r.details["n_used_per_sample"] == 50


def test_one_dimensional_input_ok():
    r = muks_test(np.arange(20.0), np.arange(20.0) + 100)
    assert r.detected


@pytest.mark.parametrize("bad", [np.zeros((1, 2)), np.full((5, 2), np.nan), np.zeros((2, 2, 2))])
def test_input_validation(bad):
    with pytest.raises(ValueError):
        muks_test(bad, np.zeros((5, 2)))


def test_feature_mismatch():
    with pytest.raises(ValueError, match="feature mismatch"):
        mmd_test(np.zeros((5, 2)), np.zeros((5, 3)))


def test_bad_alpha_and_method():
    with pytest.raises(ValueError):
        muks_test(gauss(5), gauss(5), alpha=1.5)
    with pytest.raises(ValueError, match="unknown method"):
        run_test("ks", gauss(5), gauss(5))
    with pytest.raises(ValueError):
        mmd_test(gauss(5), gauss(5), n_permutations=0)
    with pytest.raises(ValueError):
        c2st_test(gauss(5), gauss(5), train_fraction=1.0)


def test_to_dict_has_detected():
    d = muks_test(gauss(10, seed=1), gauss(10, seed=2)).to_dict()
    assert set(d) >= {"method", "p_value", "detected", "details"}


def test_mmd_small_sample_exact_level():
    # with pooled standardisation the permutation test is exact even for tiny samples
    rng = np.random.default_rng(11)
    hits = sum(mmd_test(rng.normal(size=(8, 3)), rng.normal(size=(8, 3)), n_permutations=99,
                        rng=rng).detected for _ in range(300))
    assert hits <= 26  # expected 15 at alpha 0.05


def test_nan_bandwidth_and_zero_features_rejected():
    x = gauss(20)
    with pytest.raises(ValueError, match="bandwidth"):
        mmd_test(x, x, bandwidth=float("nan"))
    with pytest.raises(ValueError, match="no features"):
        muks_test(np.ones((5, 0)), np.ones((5, 0)))
