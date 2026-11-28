import numpy as np
import pytest

from shiftwatch.simulate import IMAGE_SHIFTS, degrade_images, flip_binary, subgroup_sample


def test_subgroup_sample_exact_prevalence():
    g = np.r_[np.ones(100), np.zeros(300)]
    idx = subgroup_sample(g, 80, 0.75, rng=0)
    assert len(idx) == 80 and len(set(idx)) == 80
    assert g[idx].mean() == pytest.approx(0.75)


def test_subgroup_sample_natural_and_extremes():
    g = np.r_[np.ones(10), np.zeros(10)]
    assert len(subgroup_sample(g, 5, None, rng=0)) == 5
    assert g[subgroup_sample(g, 10, 1.0, rng=0)].all()
    assert not g[subgroup_sample(g, 10, 0.0, rng=0)].any()


def test_subgroup_sample_errors_and_replace():
    g = np.r_[np.ones(3), np.zeros(30)]
    with pytest.raises(ValueError):
        subgroup_sample(g, 10, 0.8, rng=0)
    assert len(subgroup_sample(g, 10, 0.8, rng=0, replace=True)) == 10
    with pytest.raises(ValueError):
        subgroup_sample(g, 10, 1.2)
    with pytest.raises(ValueError):
        subgroup_sample(g, 0, 0.5)
    with pytest.raises(ValueError):
        subgroup_sample(np.zeros(5), 2, 0.5)
    with pytest.raises(ValueError):
        subgroup_sample(g, 100, None)


@pytest.mark.parametrize("kind", IMAGE_SHIFTS)
def test_degrade_identity_at_neutral_severity(kind):
    x = np.random.default_rng(0).random((4, 8, 8, 3))
    neutral = 1 if kind in ("contrast", "downsample") else 0
    out = degrade_images(x, kind, neutral, rng=0)
    assert out.shape == x.shape
    np.testing.assert_allclose(out, x)


def test_degrade_effects():
    x = np.random.default_rng(0).random((3, 8, 8))
    assert degrade_images(x, "blur", 1.0).std() < x.std()
    assert degrade_images(x, "brightness", -0.2).mean() < x.mean()
    assert degrade_images(x, "contrast", 0.5).std() < x.std()
    d = degrade_images(x, "downsample", 2)
    np.testing.assert_allclose(d[:, 0, 0], d[:, 1, 1])
    n = degrade_images(x, "noise", 0.1, rng=1)
    assert n.min() >= 0 and n.max() <= 1
    assert degrade_images(x, "blur", 1.0).shape == x.shape


def test_degrade_errors():
    x = np.zeros((2, 4, 4))
    with pytest.raises(ValueError):
        degrade_images(x, "rotate", 1)
    with pytest.raises(ValueError):
        degrade_images(x, "blur", -1)
    with pytest.raises(ValueError):
        degrade_images(x, "downsample", 1.5)
    with pytest.raises(ValueError):
        degrade_images(np.zeros((4, 4)), "blur", 1)


def test_flip_binary():
    x = np.c_[np.zeros(1000), np.full(1000, 5.0)]
    f = flip_binary(x, [0], 0.2, rng=0)
    assert 0.15 < f[:, 0].mean() < 0.25
    np.testing.assert_array_equal(f[:, 1], 5.0)
    np.testing.assert_array_equal(x[:, 0], 0.0)  # input unchanged
    with pytest.raises(ValueError):
        flip_binary(x, [1], 0.1)
    with pytest.raises(ValueError):
        flip_binary(x, [0], 2)
