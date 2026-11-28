"""Simulate post-deployment shifts: subgroup (population) shifts and acquisition shifts.

* :func:`subgroup_sample` draws a sample in which a binary subgroup has a chosen prevalence, as in
  the population shifts of Koch et al. (2024) (sex, ethnicity, co-morbidity).
* :func:`degrade_images` applies acquisition-like changes to images (blur, noise, brightness,
  contrast, down-sampling) at a chosen severity.
* :func:`flip_binary` perturbs binary answers (for example a questionnaire administered differently).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

IMAGE_SHIFTS = ("blur", "noise", "brightness", "contrast", "downsample")


def subgroup_sample(group, n: int, prevalence: float | None, rng=None, replace: bool = False) -> np.ndarray:
    """Indices of a sample of size ``n`` with ``prevalence`` share of ``group == 1``.

    ``prevalence=None`` draws a simple random sample (natural prevalence). Without replacement,
    a :class:`ValueError` is raised when a subgroup is too small for the request.
    """
    rng = np.random.default_rng(rng)
    g = np.asarray(group).astype(bool)
    if n < 1:
        raise ValueError("n must be >= 1")
    if prevalence is None:
        if not replace and n > len(g):
            raise ValueError(f"requested {n} from a pool of {len(g)}")
        return rng.choice(len(g), n, replace=replace)
    if not 0 <= prevalence <= 1:
        raise ValueError("prevalence must be in [0, 1]")
    n1 = int(round(n * prevalence))
    n0 = n - n1
    pos, neg = np.flatnonzero(g), np.flatnonzero(~g)
    for k, pool, name in ((n1, pos, "group==1"), (n0, neg, "group==0")):
        if k and len(pool) == 0:
            raise ValueError(f"{name} is empty")
        if not replace and k > len(pool):
            raise ValueError(f"requested {k} from {name} with {len(pool)} members")
    idx = np.r_[rng.choice(pos, n1, replace=replace) if n1 else np.array([], int),
                rng.choice(neg, n0, replace=replace) if n0 else np.array([], int)]
    return rng.permutation(idx.astype(int))


def degrade_images(images, kind: str, severity: float, rng=None) -> np.ndarray:
    """Return degraded copies of ``images`` (``(n, H, W)`` or ``(n, H, W, C)``, values in [0, 1]).

    ``severity`` meaning by ``kind``: blur = Gaussian sigma in pixels; noise = Gaussian SD;
    brightness = additive offset (may be negative); contrast = factor around the per-image mean
    (1 = unchanged);
    downsample = integer factor (down by area-mean, back up by nearest neighbour).
    Severity 0 (or 1 for contrast/downsample) returns an unchanged copy. Output is clipped to [0, 1].
    """
    rng = np.random.default_rng(rng)
    x = np.array(images, dtype=float, copy=True)
    if x.ndim not in (3, 4):
        raise ValueError("images must have shape (n, H, W) or (n, H, W, C)")
    if kind not in IMAGE_SHIFTS:
        raise ValueError(f"unknown kind {kind!r}; choose from {IMAGE_SHIFTS}")
    if severity < 0 and kind != "brightness":
        raise ValueError("severity must be >= 0 (brightness offsets may be negative)")
    if kind == "blur":
        if severity > 0:
            sig = (0, severity, severity) + ((0,) if x.ndim == 4 else ())
            x = ndimage.gaussian_filter(x, sigma=sig)
    elif kind == "noise":
        x = x + rng.normal(0.0, severity, size=x.shape)
    elif kind == "brightness":
        x = x + severity
    elif kind == "contrast":
        axes = tuple(range(1, x.ndim))
        mu = x.mean(axis=axes, keepdims=True)
        x = mu + severity * (x - mu)
    elif kind == "downsample":
        f = int(severity)
        if f != severity or f < 1:
            raise ValueError("downsample severity must be a positive integer")
        if f > 1:
            n, h, w = x.shape[:3]
            hh, ww = h // f * f, w // f * f
            core = x[:, :hh, :ww]
            shp = (n, hh // f, f, ww // f, f) + x.shape[3:]
            small = core.reshape(shp).mean(axis=(2, 4))
            up = np.repeat(np.repeat(small, f, axis=1), f, axis=2)
            x[:, :hh, :ww] = up
    return np.clip(x, 0.0, 1.0)


def flip_binary(x, columns, p: float, rng=None) -> np.ndarray:
    """Flip 0/1 values in the given column indices independently with probability ``p``."""
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    rng = np.random.default_rng(rng)
    a = np.array(x, dtype=float, copy=True)
    cols = list(columns)
    sub = a[:, cols]
    if not np.all(np.isin(sub, (0.0, 1.0))):
        raise ValueError("flip_binary columns must contain only 0/1")
    mask = rng.random(sub.shape) < p
    sub[mask] = 1.0 - sub[mask]
    a[:, cols] = sub
    return a


__all__ = ["IMAGE_SHIFTS", "degrade_images", "flip_binary", "subgroup_sample"]
