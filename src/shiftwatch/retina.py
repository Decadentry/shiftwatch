"""RetinaMNIST (MedMNIST v2/+) loader for the imaging demonstration.

RetinaMNIST is derived from the DeepDRiD challenge fundus images (diabetic-retinopathy grade 0-4),
distributed by MedMNIST (Yang et al., Sci Data 2023; Zenodo 10.5281/zenodo.10519652) under CC BY 4.0.
It is downloaded by scripts/download_retinamnist.py and never redistributed in this repository.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_retinamnist(path: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return ``{"train"|"val"|"test": (images float [0, 1] (n, 28, 28, 3), grades int (n,))}``."""
    d = np.load(Path(path))
    out = {}
    for split in ("train", "val", "test"):
        x = d[f"{split}_images"].astype(float) / 255.0
        y = d[f"{split}_labels"].ravel().astype(int)
        out[split] = (x, y)
    return out


def referable(grades) -> np.ndarray:
    """Referable diabetic retinopathy: grade 2 (moderate) or worse."""
    return (np.asarray(grades) >= 2).astype(int)


__all__ = ["load_retinamnist", "referable"]
