"""Download RetinaMNIST (28x28) from the MedMNIST+ Zenodo record into data/retina/.

Licence: CC BY 4.0 (MedMNIST+, Yang et al., Sci Data 2023, doi:10.1038/s41597-022-01721-8;
Zenodo doi:10.5281/zenodo.10519652; source images: DeepDRiD challenge). Cite both when you use it.
The file is downloaded, never redistributed in this repository.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/records/10519652/files/retinamnist.npz?download=1"


def main(out: str = "data/retina") -> int:
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "retinamnist.npz"
    if target.exists() and target.stat().st_size > 0:
        print(f"cached  {target}")
        return 0
    print(f"fetch   {URL}")
    with urllib.request.urlopen(URL, timeout=300) as r, open(target, "wb") as f:
        f.write(r.read())
    print("RetinaMNIST ready (CC BY 4.0).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
