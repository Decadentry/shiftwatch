"""NHANES 2009-2014 oral-health analysis set for the dental demonstration.

Public-use files from the US National Center for Health Statistics (CDC/NCHS), public domain; use
scripts/download_nhanes.py. Per cycle: OHQ (oral-health questionnaire), OHXPER (full-mouth
periodontal exam), DEMO (demographics), DIQ (diabetes questionnaire).

Outcome: ``perio`` = 1 when the deepest probing depth is 4 mm or more (a CPITN-like code 3/4 proxy,
as in Decadentry/selectperio). Features: eight self-reported oral-health items and age. Subgroup
attributes (used to simulate shifts but *not* given to the detectors): sex, race/ethnicity,
self-reported diabetes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CYCLES: dict[str, str] = {"F": "2009-2010", "G": "2011-2012", "H": "2013-2014"}
FEATURES = ("q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "age")
RACE = {1: "mexican_american", 2: "other_hispanic", 3: "nh_white", 4: "nh_black", 5: "other"}


def _yes_no(x: pd.Series) -> pd.Series:
    return x.map({1.0: 1.0, 2.0: 0.0})


def recode_ohq(ohq: pd.DataFrame) -> pd.DataFrame:
    """Eight SROH items: q1 gum disease (y/n), q2 self-rated gum health (1-5), q3 loose teeth,
    q4 bone loss told, q5 tooth doesn't look right, q6 floss/other cleaning used, q7 days floss
    (0-7), q8 days mouthwash (0-7). Refused / don't know -> NaN."""
    r = ohq.round(0)
    out = pd.DataFrame({"SEQN": r["SEQN"].astype(int)})
    for q, col in (("q1", "OHQ835"), ("q3", "OHQ850"), ("q4", "OHQ855"), ("q5", "OHQ860"),
                   ("q6", "OHQ865")):
        out[q] = _yes_no(r[col])
    out["q2"] = r["OHQ845"].where(r["OHQ845"].between(1, 5))
    out["q7"] = r["OHQ870"].where(r["OHQ870"].between(0, 7))
    out["q8"] = r["OHQ875"].where(r["OHQ875"].between(0, 7))
    return out


def max_probing_depth(per: pd.DataFrame) -> pd.Series:
    """Deepest valid probing depth (mm) per person (pocket-depth columns OHXxxPCx; 99 = missing)."""
    cols = [c for c in per.columns if len(c) == 8 and c.startswith("OHX") and c[5:7] == "PC"]
    v = per[cols].round(0)
    return v.where(v < 99).max(axis=1, skipna=True)


def build_cycle(raw_dir: str | Path, letter: str) -> pd.DataFrame:
    """Adults 30+ with a complete periodontal exam, all eight SROH items and diabetes status."""
    raw = Path(raw_dir)
    ohq = pd.read_sas(raw / f"OHQ_{letter}.xpt")
    per = pd.read_sas(raw / f"OHXPER_{letter}.xpt")
    demo = pd.read_sas(raw / f"DEMO_{letter}.xpt")
    diq = pd.read_sas(raw / f"DIQ_{letter}.xpt")
    per = per[per["OHDPDSTS"].round(0) == 1].copy()
    per["max_pd"] = max_probing_depth(per)
    per["SEQN"] = per["SEQN"].astype(int)
    d = pd.DataFrame({
        "SEQN": demo["SEQN"].astype(int),
        "age": demo["RIDAGEYR"].round(0),
        "female": demo["RIAGENDR"].round(0).map({1.0: 0.0, 2.0: 1.0}),
        "race": demo["RIDRETH1"].round(0).map(RACE),
    })
    dia = pd.DataFrame({"SEQN": diq["SEQN"].astype(int),
                        "diabetes": diq["DIQ010"].round(0).map({1.0: 1.0, 2.0: 0.0})})
    df = (recode_ohq(ohq).merge(d, on="SEQN").merge(dia, on="SEQN")
          .merge(per[["SEQN", "max_pd"]], on="SEQN"))
    df = df[df["age"] >= 30].dropna()
    df["perio"] = (df["max_pd"] >= 4).astype(int)
    df["nh_black"] = (df["race"] == "nh_black").astype(int)
    df["age65"] = (df["age"] >= 65).astype(int)
    df["cycle"] = CYCLES[letter]
    return df.reset_index(drop=True)


def build_cohort(raw_dir: str | Path, letters: str = "FGH") -> pd.DataFrame:
    """Concatenate :func:`build_cycle` over cycles."""
    return pd.concat([build_cycle(raw_dir, c) for c in letters], ignore_index=True)


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """The detector/model feature matrix (SROH items + age) as float array."""
    return df[list(FEATURES)].to_numpy(dtype=float)


__all__ = ["CYCLES", "FEATURES", "RACE", "build_cohort", "build_cycle", "feature_matrix",
           "max_probing_depth", "recode_ohq"]
