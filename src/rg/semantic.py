"""Radiologist semantic labels used as reference for the zero-shot concept scores.

Sources:
  * Clinical CSV: %GG (ground-glass proportion, ordinal), pleural invasion (pathology; weak proxy).
  * Measured tumour volume from the masks (reference for "large_mass").
  * AIM XML annotations (if downloaded): every coded term per patient (codeMeaning values),
    mapped to concepts by keyword.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .omics import normalise_pid
from .utils import get_logger

log = get_logger("semantic")

CONCEPT_KEYWORDS = {
    "spiculation": ["spiculat"],
    "ground_glass": ["ground glass", "ground-glass", "ggo", "nonsolid", "non-solid", "part solid", "part-solid", "subsolid"],
    "lobulation": ["lobulat"],
    "irregular_shape": ["irregular"],
    "cavitation": ["cavit"],
    "calcification": ["calcif"],
    "air_bronchogram": ["bronchogram"],
    "necrosis_heterogeneity": ["necros", "heterogen"],
    "pleural_contact": ["pleura"],
    "vascular_convergence": ["vascular conver", "vessel conver"],
    "emphysema": ["emphysema"],
}

_PAT = re.compile(r'codeMeaning(?:\s*=\s*"([^"]+)"|\s+value\s*=\s*"([^"]+)")', re.I)
_PID = re.compile(r"(R01|AMC)[-_ ]?(\d{3})", re.I)


def parse_aim(aim_dir: Path) -> pd.DataFrame:
    files = list(Path(aim_dir).rglob("*.xml"))
    if not files:
        return pd.DataFrame()
    terms = defaultdict(set)
    for f in files:
        txt = f.read_text(encoding="utf-8", errors="ignore")
        m = _PID.search(f.name) or _PID.search(txt)
        if not m:
            continue
        pid = normalise_pid(m.group(0))
        for a, b in _PAT.findall(txt):
            t = (a or b).strip().lower()
            if t:
                terms[pid].add(t)
    log.info("AIM: %d files, %d patients", len(files), len(terms))
    rows = {}
    for pid, ts in terms.items():
        row = {}
        for concept, keys in CONCEPT_KEYWORDS.items():
            row[f"aim_{concept}"] = float(any(any(k in t for k in keys) for t in ts))
        rows[pid] = row
    df = pd.DataFrame(rows).T
    # drop concepts with no variation (all 0 or all 1)
    keep = [c for c in df.columns if 3 <= df[c].sum() <= len(df) - 3]
    all_terms = pd.Series([t for ts in terms.values() for t in ts]).value_counts()
    all_terms.to_csv(Path(aim_dir) / "aim_term_counts.csv")
    return df[keep]


def reference_labels(clin: pd.DataFrame, meta: pd.DataFrame, aim: pd.DataFrame) -> pd.DataFrame:
    ref = pd.DataFrame(index=clin.index.union(meta.index))
    ref["gg_ordinal"] = clin["gg_ordinal"]
    ref["gg_any"] = clin["gg_any"]
    ref["pleural_invasion"] = clin["pleural_invasion"]
    if "tumour_volume_ml" in meta:
        ref["tumour_volume_ml"] = meta["tumour_volume_ml"]
    if not aim.empty:
        ref = ref.join(aim, how="left")
    return ref


# concept -> list of (reference column, kind) pairs; kind = "binary" (AUC) or "ordinal" (Spearman)
CONCEPT_REFERENCES = {
    "ground_glass": [("gg_any", "binary"), ("gg_ordinal", "ordinal"), ("aim_ground_glass", "binary")],
    "large_mass": [("tumour_volume_ml", "ordinal")],
    "pleural_contact": [("pleural_invasion", "binary"), ("aim_pleural_contact", "binary")],
    **{c: [(f"aim_{c}", "binary")] for c in CONCEPT_KEYWORDS if c not in ("ground_glass", "pleural_contact")},
}
