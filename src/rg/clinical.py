"""Parse the NSCLC Radiogenomics clinical CSV into a tidy, analysis-ready table.

Column names in the TCIA file are long and have changed between versions, so every field is
found by case-insensitive keyword matching and reported in the log.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import get_logger

log = get_logger("clinical")


def _find(df: pd.DataFrame, *keys: str, exclude: tuple[str, ...] = ()) -> str | None:
    cols = list(df.columns)
    low = {c: re.sub(r"\s+", " ", str(c).lower()) for c in cols}
    for k in keys:
        k = k.lower()
        for c in cols:
            if k in low[c] and not any(e in low[c] for e in exclude):
                return c
    return None


def _yes_no(s: pd.Series, pos=("yes", "mutant", "mutation", "positive", "translocated", "present")) -> pd.Series:
    def f(v):
        if pd.isna(v):
            return np.nan
        t = str(v).strip().lower()
        if t in ("", "unknown", "not collected", "na", "n/a", "not recorded in database", "not assessed"):
            return np.nan
        if any(t.startswith(p) for p in pos):
            return 1.0
        if t.startswith(("no", "wild", "negative", "absent", "none")):
            return 0.0
        return np.nan
    return s.map(f)


def _stage_num(v) -> float:
    if pd.isna(v):
        return np.nan
    m = re.search(r"([0-4])", str(v))
    if str(v).strip().lower() in ("tis",):
        return 0.0
    return float(m.group(1)) if m else np.nan


GG_ORDER = {"0%": 0, ">0 - 25%": 1, "25 - 50%": 2, "50 - 75%": 3, "75 - < 100%": 4, "100%": 5}


def _gg_ordinal(v) -> float:
    if pd.isna(v):
        return np.nan
    t = str(v).strip()
    if t in GG_ORDER:
        return float(GG_ORDER[t])
    tl = t.lower().replace(" ", "")
    if tl in ("0%", "0"):
        return 0.0
    if tl.startswith(">0") or tl.startswith("0-25") or tl.startswith("<25"):
        return 1.0
    if tl.startswith("25"):
        return 2.0
    if tl.startswith("50"):
        return 3.0
    if tl.startswith("75"):
        return 4.0
    if tl.startswith("100"):
        return 5.0
    return np.nan


def load_clinical(clin_dir: Path) -> pd.DataFrame:
    files = sorted(Path(clin_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No clinical CSV in {clin_dir}")
    raw = pd.read_csv(files[0], dtype=str)
    log.info("Clinical CSV %s: %d rows, %d columns", files[0].name, *raw.shape)

    c_id = _find(raw, "case id", "patient id", "case_id") or raw.columns[0]
    out = pd.DataFrame(index=raw[c_id].astype(str).str.strip())
    out.index.name = "pid"
    R = raw.set_index(raw[c_id].astype(str).str.strip())

    def col(*keys, exclude=()):
        c = _find(raw, *keys, exclude=exclude)
        log.info("  %-22s <- %s", keys[0], c)
        return R[c] if c else pd.Series(np.nan, index=R.index)

    out["site"] = [p.split("-")[0] if "-" in p else "NA" for p in out.index]
    out["age"] = pd.to_numeric(col("age at histological diagnosis", "age"), errors="coerce")
    out["male"] = col("gender", "sex").str.lower().map({"male": 1.0, "female": 0.0})
    smk = col("smoking status").str.lower()
    out["smoking"] = smk.map(lambda v: "never" if isinstance(v, str) and "non" in v or v == "never"
                             else ("current" if isinstance(v, str) and "current" in v
                                   else ("former" if isinstance(v, str) and "former" in v else np.nan)))
    out["ever_smoker"] = out["smoking"].map({"never": 0.0, "former": 1.0, "current": 1.0})
    out["pack_years"] = pd.to_numeric(col("pack years"), errors="coerce")
    hist = col("histology", exclude=("grade",)).str.lower()
    out["histology"] = hist.map(lambda v: "adenocarcinoma" if isinstance(v, str) and "adeno" in v
                                else ("squamous" if isinstance(v, str) and "squamous" in v
                                      else ("other" if isinstance(v, str) else np.nan)))
    out["adeno"] = (out["histology"] == "adenocarcinoma").astype(float).where(out["histology"].notna())
    out["pT"] = col("pathological t stage").map(_stage_num)
    out["pN"] = col("pathological n stage").map(_stage_num)
    out["pM"] = col("pathological m stage").map(_stage_num)
    out["stage_advanced"] = ((out["pT"] >= 3) | (out["pN"] >= 1) | (out["pM"] >= 1)).astype(float)
    out.loc[out[["pT", "pN"]].isna().all(axis=1), "stage_advanced"] = np.nan
    out["grade"] = col("histopathological grade").map(_stage_num)
    out["lymphovascular"] = _yes_no(col("lymphovascular invasion"))
    out["pleural_invasion"] = _yes_no(col("pleural invasion"))
    out["egfr"] = _yes_no(col("egfr mutation status"))
    out["kras"] = _yes_no(col("kras mutation status"))
    out["alk"] = _yes_no(col("alk translocation status"))
    out["adjuvant"] = _yes_no(col("adjuvant treatment"))
    out["gg_ordinal"] = col("%gg", "ground glass", "gg").map(_gg_ordinal)
    out["gg_any"] = (out["gg_ordinal"] > 0).astype(float).where(out["gg_ordinal"].notna())

    # ---- outcomes (dates are shifted but internally consistent) ----
    d = lambda *k: pd.to_datetime(col(*k), errors="coerce")  # noqa: E731
    ct_date = d("ct date")
    rec_flag = _yes_no(col("recurrence", exclude=("location", "date")))
    rec_date = d("date of recurrence")
    last_alive = d("date of last known alive", "last known alive")
    status = col("survival status").str.lower()
    dead = status.map(lambda v: 1.0 if isinstance(v, str) and ("dead" in v or "deceased" in v)
                      else (0.0 if isinstance(v, str) and "alive" in v else np.nan))
    death_date = d("date of death")
    origin = ct_date
    if origin.isna().all():
        log.warning("CT date missing; using surgery-relative zero (Time to Death column) where possible")

    os_end = death_date.where(dead == 1, last_alive)
    out["os_event"] = dead
    out["os_days"] = (os_end - origin).dt.days
    rfs_event = ((rec_flag == 1) | (dead == 1)).astype(float)
    rfs_end = rec_date.where(rec_flag == 1, death_date.where(dead == 1, last_alive))
    # if recurrence date unknown but recurrence = yes, fall back to last follow-up (conservative)
    rfs_end = rfs_end.fillna(last_alive)
    out["rfs_event"] = rfs_event.where(rec_flag.notna() | dead.notna())
    out["rfs_days"] = (rfs_end - origin).dt.days
    out["recurrence"] = rec_flag
    for t in ("os", "rfs"):
        bad = out[f"{t}_days"] <= 0
        out.loc[bad, [f"{t}_days", f"{t}_event"]] = np.nan
    log.info("Clinical: %d patients, EGFR known %d (mut %d), RFS usable %d (events %d)",
             len(out), out["egfr"].notna().sum(), int(out["egfr"].sum()),
             out["rfs_days"].notna().sum(), int(out.loc[out["rfs_days"].notna(), "rfs_event"].sum()))
    return out


CLINICAL_MODEL_COLS = ["age", "male", "ever_smoker", "pack_years", "adeno", "pT", "pN", "grade"]
