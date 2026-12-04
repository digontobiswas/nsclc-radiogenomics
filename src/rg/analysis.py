"""Shared analysis helpers: feature-set definitions, cohorts, metric summaries, result writing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats as S
from .modelling import BLOCK_NAMES, load_blocks
from .utils import get_logger

log = get_logger("analysis")

# Feature sets named as in the manuscript.
FEATURE_SETS = {
    "K": ["K"], "R": ["R"], "F": ["F"], "C": ["C"], "V": ["V"], "T": ["T"], "G": ["G"],
    "V+T": ["V", "T"],
    "VO_imaging": ["R", "F"],            # vision-only imaging
    "VL_imaging": ["R", "F", "V", "T"],  # vision-language imaging
    "VO_full": ["R", "F", "G", "K"],     # vision-only full model
    "VL_full": ["R", "F", "V", "T", "G", "K"],  # vision-language full model
}
SET_LABELS = {
    "K": "Clinical (K)", "R": "Radiomics (R)", "F": "FMCIB (F)", "C": "ResNet-50 (C)",
    "V": "BiomedCLIP image (V)", "T": "BiomedCLIP concepts (T)", "G": "Pathways (G)", "V+T": "BiomedCLIP V+T",
    "VO_imaging": "Vision-only imaging (R+F)", "VL_imaging": "Vision-language imaging (R+F+V+T)",
    "VO_full": "Vision-only full (R+F+G+K)", "VL_full": "Vision-language full (R+F+V+T+G+K)",
}


def load_all(cfg, overrides=None):
    feat = cfg["paths"]["features"]
    icc_path = feat / "R_radiomics_icc.csv"
    icc = pd.read_csv(icc_path, index_col=0).iloc[:, 0] if icc_path.exists() else None
    blocks = load_blocks(feat, icc=icc, icc_thr=cfg["features"]["radiomics"]["icc_threshold"], overrides=overrides)
    labels = pd.read_csv(feat / "labels.csv", index_col=0)
    labels.index = labels.index.astype(str)
    log.info("Blocks available: %s", {k: v.shape for k, v in blocks.items()})
    return blocks, labels


def available_sets(blocks, names=None):
    out = {}
    for name, codes in FEATURE_SETS.items():
        if names and name not in names:
            continue
        have = [c for c in codes if c in blocks]
        if not have:
            continue
        if have != codes:
            log.warning("Set %s: missing blocks %s -> using %s", name, set(codes) - set(have), have)
        out[name] = have
    return out


def cohort_index(blocks, labels, need_blocks, label_cols):
    idx = labels.dropna(subset=label_cols).index
    for c in need_blocks:
        if c in blocks:
            idx = idx.intersection(blocks[c].dropna(how="all").index)
    return idx.sort_values()


def summarise_clf(y, oof, n_boot=2000, seed=0):
    """oof: repeats x n probabilities."""
    per_rep = np.array([S.safe_auc(y, o) for o in oof])
    p_mean = np.nanmean(oof, axis=0)
    auc, lo, hi = S.delong_ci(y, p_mean)
    _, blo, bhi = S.bootstrap_ci(S.safe_auc, y, p_mean, n_boot=n_boot, seed=seed, stratify=y)
    cal, _ = S.calibration_stats(y, p_mean)
    from sklearn.metrics import average_precision_score, balanced_accuracy_score

    return {
        "auc_mean_repeats": float(np.nanmean(per_rep)),
        "auc_sd_repeats": float(np.nanstd(per_rep)),
        "auc_pooled": auc, "auc_delong_lo": lo, "auc_delong_hi": hi,
        "auc_boot_lo": blo, "auc_boot_hi": bhi,
        "auprc": float(average_precision_score(y, p_mean)),
        "balanced_acc@0.5": float(balanced_accuracy_score(y, p_mean >= 0.5)),
        **cal,
    }


def summarise_surv(event, time, risk, Sprob, grid, horizons, n_boot=2000, seed=0):
    per_rep = np.array([S.harrell_c(event, time, r) for r in risk])
    r_mean = np.nanmean(risk, axis=0)
    c, lo, hi = S.bootstrap_ci(S.harrell_c, event, time, r_mean, n_boot=n_boot, seed=seed)
    out = {
        "harrell_c_mean_repeats": float(np.nanmean(per_rep)),
        "harrell_c_sd_repeats": float(np.nanstd(per_rep)),
        "harrell_c_pooled": c, "harrell_c_lo": lo, "harrell_c_hi": hi,
        "uno_c": S.uno_c(event, time, r_mean, tau=float(np.percentile(time, 85))),
    }
    out.update(S.td_auc(event, time, r_mean, horizons))
    sp = np.nanmean(Sprob, axis=0)
    if np.isfinite(sp).all():
        out["ibs"] = S.ibs(event, time, sp, grid)
        # null model IBS (Kaplan-Meier, same for everybody) for reference
        from lifelines import KaplanMeierFitter

        km = KaplanMeierFitter().fit(time, event)
        sk = np.tile(km.survival_function_at_times(grid).values, (len(time), 1))
        out["ibs_km_null"] = S.ibs(event, time, sk, grid)
    p_lr, _ = S.logrank_median_split(event, time, r_mean)
    out["logrank_p_median_split"] = p_lr
    return out


def write_json(obj, path: Path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=conv), encoding="utf-8")


def fmt_ci(est, lo, hi, d=3):
    if any(pd.isna(v) for v in (est, lo, hi)):
        return "NA"
    return f"{est:.{d}f} ({lo:.{d}f}-{hi:.{d}f})"


def block_label(code):
    return BLOCK_NAMES.get(code, code)
