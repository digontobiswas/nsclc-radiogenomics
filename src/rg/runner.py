"""Experiment runner shared by the EGFR (classification) and RFS (survival) analyses:
model grids, ablations, robustness re-runs, permutation null and leave-one-site-out."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats as S
from .analysis import summarise_clf, summarise_surv
from .modelling import BLOCK_FILES, FUSION_VERSION, assemble, cv_classify, cv_survival, load_blocks, make_classifier, make_survival
from .utils import disk_cache, get_logger

log = get_logger("runner")


def variant_blocks(cfg, blocks):
    """Feature-set variants for ablation / robustness. Returns {variant_name: (code, DataFrame)}."""
    var = cfg["paths"]["features"] / "variants"
    out = {}
    spec = {
        # ablations
        "V_k1": ("V", "V_biomedclip_k1.csv"), "V_k5": ("V", "V_biomedclip_k5.csv"),
        "C_k1": ("C", "C_resnet50_k1.csv"), "C_k5": ("C", "C_resnet50_k5.csv"),
        "T_single_prompt": ("T", "T_concepts_single.csv"),
        "G_zscore": ("G", "G_pathways_zscore.csv"),
        # robustness (segmentation / seed perturbation)
        "V_erode": ("V", "V_biomedclip_erode.csv"), "V_dilate": ("V", "V_biomedclip_dilate.csv"),
        "C_erode": ("C", "C_resnet50_erode.csv"), "C_dilate": ("C", "C_resnet50_dilate.csv"),
        "T_erode": ("T", "T_concepts_erode.csv"), "T_dilate": ("T", "T_concepts_dilate.csv"),
        "F_shift+": ("F", "F_fmcib_shift+.csv"), "F_shift-": ("F", "F_fmcib_shift-.csv"),
    }
    for name, (code, fn) in spec.items():
        p = var / fn
        if p.exists() and code in blocks:
            b = load_blocks(var, codes=[code], overrides={code: p})
            if code in b:
                out[name] = (code, b[code])
    return out


ABLATION_NAMES = ["V_k1", "V_k5", "C_k1", "C_k5", "T_single_prompt", "G_zscore"]
ROBUST_NAMES = ["V_erode", "V_dilate", "C_erode", "C_dilate", "T_erode", "T_dilate", "F_shift+", "F_shift-"]


def _ver(fusion):
    """Extra cache-key part for fusions whose code changed (keeps old keys valid for the rest)."""
    v = FUSION_VERSION.get(fusion, 1)
    return () if v == 1 else (f"v{v}",)


class ClfExperiment:
    def __init__(self, cfg, blocks, y: pd.Series, n_jobs: int, repeats: int | None = None):
        self.cfg, self.blocks, self.y, self.n_jobs = cfg, blocks, y, n_jobs
        self.repeats = repeats or cfg["modelling"]["repeats"]
        self.idx = y.index
        self.oof: dict[str, np.ndarray] = {}
        self.rows: list[dict] = []

    def run(self, name, codes, learner="lr", fusion="early", blocks=None, record=True, **meta):
        blocks = blocks or self.blocks
        X, colmap = assemble(blocks, codes, self.idx)
        if not colmap:
            return None
        y = self.y.values.astype(int)
        cfg = self.cfg
        fac = lambda s: make_classifier(colmap, learner, fusion, cfg, s)  # noqa: E731
        oof = disk_cache(f"clf_{name}_{learner}_{fusion}",
                         (X, y, sorted(colmap.items()), learner, fusion, self.repeats, cfg["modelling"]) + _ver(fusion),
                         lambda: cv_classify(fac, X, y, cfg, repeats=self.repeats, n_jobs=self.n_jobs))
        key = f"{name}|{learner}|{fusion}"
        self.oof[key] = oof
        summ = summarise_clf(y, oof, n_boot=cfg["modelling"]["n_bootstrap"])
        row = {"model": name, "blocks": "+".join(colmap), "learner": learner, "fusion": fusion,
               "n": len(y), "n_pos": int(y.sum()), "n_features": X.shape[1], **meta, **summ}
        if record:
            self.rows.append(row)
        log.info("%-28s %-4s %-6s AUC %.3f (%.3f-%.3f)", name, learner, fusion, summ["auc_pooled"],
                 summ["auc_delong_lo"], summ["auc_delong_hi"])
        return row

    def mean_oof(self, key):
        return np.nanmean(self.oof[key], axis=0)

    def compare(self, a, b):
        y = self.y.values.astype(int)
        pa, pb = self.mean_oof(a), self.mean_oof(b)
        auc_a, auc_b, z, p = S.delong_test(y, pa, pb)
        d, lo, hi, pb_ = S.paired_bootstrap_diff(S.safe_auc, (y, pa), (y, pb), n_boot=self.cfg["modelling"]["n_bootstrap"])
        return {"model_a": a, "model_b": b, "auc_a": auc_a, "auc_b": auc_b, "delta": d, "delta_lo": lo,
                "delta_hi": hi, "delong_z": z, "delong_p": p, "boot_p": pb_}


class SurvExperiment:
    def __init__(self, cfg, blocks, event: pd.Series, time: pd.Series, n_jobs: int, repeats: int | None = None):
        self.cfg, self.blocks, self.n_jobs = cfg, blocks, n_jobs
        self.event, self.time = event.values.astype(int), time.values.astype(float)
        self.idx = event.index
        self.repeats = repeats or cfg["modelling"]["repeats"]
        self.risk: dict[str, np.ndarray] = {}
        self.surv: dict[str, np.ndarray] = {}
        self.grid = None
        self.rows: list[dict] = []

    def run(self, name, codes, fusion="early", blocks=None, record=True, **meta):
        blocks = blocks or self.blocks
        X, colmap = assemble(blocks, codes, self.idx)
        if not colmap:
            return None
        cfg = self.cfg
        fac = lambda s: make_survival(colmap, fusion, cfg, s)  # noqa: E731
        risk, Sp, grid = disk_cache(
            f"surv_{name}_{fusion}",
            (X, self.event, self.time, sorted(colmap.items()), fusion, self.repeats, cfg["modelling"]) + _ver(fusion),
            lambda: cv_survival(fac, X, self.event, self.time, cfg, repeats=self.repeats, n_jobs=self.n_jobs))
        self.grid = grid
        key = f"{name}|{fusion}"
        self.risk[key], self.surv[key] = risk, Sp
        summ = summarise_surv(self.event, self.time, risk, Sp, grid, cfg["modelling"]["survival_horizons_days"],
                              n_boot=cfg["modelling"]["n_bootstrap"])
        row = {"model": name, "blocks": "+".join(colmap), "fusion": fusion, "n": len(self.event),
               "events": int(self.event.sum()), "n_features": X.shape[1], **meta, **summ}
        if record:
            self.rows.append(row)
        log.info("%-28s %-6s C %.3f (%.3f-%.3f) IBS %s", name, fusion, summ["harrell_c_pooled"], summ["harrell_c_lo"],
                 summ["harrell_c_hi"], f"{summ.get('ibs', np.nan):.3f}")
        return row

    def mean_risk(self, key):
        return np.nanmean(self.risk[key], axis=0)

    def compare(self, a, b):
        ra, rb = self.mean_risk(a), self.mean_risk(b)
        e, t = self.event, self.time
        d, lo, hi, p = S.paired_bootstrap_diff(S.harrell_c, (e, t, ra), (e, t, rb),
                                               n_boot=self.cfg["modelling"]["n_bootstrap"])
        return {"model_a": a, "model_b": b, "c_a": S.harrell_c(e, t, ra), "c_b": S.harrell_c(e, t, rb),
                "delta": d, "delta_lo": lo, "delta_hi": hi, "boot_p": p}


def with_variant(blocks, code, df):
    b = dict(blocks)
    b[code] = df
    return b


def loso_feasible(sites: pd.Series, y: np.ndarray, min_n=15, min_pos=5):
    groups = sites.values
    ok = []
    for g in np.unique(groups):
        m = groups == g
        ok.append(m.sum() >= min_n and y[m].sum() >= min_pos and (1 - y[m]).sum() >= min_pos)
    return len(ok) >= 2 and all(ok)


__all__ = ["ClfExperiment", "SurvExperiment", "variant_blocks", "with_variant", "ABLATION_NAMES",
           "ROBUST_NAMES", "loso_feasible", "BLOCK_FILES"]
