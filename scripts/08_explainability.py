#!/usr/bin/env python
"""Explainability (fig7): SHAP for interpretable fused models.

The headline models compress high-dimensional embeddings with PCA, which has no readable meaning,
so explanations use interpretable fused models built from named features only:
  RFS:  stable original-image radiomics + BiomedCLIP concept scores (T) + pathways (G) + clinical (K)
  EGFR: stable original-image radiomics + concept scores (T) + clinical (K)
Their own cross-validated performance is reported with the explanation, so readers can see how
much accuracy the interpretable version keeps. SHAP values come from a model-agnostic permutation
explainer on the fitted pipeline (raw feature space).
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.feature_selection import VarianceThreshold  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from rg import stats as S  # noqa: E402
from rg.analysis import cohort_index, load_all, summarise_clf, write_json  # noqa: E402
from rg.modelling import CoxnetCV, CorrFilter, SurvPipeline, cv_classify, cv_survival, make_learner  # noqa: E402
from rg.utils import disk_cache, get_logger, load_config, n_cpus, seed_everything  # noqa: E402

log = get_logger("shap")


def interp_pre(colmap, cfg, corr=0.8):
    def p():
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("var", VarianceThreshold(1e-8)),
                         ("scale", StandardScaler()), ("corr", CorrFilter(corr))])
    return ColumnTransformer([(c, p(), cols) for c, cols in colmap.items()], remainder="drop")


def interp_features(blocks, codes, idx):
    parts, colmap = [], {}
    for c in codes:
        if c not in blocks:
            continue
        b = blocks[c].reindex(idx)
        if c == "R":
            b = b[[x for x in b.columns if not any(s in x for s in ("wavelet", "log-sigma", "log_sigma"))]]
        parts.append(b)
        colmap[c] = list(b.columns)
    return pd.concat(parts, axis=1), colmap


def shap_values(predict, X: pd.DataFrame, seed: int, max_bg=50):
    import shap

    bg = X.sample(min(max_bg, len(X)), random_state=seed)
    f = lambda a: predict(pd.DataFrame(a, columns=X.columns))  # noqa: E731
    expl = shap.explainers.Permutation(f, shap.maskers.Independent(bg.values, max_samples=max_bg), seed=seed)
    sv = expl(X.values, max_evals=2 * X.shape[1] + 1)
    return pd.DataFrame(sv.values, index=X.index, columns=X.columns)


def beeswarm(ax, sv: pd.DataFrame, X: pd.DataFrame, top=20, title=""):
    imp = sv.abs().mean().sort_values(ascending=False)[:top][::-1]
    rng = np.random.default_rng(0)
    for i, f in enumerate(imp.index):
        x = sv[f].values
        v = X[f].values.astype(float)
        z = (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
        ax.scatter(x, i + rng.uniform(-0.25, 0.25, len(x)), c=np.clip(z, -2, 2), cmap="coolwarm", s=8, alpha=0.8)
    ax.set_yticks(range(len(imp)))
    ax.set_yticklabels([f.split("_", 1)[1][:40] + f"  [{f[0]}]" for f in imp.index], fontsize=7)
    ax.axvline(0, c="grey", lw=0.8)
    ax.set_xlabel("SHAP value")
    ax.set_title(title, loc="left", fontweight="bold")


def tumour_panel(ax, nifti, pid, text):
    ct = sitk.GetArrayFromImage(sitk.ReadImage(str(nifti / f"{pid}_ct.nii.gz")))
    m = sitk.GetArrayFromImage(sitk.ReadImage(str(nifti / f"{pid}_mask.nii.gz"))) > 0
    z = int(np.argmax(m.sum(axis=(1, 2))))
    ax.imshow(np.clip((ct[z] + 1350) / 1500, 0, 1), cmap="gray")
    ax.contour(m[z], levels=[0.5], colors="yellow", linewidths=1)
    ax.set_axis_off()
    ax.set_title(text, fontsize=8, loc="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = cfg["modelling"]["seed"]
    seed_everything(seed)
    out = cfg["paths"]["results"] / "explainability"
    out.mkdir(parents=True, exist_ok=True)
    jobs = n_cpus()
    blocks, labels = load_all(cfg)
    summary = {}

    # ---------------- RFS
    codes = [c for c in ("R", "T", "G", "K") if c in blocks]
    idx = cohort_index(blocks, labels, codes, ["rfs_event", "rfs_days"])
    X, colmap = interp_features(blocks, codes, idx)
    ev, tm = labels.loc[idx, "rfs_event"].astype(int).values, labels.loc[idx, "rfs_days"].astype(float).values
    fac = lambda s: SurvPipeline(interp_pre(colmap, cfg), CoxnetCV(l1_ratio=0.5, seed=s))  # noqa: E731
    risk, _, _ = disk_cache("x_rfs_cv", (X, ev, tm, args.repeats, cfg["modelling"]),
                            lambda: cv_survival(fac, X, ev, tm, cfg, repeats=args.repeats, n_jobs=jobs))
    rm = np.nanmean(risk, 0)
    summary["rfs_interpretable_model"] = {"blocks": codes, "n": len(idx), "n_features": X.shape[1],
                                          "harrell_c": S.bootstrap_ci(S.harrell_c, ev, tm, rm, n_boot=1000)}
    model = fac(seed).fit(X, S.surv_array(ev, tm))
    sv_rfs = disk_cache("x_rfs_shap", (X, ev, tm, seed, cfg["modelling"]), lambda: shap_values(model.predict, X, seed))
    sv_rfs.to_csv(out / "shap_rfs.csv")
    blk_rfs = sv_rfs.abs().mean().groupby(lambda c: c[0]).sum()
    summary["rfs_shap_block_share"] = (blk_rfs / blk_rfs.sum()).to_dict()
    summary["rfs_top_features"] = sv_rfs.abs().mean().sort_values(ascending=False).head(15).to_dict()

    # ---------------- EGFR
    codes_e = [c for c in ("R", "T", "K") if c in blocks]
    idx_e = cohort_index(blocks, labels, codes_e, ["egfr"])
    Xe, cm_e = interp_features(blocks, codes_e, idx_e)
    ye = labels.loc[idx_e, "egfr"].astype(int).values
    fac_e = lambda s: Pipeline([("pre", interp_pre(cm_e, cfg)), ("clf", make_learner("lr", cfg, s))])  # noqa: E731
    oof = disk_cache("x_egfr_cv", (Xe, ye, args.repeats, cfg["modelling"]),
                     lambda: cv_classify(fac_e, Xe, ye, cfg, repeats=args.repeats, n_jobs=jobs))
    summary["egfr_interpretable_model"] = {"blocks": codes_e, "n": len(idx_e), **summarise_clf(ye, oof, n_boot=1000)}
    me = fac_e(seed).fit(Xe, ye)
    sv_e = disk_cache("x_egfr_shap", (Xe, ye, seed, cfg["modelling"]),
                      lambda: shap_values(lambda d: me.predict_proba(d)[:, 1], Xe, seed))
    sv_e.to_csv(out / "shap_egfr.csv")
    blk_e = sv_e.abs().mean().groupby(lambda c: c[0]).sum()
    summary["egfr_shap_block_share"] = (blk_e / blk_e.sum()).to_dict()
    summary["egfr_top_features"] = sv_e.abs().mean().sort_values(ascending=False).head(15).to_dict()
    write_json(summary, out / "explainability_summary.json")

    # ---------------- figure 7
    fig = plt.figure(figsize=(16, 12))
    gsp = fig.add_gridspec(2, 3, width_ratios=[1.2, 1.2, 0.8])
    beeswarm(fig.add_subplot(gsp[0, 0]), sv_rfs, X, 20, "a  RFS risk: SHAP (fused interpretable Cox)")
    beeswarm(fig.add_subplot(gsp[0, 1]), sv_e, Xe, 20, "b  EGFR: SHAP (imaging + clinical LR)")
    ax = fig.add_subplot(gsp[0, 2])
    share = pd.DataFrame({"RFS": blk_rfs / blk_rfs.sum(), "EGFR": blk_e / blk_e.sum()}).fillna(0)
    share.T.plot(kind="bar", stacked=True, ax=ax, colormap="tab10")
    ax.set_ylabel("Share of mean |SHAP|")
    ax.set_title("c  Contribution by block", loc="left", fontweight="bold")
    ax.legend(title="Block", fontsize=7)
    nifti = cfg["paths"]["processed"] / "nifti"
    order = np.argsort(rm)
    picks = [("Lowest risk", idx[order[0]]), ("Median risk", idx[order[len(order) // 2]]), ("Highest risk", idx[order[-1]])]
    T = blocks.get("T")
    for j, (lab, pid) in enumerate(picks):
        ax = fig.add_subplot(gsp[1, j])
        txt = f"d{j + 1}  {lab} ({pid})"
        if T is not None and pid in T.index:
            top = T.loc[pid].sort_values(ascending=False).head(3)
            txt += "\n" + ", ".join(f"{k[2:]} {v:+.1f}" for k, v in top.items())
        if (nifti / f"{pid}_ct.nii.gz").exists():
            tumour_panel(ax, nifti, pid, txt)
        else:
            ax.set_axis_off()
            ax.set_title(txt, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(cfg["paths"]["figures"] / f"fig7_explainability.{ext}", dpi=300)
    plt.close(fig)
    log.info("Explainability done: %s", {k: v for k, v in summary.items() if "top" not in k})


if __name__ == "__main__":
    main()
