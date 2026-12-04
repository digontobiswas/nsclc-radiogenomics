#!/usr/bin/env python
"""Collect everything into manuscript tables/figures and one summary.

  Table 1  cohort characteristics                    results/tables/table1_cohort.csv
  Table 5  ablation deltas (EGFR AUC, RFS C)         results/tables/table5_ablation.csv
  Table 7  robustness                                results/tables/table7_robustness.csv
  fig1_architecture, fig2_cohort_flow, fig6_ablation (300 dpi PNG + PDF)
  results/RESULTS.md + results/results_summary.json  (numbers for the manuscript, feasibility flags)
Tables 2, 3, 4, 6 are copied into results/tables/ from the analysis folders.
"""
from __future__ import annotations

import argparse
import json
import shutil

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from scipy import stats as ss  # noqa: E402

from rg.analysis import fmt_ci, write_json  # noqa: E402
from rg.utils import get_logger, load_config, read_table  # noqa: E402

log = get_logger("report")


def _md(d):
    try:
        return d.round(3).to_markdown(index=False)
    except ImportError:
        return "```\n" + d.round(3).to_string(index=False) + "\n```"


def jload(p):
    return json.loads(p.read_text()) if p.exists() else {}


def table1(labels, cohorts: dict[str, pd.Index]):
    rows = []

    def add(var, fn):
        r = {"variable": var}
        for name, idx in cohorts.items():
            r[name] = fn(labels.loc[labels.index.intersection(idx)])
        rows.append(r)

    add("N", lambda d: str(len(d)))
    add("Age, median (IQR)", lambda d: f"{d.age.median():.0f} ({d.age.quantile(.25):.0f}-{d.age.quantile(.75):.0f})")
    add("Male, n (%)", lambda d: f"{int(d.male.sum())} ({100 * d.male.mean():.0f}%)")
    for s in ("never", "former", "current"):
        add(f"Smoking {s}, n (%)", lambda d, s=s: f"{int((d.smoking == s).sum())} ({100 * (d.smoking == s).mean():.0f}%)")
    for h in ("adenocarcinoma", "squamous", "other"):
        add(f"Histology {h}, n (%)", lambda d, h=h: f"{int((d.histology == h).sum())} ({100 * (d.histology == h).mean():.0f}%)")
    for t in (1, 2, 3, 4):
        add(f"pT{t}, n", lambda d, t=t: str(int((d.pT == t).sum())))
    add("pN+ , n (%)", lambda d: f"{int((d.pN >= 1).sum())} ({100 * (d.pN >= 1).mean():.0f}%)")
    add("EGFR mutant / wild-type / unknown", lambda d: f"{int((d.egfr == 1).sum())} / {int((d.egfr == 0).sum())} / {int(d.egfr.isna().sum())}")
    add("KRAS mutant / wild-type / unknown", lambda d: f"{int((d.kras == 1).sum())} / {int((d.kras == 0).sum())} / {int(d.kras.isna().sum())}")
    add("Recurrence or death events", lambda d: f"{int(d.rfs_event.sum())}")
    add("Deaths", lambda d: f"{int(d.os_event.sum())}")
    add("Follow-up, median days (reverse KM)", lambda d: _reverse_km(d))
    add("Adjuvant therapy, n (%)", lambda d: f"{int(d.adjuvant.sum())} ({100 * d.adjuvant.mean():.0f}%)")
    return pd.DataFrame(rows)


def _reverse_km(d):
    from lifelines import KaplanMeierFitter

    ok = d.rfs_days.notna() & d.os_event.notna()
    if ok.sum() < 5:
        return "NA"
    km = KaplanMeierFitter().fit(d.loc[ok, "os_days"].fillna(d.loc[ok, "rfs_days"]), 1 - d.loc[ok, "os_event"])
    return f"{km.median_survival_time_:.0f}"


def architecture(fig_path):
    fig, ax = plt.subplots(figsize=(16, 8.5))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    def box(x, y, w, h, text, fc, fs=9, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15", fc=fc, ec="#333", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True,
                fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.2, color="#444"))

    # inputs
    box(0.2, 6.6, 2.4, 1.4, "Pre-operative CT\n+ radiologist SEG mask\n(TCIA NSCLC Radiogenomics)", "#dbe9f6", 8.5)
    box(0.2, 3.9, 2.4, 1.4, "Tumour RNA-seq\n(GEO GSE103584)", "#e3f1df", 8.5)
    box(0.2, 1.2, 2.4, 1.4, "Clinical data\nEGFR/KRAS, TNM,\nrecurrence, survival", "#fbe5d6", 8.5)
    # preprocessing
    box(3.1, 6.6, 2.2, 1.4, "1 mm iso resampling\nROI crop, k largest\naxial slices / 3D patch", "#f2f2f2", 8)
    # imaging models
    ys = [8.0, 6.9, 5.8, 4.7]
    models = [("R  PyRadiomics (IBSI)\nshape, texture, wavelet, LoG", "#c6dbef"),
              ("F  FMCIB 3D CT foundation\nmodel (4096-d, optional)", "#c6dbef"),
              ("C  ResNet-50 (ImageNet)\n2D vision-only control", "#c6dbef"),
              ("V  BiomedCLIP image encoder\n(ViT-B/16, 512-d)", "#d9c3e6")]
    for (t, c), y in zip(models, ys):
        box(5.8, y - 0.45, 2.8, 0.9, t, c, 8)
        arrow(5.3, 7.3, 5.8, y)
    box(5.8, 3.1, 2.8, 0.9, "T  Zero-shot concept scores\n(PubMedBERT text prompts)", "#d9c3e6", 8)
    arrow(7.2, 4.25, 7.2, 4.0)
    box(5.8, 1.6, 2.8, 1.0, "G  ssGSEA Hallmark (50)\n+ MCP-counter cells", "#c7e9c0", 8)
    box(5.8, 0.3, 2.8, 0.9, "K  Clinical covariates", "#fdd0a2", 8)
    arrow(2.6, 7.3, 3.1, 7.3)
    arrow(2.6, 4.6, 5.8, 2.1)
    arrow(2.6, 1.9, 5.8, 0.75)
    # fusion
    box(9.3, 5.4, 2.9, 2.2, "Feature sets\nVision-only: R+F(+G+K)\nVision-language:\nR+F+V+T(+G+K)", "#fff2cc", 8.5, True)
    box(9.3, 2.0, 2.9, 2.6, "Fusion\nearly (concatenate)\nlate (average risks)\nstacking (meta-learner)\n\nNested 5-fold CV x10\n(in-fold scaling, |r|>0.9 filter, PCA)", "#fff2cc", 8)
    for y in ys + [3.55, 2.1, 0.75]:
        arrow(8.6, y, 9.3, 4.6 if y < 4 else 6.3)
    arrow(10.75, 5.4, 10.75, 4.6)
    # outputs
    box(12.8, 7.0, 3.0, 1.3, "Aim 1  Radiogenomic map\nconcepts/radiomics x pathways\n(Spearman, BH-FDR, permutation)", "#e2f0d9", 8)
    box(12.8, 5.2, 3.0, 1.3, "Concept validation\nvs radiologist labels\n(AUC, DeLong)", "#e2f0d9", 8)
    box(12.8, 3.4, 3.0, 1.3, "Aim 2  EGFR mutation\nLR / RF / SVM, ensembles\nAUC, DeLong, calibration, DCA", "#e2f0d9", 8)
    box(12.8, 1.6, 3.0, 1.3, "Aim 3  Recurrence-free survival\nCoxnet; Harrell/Uno C, tdAUC,\nIBS, KM, multivariable Cox", "#e2f0d9", 8)
    box(12.8, 0.1, 3.0, 1.0, "SHAP explanations,\nablations, robustness", "#e2f0d9", 8)
    for y in (7.65, 5.85):
        arrow(12.2, 6.5, 12.8, y)
    for y in (4.05, 2.25, 0.6):
        arrow(12.2, 3.3, 12.8, y)
    ax.set_title("Study pipeline: pretrained vision and vision-language CT models integrated with transcriptomics",
                 fontsize=12, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(fig_path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def cohort_flow(flow: dict, fig_path):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.axis("off")
    items = [("Clinical records", flow.get("clinical")), ("CT with tumour segmentation", flow.get("ct_mask")),
             ("+ RNA-seq", flow.get("ct_mask_rna")), ("+ EGFR status (EGFR cohort)", flow.get("ct_mask_egfr")),
             ("+ RNA-seq + follow-up (RFS cohort)", flow.get("ct_mask_rna_rfs"))]
    for i, (t, n) in enumerate(items):
        y = 0.9 - i * 0.19
        ax.add_patch(FancyBboxPatch((0.15, y - 0.06), 0.7, 0.11, boxstyle="round,pad=0.01", fc="#dbe9f6", ec="#333",
                                    transform=ax.transAxes))
        ax.text(0.5, y, f"{t}\nn = {n}", ha="center", va="center", transform=ax.transAxes, fontsize=10)
        if i:
            ax.annotate("", xy=(0.5, y + 0.05), xytext=(0.5, y + 0.13), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>"))
    for ext in ("png", "pdf"):
        fig.savefig(fig_path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    R, F = cfg["paths"]["results"], cfg["paths"]["figures"]
    T = R / "tables"
    T.mkdir(exist_ok=True)
    feat = cfg["paths"]["features"]
    labels = read_table(feat / "labels.csv")
    flags = {}

    # ---- Table 1
    egfr_oof = R / "egfr" / "egfr_oof_mean_probabilities.csv"
    rfs_oof = R / "rfs" / "rfs_oof_mean_risk.csv"
    cohorts = {"All with clinical data": labels.index}
    for name, p in (("EGFR cohort", egfr_oof), ("RFS cohort", rfs_oof)):
        if p.exists():
            cohorts[name] = read_table(p).index
    t1 = table1(labels, cohorts)
    t1.to_csv(T / "table1_cohort.csv", index=False)

    # ---- copy Tables 2/3/4/6
    copies = {"aim1/table2_concept_validation.csv": "table2_concept_validation.csv",
              "egfr/table3_egfr.csv": "table3_egfr.csv", "egfr/egfr_comparisons.csv": "table3b_egfr_comparisons.csv",
              "rfs/table4_rfs.csv": "table4_rfs.csv", "rfs/rfs_comparisons.csv": "table4b_rfs_comparisons.csv",
              "rfs/table6_multivariable_cox_rfs.csv": "table6_multivariable_cox.csv",
              "rfs/table6_ph_assumption_rfs.csv": "table6b_ph_assumption.csv"}
    for src, dst in copies.items():
        if (R / src).exists():
            shutil.copy(R / src, T / dst)

    # ---- Table 5 + 7
    ab = [pd.read_csv(p) for p in (R / "egfr" / "egfr_ablation_robustness.csv", R / "rfs" / "rfs_ablation_robustness.csv") if p.exists()]
    ab = pd.concat(ab, ignore_index=True) if ab else pd.DataFrame()
    if not ab.empty:
        ab["kind"] = ab["kind"].fillna("ablation")
        t5 = ab[ab["kind"] == "ablation"].copy()
        # add VL vs VO comparisons as the headline ablation (language components removed)
        for task, p, metric in (("EGFR", R / "egfr" / "egfr_comparisons.csv", "AUC"), ("RFS", R / "rfs" / "rfs_comparisons.csv", "C-index")):
            if p.exists():
                c = pd.read_csv(p)
                c = c[c.model_a.str.startswith("VL") & c.model_b.str.startswith("VO")]
                for _, r in c.iterrows():
                    t5 = pd.concat([t5, pd.DataFrame([{
                        "task": task, "ablation": f"remove language (V,T): {r.model_b}", "reference": r.model_a,
                        "metric": metric, "kind": "ablation",
                        "value": r.get("auc_b", r.get("c_b")), "ref_value": r.get("auc_a", r.get("c_a")),
                        "delta": -r.delta, "delta_lo": -r.delta_hi, "delta_hi": -r.delta_lo,
                        "p": r.get("delong_p", r.get("boot_p"))}])], ignore_index=True)
        t5.to_csv(T / "table5_ablation.csv", index=False)
        t7 = ab[ab["kind"] == "robustness"].copy()
    else:
        t5, t7 = pd.DataFrame(), pd.DataFrame()
    rob_extra = []
    icc_p = feat / "R_radiomics_icc.csv"
    if icc_p.exists():
        icc = pd.read_csv(icc_p, index_col=0).iloc[:, 0]
        rob_extra.append({"task": "features", "ablation": "radiomics ICC(2,1) erode/dilate 1 mm", "metric": "share ICC>=0.75",
                          "value": float((icc >= cfg['features']['radiomics']['icc_threshold']).mean()),
                          "kind": "robustness", "reference": f"{len(icc)} original features"})
    cic = R / "aim1" / "concept_icc_mask_perturbation.csv"
    if cic.exists():
        c = pd.read_csv(cic, index_col=0).iloc[:, 0]
        rob_extra.append({"task": "features", "ablation": "concept-score ICC(2,1) erode/dilate 2 mm", "metric": "median ICC",
                          "value": float(c.median()), "kind": "robustness", "reference": f"min {c.min():.2f}, max {c.max():.2f}"})
    for task, p, key in (("EGFR", R / "egfr" / "egfr_permutation.json", "observed_auc"),
                         ("RFS", R / "rfs" / "rfs_permutation.json", "observed_c")):
        for m, v in jload(p).items():
            rob_extra.append({"task": task, "ablation": f"label permutation null ({v['B']} perms)", "reference": m,
                              "metric": "p_perm", "value": v["p_perm"], "ref_value": v[key], "kind": "robustness",
                              "delta": v[key] - v["null_mean"]})
    for task, p in (("EGFR", R / "egfr" / "egfr_loso.json"), ("RFS", R / "rfs" / "rfs_loso.json")):
        j = jload(p)
        if j:
            rob_extra.append({"task": task, "ablation": "leave-one-site-out", "metric": "feasible",
                              "value": float(j.get("feasible", False)), "reference": j.get("reason", json.dumps(j)[:200]),
                              "kind": "robustness"})
            flags[f"loso_{task}"] = j.get("feasible", False)
    t3p, t4p = R / "egfr" / "table3_egfr.csv", R / "rfs" / "table4_rfs.csv"
    if t3p.exists():
        t3 = pd.read_csv(t3p)
        for _, r in t3[(t3.learner == "lr") & (t3.fusion == "early")].iterrows():
            rob_extra.append({"task": "EGFR", "ablation": "CV seed variability (SD over repeats)", "reference": r.model,
                              "metric": "AUC SD", "value": r.auc_sd_repeats, "kind": "robustness"})
    if t4p.exists():
        t4 = pd.read_csv(t4p)
        for _, r in t4[t4.fusion == "early"].iterrows():
            rob_extra.append({"task": "RFS", "ablation": "CV seed variability (SD over repeats)", "reference": r.model,
                              "metric": "C SD", "value": r.harrell_c_sd_repeats, "kind": "robustness"})
    t7 = pd.concat([t7, pd.DataFrame(rob_extra)], ignore_index=True)
    t7.to_csv(T / "table7_robustness.csv", index=False)

    # ---- fig6 ablation
    if not t5.empty:
        tasks = list(dict.fromkeys(t5.task))
        fig, axes = plt.subplots(1, len(tasks), figsize=(7 * len(tasks), 0.35 * t5.groupby("task").size().max() + 2))
        axes = np.atleast_1d(axes)
        for ax, task in zip(axes, tasks):
            d = t5[t5.task == task].reset_index(drop=True)
            yy = np.arange(len(d))
            cols = ["#d62728" if lo > 0 or hi < 0 else "#7f7f7f" for lo, hi in zip(d.delta_lo, d.delta_hi)]
            ax.errorbar(d.delta, yy, xerr=[d.delta - d.delta_lo, d.delta_hi - d.delta], fmt="none", ecolor=cols)
            ax.scatter(d.delta, yy, c=cols, zorder=3)
            ax.axvline(0, c="k", lw=0.8)
            ax.set_yticks(yy)
            ax.set_yticklabels([f"{a}  (vs {r})" for a, r in zip(d.ablation, d.reference)], fontsize=7)
            ax.set_xlabel(f"Delta {d.metric.iloc[0]} (95% bootstrap CI)")
            ax.set_title(f"{'ab'[tasks.index(task)]}  {task}", loc="left", fontweight="bold")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(F / f"fig6_ablation.{ext}", dpi=300)
        plt.close(fig)

    architecture(F / "fig1_architecture")
    flow = jload(R / "cohort_flow.json")
    if flow:
        cohort_flow(flow, F / "fig2_cohort_flow")

    # ---- summary for manuscript
    summ = {"cohort_flow": flow, "feasibility_flags": flags}
    feat_avail = {c: (feat / f).exists() for c, f in
                  {"R": "R_radiomics.csv", "F": "F_fmcib.csv", "V": "V_biomedclip.csv", "T": "T_concepts.csv",
                   "C": "C_resnet50.csv", "G": "G_pathways.csv", "K": "K_clinical.csv"}.items()}
    summ["feature_sets_available"] = feat_avail
    md = ["# Results summary (auto-generated)", "", f"Cohort flow: {flow}", f"Feature blocks present: {feat_avail}", ""]
    if t3p.exists():
        t3 = pd.read_csv(t3p)
        best = t3.sort_values("auc_pooled", ascending=False).head(8)
        md += ["## EGFR (Table 3, top 8)", "", "| model | learner | fusion | AUC (95% CI) | Brier | slope |", "|---|---|---|---|---|---|"]
        md += [f"| {r.model} | {r.learner} | {r.fusion} | {fmt_ci(r.auc_pooled, r.auc_delong_lo, r.auc_delong_hi)} | "
               f"{r.brier:.3f} | {r.cal_slope:.2f} |" for _, r in best.iterrows()]
        summ["egfr_top"] = best.to_dict(orient="records")
    if t4p.exists():
        t4 = pd.read_csv(t4p)
        best = t4.sort_values("harrell_c_pooled", ascending=False)
        md += ["", "## RFS (Table 4)", "", "| model | fusion | Harrell C (95% CI) | Uno C | IBS | log-rank p |", "|---|---|---|---|---|---|"]
        md += [f"| {r.model} | {r.fusion} | {fmt_ci(r.harrell_c_pooled, r.harrell_c_lo, r.harrell_c_hi)} | {r.uno_c:.3f} | "
               f"{r.get('ibs', np.nan):.3f} | {r.logrank_p_median_split:.3g} |" for _, r in best.iterrows()]
        summ["rfs_all"] = best.to_dict(orient="records")
    for name, p in (("EGFR comparisons", R / "egfr" / "egfr_comparisons.csv"), ("RFS comparisons", R / "rfs" / "rfs_comparisons.csv"),
                    ("Concept validation (Table 2)", R / "aim1" / "table2_concept_validation.csv"),
                    ("Multivariable Cox (Table 6)", R / "rfs" / "table6_multivariable_cox_rfs.csv")):
        if p.exists():
            d = pd.read_csv(p)
            md += ["", f"## {name}", "", _md(d)]
            summ[name] = d.to_dict(orient="records")
    for name, p in (("aim1", R / "aim1" / "aim1_summary.json"), ("explainability", R / "explainability" / "explainability_summary.json"),
                    ("egfr_permutation", R / "egfr" / "egfr_permutation.json"), ("rfs_permutation", R / "rfs" / "rfs_permutation.json")):
        summ[name] = jload(p)
        md += ["", f"## {name}", "", "```", json.dumps(summ[name], indent=1, default=str)[:4000], "```"]
    write_json(summ, R / "results_summary.json")
    (R / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    log.info("Report written: %s", R / "RESULTS.md")


if __name__ == "__main__":
    main()
