#!/usr/bin/env python
"""Aim 1: (a) zero-shot concept validation against radiologist/pathology/measured references
(Table 2), (b) language-grounded radiogenomic map: concept scores and stable radiomics vs Hallmark
/ MCP-counter scores (Spearman, BH-FDR, permutation null). Figure: fig3_concepts_radiogenomic_map.
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import mannwhitneyu, spearmanr  # noqa: E402

from rg import stats as S  # noqa: E402
from rg.analysis import cohort_index, load_all, write_json  # noqa: E402
from rg.features.radiomics_ext import icc_table  # noqa: E402
from rg.modelling import CorrFilter, cv_classify, make_classifier  # noqa: E402
from rg.semantic import CONCEPT_REFERENCES  # noqa: E402
from rg.utils import get_logger, load_config, n_cpus, read_table  # noqa: E402

log = get_logger("aim1")


def stars(q: pd.DataFrame) -> pd.DataFrame:
    return q.apply(lambda col: col.map(lambda v: "**" if v < 0.05 else ("*" if v < 0.1 else "")))


def spearman_matrix(A: pd.DataFrame, B: pd.DataFrame):
    idx = A.index.intersection(B.index)
    A, B = A.loc[idx], B.loc[idx]
    rho = pd.DataFrame(index=A.columns, columns=B.columns, dtype=float)
    p = rho.copy()
    for a in A.columns:
        for b in B.columns:
            ok = A[a].notna() & B[b].notna()
            if ok.sum() >= 10:
                r, pv = spearmanr(A.loc[ok, a], B.loc[ok, b])
                rho.loc[a, b], p.loc[a, b] = r, pv
    q = pd.DataFrame(S.fdr_bh(p.values.ravel()).reshape(p.shape), index=p.index, columns=p.columns)
    return rho, p, q


def perm_null_sig_count(A, B, q_thr, B_perm, seed):
    """How many FDR-significant pairs would arise if imaging and genomics were unrelated."""
    rng = np.random.default_rng(seed)
    idx = A.index.intersection(B.index)
    A, B = A.loc[idx].rank().values, B.loc[idx].rank().values
    A = (A - np.nanmean(A, 0)) / np.nanstd(A, 0)
    counts = []
    from scipy.stats import t as tdist

    n = len(idx)
    for _ in range(B_perm):
        Bp = B[rng.permutation(n)]
        Bp = (Bp - np.nanmean(Bp, 0)) / np.nanstd(Bp, 0)
        r = np.nan_to_num(A).T @ np.nan_to_num(Bp) / n
        tstat = r * np.sqrt((n - 2) / np.clip(1 - r ** 2, 1e-12, None))
        pv = 2 * tdist.sf(np.abs(tstat), n - 2)
        counts.append(int((S.fdr_bh(pv.ravel()) < q_thr).sum()))
    return np.array(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--n-perm", type=int, default=1000)
    args = ap.parse_args()
    cfg = load_config(args.config)
    feat, res_dir, fig_dir = cfg["paths"]["features"], cfg["paths"]["results"] / "aim1", cfg["paths"]["figures"]
    res_dir.mkdir(exist_ok=True, parents=True)
    var = feat / "variants"
    blocks, labels = load_all(cfg)
    T = blocks["T"]
    ref = read_table(feat / "semantic_reference.csv")
    reps = args.repeats or max(3, cfg["modelling"]["repeats"] // 2)
    jobs = n_cpus()
    seed = cfg["modelling"]["seed"]

    # ------------------------------------------------------------- Table 2: concept validation
    T_single = read_table(var / "T_concepts_single.csv") if (var / "T_concepts_single.csv").exists() else None
    rows = []
    for concept, refs in CONCEPT_REFERENCES.items():
        col = f"T_{concept}"
        if col not in T:
            continue
        for rcol, kind in refs:
            if rcol not in ref:
                continue
            idx = T.index.intersection(ref.index[ref[rcol].notna()])
            if len(idx) < 15:
                continue
            x, yv = T.loc[idx, col].values, ref.loc[idx, rcol].values
            row = {"concept": concept, "reference": rcol, "kind": kind, "n": len(idx)}
            if kind == "binary":
                y = yv.astype(int)
                if min(y.sum(), (1 - y).sum()) < 5:
                    continue
                row["n_pos"] = int(y.sum())
                row["auc_zero_shot"], row["auc_lo"], row["auc_hi"] = S.delong_ci(y, x)
                # Mann-Whitney U test is the exact test of AUC = 0.5
                row["p_vs_0.5"] = float(mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided").pvalue)
                if T_single is not None and col in T_single:
                    xs = T_single.reindex(idx)[col].values
                    a1, a2, z, p = S.delong_test(y, x, xs)
                    row.update(auc_single_prompt=a2, p_ensemble_vs_single=p)
                # supervised linear probes (5-fold CV) on embeddings: vision-language vs vision-only
                for code in ("V", "C", "R", "F"):
                    if code not in blocks:
                        continue
                    ii = idx.intersection(blocks[code].index)
                    Xb = blocks[code].loc[ii]
                    yy = ref.loc[ii, rcol].values.astype(int)
                    fac = lambda s, cm={code: list(Xb.columns)}: make_classifier(cm, "lr", "early", cfg, s)  # noqa: E731
                    oof = cv_classify(fac, Xb, yy, cfg, repeats=reps, n_jobs=jobs)
                    pm = np.nanmean(oof, 0)
                    row[f"auc_probe_{code}"], row[f"auc_probe_{code}_lo"], row[f"auc_probe_{code}_hi"] = S.delong_ci(yy, pm)
            else:
                r, p = spearmanr(x, yv)
                row.update(spearman_rho=float(r), p=float(p))
            rows.append(row)
    t2 = pd.DataFrame(rows)
    if not t2.empty:
        pcol = t2.get("p_vs_0.5", pd.Series(np.nan, index=t2.index)).fillna(t2.get("p", np.nan))
        t2["p_primary"] = pcol
        t2["q_fdr"] = S.fdr_bh(t2["p_primary"].values)
    t2.to_csv(res_dir / "table2_concept_validation.csv", index=False)
    log.info("Table 2:\n%s", t2.to_string())

    # concept robustness: ICC across mask perturbations
    vers = {"orig": T}
    for v in ("erode", "dilate"):
        p = var / f"T_concepts_{v}.csv"
        if p.exists():
            vers[v] = read_table(p)
    if len(vers) == 3:
        icc_T = icc_table(vers)
        icc_T.to_csv(res_dir / "concept_icc_mask_perturbation.csv")

    # ------------------------------------------------------------- radiogenomic map
    G = blocks["G"]
    rg_idx = T.index.intersection(G.index)
    rho_T, p_T, q_T = spearman_matrix(T.loc[rg_idx], G.loc[rg_idx])
    long = (rho_T.stack().rename("rho").to_frame().join(p_T.stack().rename("p")).join(q_T.stack().rename("q"))
            .reset_index().rename(columns={"level_0": "imaging", "level_1": "pathway"}))
    long["block"] = "T"
    # interpretable radiomics: original-image features, ICC-stable, decorrelated at |r|>0.7
    R = blocks.get("R")
    if R is not None:
        orig_cols = [c for c in R.columns if not any(s in c for s in ("wavelet", "log-sigma", "log_sigma"))]
        Ro = R.loc[R.index.intersection(rg_idx), orig_cols].dropna(axis=1)
        Z = (Ro - Ro.mean()) / Ro.std().replace(0, 1)
        keep = CorrFilter(0.7).fit(Z.values).keep_
        Ro = Ro.iloc[:, keep]
        rho_R, p_R, q_R = spearman_matrix(Ro, G)
        lr_ = (rho_R.stack().rename("rho").to_frame().join(p_R.stack().rename("p")).join(q_R.stack().rename("q"))
               .reset_index().rename(columns={"level_0": "imaging", "level_1": "pathway"}))
        lr_["block"] = "R"
        long = pd.concat([long, lr_])
    long.to_csv(res_dir / "radiogenomic_map_spearman.csv", index=False)

    q_thr = 0.1
    obs_T = int((q_T.values < q_thr).sum())
    null_T = perm_null_sig_count(T.loc[rg_idx], G.loc[rg_idx], q_thr, args.n_perm, seed)
    summary = {
        "n_radiogenomic": int(len(rg_idx)),
        "concept_x_pathway_pairs": int(q_T.size),
        "concept_x_pathway_sig_q<0.1": obs_T,
        "perm_null_mean_sig": float(null_T.mean()),
        "perm_p_global": float((1 + (null_T >= obs_T).sum()) / (1 + len(null_T))),
        "top_pairs": long.sort_values("p").head(15).to_dict(orient="records"),
    }
    if R is not None:
        obs_R = int((q_R.values < q_thr).sum())
        null_R = perm_null_sig_count(Ro, G.loc[Ro.index], q_thr, args.n_perm, seed + 1)
        summary.update({"radiomics_features_in_map": int(Ro.shape[1]), "radiomics_x_pathway_sig_q<0.1": obs_R,
                        "radiomics_perm_null_mean_sig": float(null_R.mean()),
                        "radiomics_perm_p_global": float((1 + (null_R >= obs_R).sum()) / (1 + len(null_R)))})
    write_json(summary, res_dir / "aim1_summary.json")
    log.info("Aim 1 summary: %s", {k: v for k, v in summary.items() if k != "top_pairs"})

    # ------------------------------------------------------------- figure 3
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.6], height_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, 0])
    if not t2.empty and "auc_zero_shot" in t2:
        b = t2[t2["kind"] == "binary"].copy()
        b["label"] = b["concept"] + " vs " + b["reference"]
        yy = np.arange(len(b))
        ax.errorbar(b["auc_zero_shot"], yy, xerr=[b["auc_zero_shot"] - b["auc_lo"], b["auc_hi"] - b["auc_zero_shot"]],
                    fmt="o", color="#1f77b4", label="Zero-shot (BiomedCLIP text)")
        for code, mk, colr in (("V", "s", "#2ca02c"), ("C", "^", "#d62728"), ("R", "D", "#9467bd")):
            if f"auc_probe_{code}" in b:
                ax.plot(b[f"auc_probe_{code}"], yy + 0.15, mk, color=colr, alpha=0.8, label=f"Linear probe {code}")
        ax.axvline(0.5, ls="--", c="grey")
        ax.set_yticks(yy)
        ax.set_yticklabels(b["label"], fontsize=8)
        ax.set_xlabel("AUC vs reference label")
        ax.legend(fontsize=7, loc="lower right")
    ax.set_title("a  Concept scores vs radiologist / pathology labels", loc="left", fontweight="bold")

    ax = fig.add_subplot(gs[0, 1])
    sig = stars(q_T)
    sns.heatmap(rho_T.astype(float), cmap="RdBu_r", center=0, vmin=-0.5, vmax=0.5, annot=sig, fmt="",
                ax=ax, cbar_kws={"label": "Spearman rho"}, xticklabels=True, yticklabels=True)
    ax.set_xticklabels([c.replace("G_", "") for c in rho_T.columns], fontsize=6, rotation=90)
    ax.set_yticklabels([c.replace("T_", "") for c in rho_T.index], fontsize=8)
    ax.set_title("b  Concepts x pathways (* q<0.1, ** q<0.05)",
                 loc="left", fontweight="bold")

    ax = fig.add_subplot(gs[1, :])
    if R is not None:
        top = q_R.min(axis=1).sort_values().index[:25]
        sigR = stars(q_R.loc[top])
        sns.heatmap(rho_R.loc[top].astype(float), cmap="RdBu_r", center=0, vmin=-0.5, vmax=0.5, annot=sigR,
                    fmt="", ax=ax, cbar_kws={"label": "Spearman rho"}, xticklabels=True, yticklabels=True)
        ax.set_xticklabels([c.replace("G_", "") for c in rho_R.columns], fontsize=6, rotation=90)
        ax.set_yticklabels([c.replace("R_", "") for c in top], fontsize=7)
    ax.set_title("c  Stable radiomics (top 25 by FDR) x pathways", loc="left", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig3_concepts_radiogenomic_map.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
