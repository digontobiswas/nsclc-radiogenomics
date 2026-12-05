#!/usr/bin/env python
"""Aim 2: EGFR mutation prediction (Table 3, fig4) + EGFR ablation/robustness rows.

Every feature set x learner (elastic-net LR, RF, RBF-SVM) with repeated nested CV; fusion
ensembles (soft vote, stacking); DeLong + paired bootstrap comparisons (Holm); calibration;
decision curves; permutation null; leave-one-site-out when feasible.
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from rg import stats as S  # noqa: E402
from rg.analysis import SET_LABELS, available_sets, cohort_index, load_all, write_json  # noqa: E402
from rg.modelling import assemble, cv_classify, make_classifier, permutation_null_clf  # noqa: E402
from rg.runner import ABLATION_NAMES, ROBUST_NAMES, ClfExperiment, loso_feasible, variant_blocks, with_variant  # noqa: E402
from rg.utils import disk_cache, get_logger, load_config, n_cpus, seed_everything  # noqa: E402

log = get_logger("egfr")
def _lab(k):
    m, _, f = k.split("|")
    return m if f == "early" else f"{m} ({f})"


MAIN = ["K", "R", "F", "C", "V", "T", "G", "V+T", "VO_imaging", "VL_imaging", "VO_full", "VL_full"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--learners", nargs="+", default=["lr", "rf", "svm"])
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["modelling"]["seed"])
    out = cfg["paths"]["results"] / "egfr"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = cfg["paths"]["figures"]
    jobs = n_cpus()

    blocks, labels = load_all(cfg)
    sets = available_sets(blocks, MAIN)
    need = sorted({c for c in sets["VL_full"]})
    idx = cohort_index(blocks, labels, need, ["egfr"])
    y = labels.loc[idx, "egfr"].astype(int)
    log.info("EGFR core cohort: n=%d, mutant=%d", len(y), int(y.sum()))
    exp = ClfExperiment(cfg, blocks, y, jobs, args.repeats)

    # ---- Table 3: feature sets x learners (early fusion) + ensembles
    for name, codes in sets.items():
        for lrn in args.learners:
            exp.run(name, codes, lrn, "early", set_label=SET_LABELS.get(name, name))
    for name in ("VO_imaging", "VL_imaging", "VO_full", "VL_full"):
        if name in sets and len(sets[name]) > 1:
            for fusion in ("vote", "stack"):
                exp.run(name, sets[name], "lr", fusion, set_label=SET_LABELS[name])
    t3 = pd.DataFrame(exp.rows)
    t3.to_csv(out / "table3_egfr.csv", index=False)

    # ---- comparisons (Holm-adjusted within this family)
    pairs = [("VL_full|lr|early", "VO_full|lr|early"), ("VL_imaging|lr|early", "VO_imaging|lr|early"),
             ("V|lr|early", "C|lr|early"), ("T|lr|early", "C|lr|early"), ("V+T|lr|early", "C|lr|early"),
             ("VL_full|lr|early", "K|lr|early"), ("VL_imaging|lr|early", "K|lr|early"),
             ("VL_full|lr|stack", "VO_full|lr|stack")]
    comps = [exp.compare(a, b) for a, b in pairs if a in exp.oof and b in exp.oof]
    comp = pd.DataFrame(comps)
    if not comp.empty:
        comp["delong_p_holm"] = S.holm(comp["delong_p"].values)
    comp.to_csv(out / "egfr_comparisons.csv", index=False)

    # ---- permutation null for the two full models
    perm = {}
    for name in ("VL_full", "VO_full"):
        if name not in sets or args.n_perm <= 0:
            continue
        X, colmap = assemble(blocks, sets[name], idx)
        fac = lambda s, cm=colmap: make_classifier(cm, "lr", "early", cfg, s)  # noqa: E731
        null = disk_cache(f"permclf_{name}", (X, y.values, sorted(colmap.items()), args.n_perm, cfg["modelling"]),
                          lambda: permutation_null_clf(fac, X, y.values, cfg, B=args.n_perm, n_jobs=jobs,
                                                       seed=cfg["modelling"]["seed"]))
        obs = S.safe_auc(y.values, exp.mean_oof(f"{name}|lr|early"))
        perm[name] = {"observed_auc": obs, "null_mean": float(np.nanmean(null)), "null_95pct": float(np.nanpercentile(null, 95)),
                      "p_perm": float((1 + (null >= obs).sum()) / (1 + len(null))), "B": len(null)}
        np.save(out / f"perm_null_{name}.npy", null)
    write_json(perm, out / "egfr_permutation.json")

    # ---- leave-one-site-out
    sites = labels.loc[idx, "site"]
    loso = {"feasible": bool(loso_feasible(sites, y.values))}
    if loso["feasible"]:
        for name in ("VL_full", "VO_full", "K"):
            X, colmap = assemble(blocks, sets[name], idx)
            fac = lambda s, cm=colmap: make_classifier(cm, "lr", "early", cfg, s)  # noqa: E731
            oof = cv_classify(fac, X, y.values, cfg, groups=sites.values)
            loso[name] = {g: S.safe_auc(y.values[sites.values == g], oof[0][sites.values == g]) for g in np.unique(sites)}
    else:
        loso["reason"] = f"site counts {sites.value_counts().to_dict()}; mutants per site " \
                         f"{y.groupby(sites).sum().to_dict()} (need >=15 patients and >=5 per class per site)"
    write_json(loso, out / "egfr_loso.json")

    # ---- ablations & robustness (LR, early fusion)
    if not args.skip_ablation:
        abl = []
        base_key = "VL_full|lr|early"
        base = exp.mean_oof(base_key)
        yv = y.values
        for code in sets["VL_full"]:  # leave-one-block-out
            codes = [c for c in sets["VL_full"] if c != code]
            r = exp.run(f"VL_full-minus-{code}", codes, "lr", "early", record=False)
            d = S.paired_bootstrap_diff(S.safe_auc, (yv, exp.mean_oof(f"VL_full-minus-{code}|lr|early")), (yv, base))
            abl.append({"task": "EGFR", "ablation": f"drop {code}", "reference": "VL_full", "metric": "AUC",
                        "value": r["auc_pooled"], "ref_value": S.safe_auc(yv, base), "delta": d[0], "delta_lo": d[1],
                        "delta_hi": d[2], "p": d[3]})
        variants = variant_blocks(cfg, blocks)
        for vname in ABLATION_NAMES + ROBUST_NAMES:
            if vname not in variants:
                continue
            code, df = variants[vname]
            refset, refset_codes = code, [code]
            r = exp.run(f"{refset}@{vname}", refset_codes, "lr", "early", blocks=with_variant(blocks, code, df), record=False)
            if r is None:
                continue
            ref_key = f"{refset}|lr|early"
            d = S.paired_bootstrap_diff(S.safe_auc, (yv, exp.mean_oof(f"{refset}@{vname}|lr|early")), (yv, exp.mean_oof(ref_key)))
            abl.append({"task": "EGFR", "ablation": vname, "reference": refset, "metric": "AUC",
                        "kind": "robustness" if vname in ROBUST_NAMES else "ablation",
                        "value": r["auc_pooled"], "ref_value": S.safe_auc(yv, exp.mean_oof(ref_key)),
                        "delta": d[0], "delta_lo": d[1], "delta_hi": d[2], "p": d[3]})
        pd.DataFrame(abl).to_csv(out / "egfr_ablation_robustness.csv", index=False)

    # ---- save OOF predictions
    oof_df = pd.DataFrame({k: exp.mean_oof(k) for k in exp.oof}, index=idx)
    oof_df.to_csv(out / "egfr_oof_mean_probabilities.csv")

    # ---- decision curves + calibration curves for key models
    key_models = [k for k in ("VL_full|lr|early", "VO_full|lr|early", "VL_imaging|lr|early", "VO_imaging|lr|early",
                              "K|lr|early", "VL_full|lr|stack") if k in exp.oof]
    dca = pd.concat([S.decision_curve(y.values, exp.mean_oof(k)).assign(model=k) for k in key_models])
    dca.to_csv(out / "egfr_decision_curves.csv", index=False)
    cal_curves = pd.concat([S.calibration_stats(y.values, exp.mean_oof(k))[1].assign(model=k) for k in key_models])
    cal_curves.to_csv(out / "egfr_calibration_curves.csv", index=False)

    # ---- figure 4
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    ax = axes[0, 0]
    for k in key_models:
        fpr, tpr, _ = roc_curve(y.values, exp.mean_oof(k))
        r = t3[(t3.model + "|" + t3.learner + "|" + t3.fusion) == k].iloc[0]
        ax.plot(fpr, tpr, lw=2, label=f"{k.split('|')[0]} ({k.split('|')[2]}) AUC {r.auc_pooled:.2f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("Sensitivity")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("a  ROC (mean out-of-fold probabilities)", loc="left", fontweight="bold")

    ax = axes[0, 1]
    early = t3[t3.fusion == "early"]
    order = [m for m in MAIN if m in set(early.model)]
    lrns = list(dict.fromkeys(early.learner))
    w = 0.8 / len(lrns)
    for j, lrn in enumerate(lrns):
        sub = early[early.learner == lrn].set_index("model").reindex(order)
        x = np.arange(len(order)) + j * w
        ax.bar(x, sub.auc_pooled, w, yerr=[sub.auc_pooled - sub.auc_delong_lo, sub.auc_delong_hi - sub.auc_pooled],
               capsize=2, label=lrn.upper())
    ax.axhline(0.5, ls="--", c="grey")
    ax.set_xticks(np.arange(len(order)) + w * (len(lrns) - 1) / 2)
    ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("AUC (95% DeLong CI)")
    ax.set_ylim(0.3, 1.0)
    ax.legend(fontsize=8)
    ax.set_title("b  Feature sets x learners", loc="left", fontweight="bold")

    ax = axes[1, 0]
    for k in key_models:
        c = cal_curves[cal_curves.model == k]
        ax.plot(c.mean_pred, c.obs, "o-", label=_lab(k))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed EGFR-mutant fraction")
    ax.legend(fontsize=7)
    ax.set_title("c  Calibration (quintiles)", loc="left", fontweight="bold")

    ax = axes[1, 1]
    for k in key_models:
        d = dca[dca.model == k]
        ax.plot(d.threshold, d.net_benefit, label=_lab(k))
    d = dca[dca.model == key_models[0]]
    ax.plot(d.threshold, d.treat_all, "k:", label="Treat all")
    ax.plot(d.threshold, d.treat_none, "k-", lw=0.8, label="Treat none")
    ax.set_ylim(-0.05, max(0.05, y.mean() + 0.05))
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.legend(fontsize=7)
    ax.set_title("d  Decision curves", loc="left", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig4_egfr.{ext}", dpi=300)
    plt.close(fig)
    log.info("EGFR analysis done.")


if __name__ == "__main__":
    main()
