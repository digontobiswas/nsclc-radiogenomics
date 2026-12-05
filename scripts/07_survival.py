#!/usr/bin/env python
"""Aim 3: recurrence-free survival (Table 4, Table 6, fig5) + RFS ablation/robustness rows.

Elastic-net Cox (alpha tuned by inner CV) per feature set; early / late / stacking fusion;
Harrell & Uno C, time-dependent AUC, integrated Brier score; paired bootstrap comparisons (Holm);
KM / log-rank on out-of-fold risk; calibration at fixed horizons; multivariable Cox of the
out-of-fold imaging-genomic risk score adjusted for clinical factors; permutation null; LOSO.
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rg import stats as S  # noqa: E402
from rg.analysis import FEATURE_SETS, SET_LABELS, available_sets, cohort_index, load_all, write_json  # noqa: E402
from rg.modelling import assemble, cv_survival, make_survival, permutation_null_surv  # noqa: E402
from rg.runner import ABLATION_NAMES, ROBUST_NAMES, SurvExperiment, variant_blocks, with_variant  # noqa: E402
from rg.utils import disk_cache, get_logger, load_config, n_cpus, seed_everything  # noqa: E402

log = get_logger("rfs")
FEATURE_SETS.setdefault("K+G", ["K", "G"])
SET_LABELS.setdefault("K+G", "Clinical + pathways (K+G)")
MAIN = ["K", "R", "F", "C", "V", "T", "G", "V+T", "K+G", "VO_imaging", "VL_imaging", "VO_full", "VL_full"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--endpoint", default="rfs", choices=["rfs", "os"])
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["modelling"]["seed"])
    ep = args.endpoint
    out = cfg["paths"]["results"] / ep
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = cfg["paths"]["figures"]
    jobs = n_cpus()
    H = cfg["modelling"]["survival_horizons_days"]

    blocks, labels = load_all(cfg)
    sets = available_sets(blocks, MAIN)
    idx = cohort_index(blocks, labels, sets["VL_full"], [f"{ep}_event", f"{ep}_days"])
    ev, tm = labels.loc[idx, f"{ep}_event"].astype(int), labels.loc[idx, f"{ep}_days"].astype(float)
    log.info("%s cohort: n=%d events=%d median follow-up %.0f d", ep.upper(), len(idx), int(ev.sum()), tm.median())
    exp = SurvExperiment(cfg, blocks, ev, tm, jobs, args.repeats)

    # ---- Table 4
    for name, codes in sets.items():
        exp.run(name, codes, "early", set_label=SET_LABELS.get(name, name))
    for name in ("VO_imaging", "VL_imaging", "VO_full", "VL_full"):
        if name in sets and len(sets[name]) > 1:
            for fusion in ("late", "stack"):
                exp.run(name, sets[name], fusion, set_label=SET_LABELS[name])
    t4 = pd.DataFrame(exp.rows)
    t4.to_csv(out / f"table4_{ep}.csv", index=False)

    pairs = [("VL_full|early", "VO_full|early"), ("VL_full|late", "VO_full|late"), ("VL_full|stack", "VO_full|stack"),
             ("VL_imaging|early", "VO_imaging|early"), ("V|early", "C|early"), ("T|early", "C|early"),
             ("VL_full|early", "K|early"), ("VL_full|early", "K+G|early"), ("VL_full|stack", "K|early")]
    comp = pd.DataFrame([exp.compare(a, b) for a, b in pairs if a in exp.risk and b in exp.risk])
    if not comp.empty:
        comp["boot_p_holm"] = S.holm(comp["boot_p"].values)
    comp.to_csv(out / f"{ep}_comparisons.csv", index=False)

    # ---- permutation null
    perm = {}
    for name in ("VL_full", "VO_full"):
        if args.n_perm <= 0 or name not in sets:
            continue
        X, colmap = assemble(blocks, sets[name], idx)
        fac = lambda s, cm=colmap: make_survival(cm, "early", cfg, s)  # noqa: E731
        null = disk_cache(f"permsurv_{ep}_{name}", (X, ev.values, tm.values, sorted(colmap.items()), args.n_perm,
                                                    cfg["modelling"]),
                          lambda: permutation_null_surv(fac, X, ev.values, tm.values, cfg, B=args.n_perm, n_jobs=jobs,
                                                        seed=cfg["modelling"]["seed"]))
        obs = S.harrell_c(ev.values, tm.values, exp.mean_risk(f"{name}|early"))
        perm[name] = {"observed_c": obs, "null_mean": float(np.nanmean(null)), "null_95pct": float(np.nanpercentile(null, 95)),
                      "p_perm": float((1 + (null >= obs).sum()) / (1 + len(null))), "B": len(null)}
    write_json(perm, out / f"{ep}_permutation.json")

    # ---- leave-one-site-out
    sites = labels.loc[idx, "site"]
    vc = sites.value_counts()
    ev_site = ev.groupby(sites).sum()
    loso = {"feasible": bool(len(vc) >= 2 and (vc >= 15).all() and (ev_site >= 5).all())}
    if loso["feasible"]:
        for name in ("VL_full", "VO_full", "K"):
            X, colmap = assemble(blocks, sets[name], idx)
            fac = lambda s, cm=colmap: make_survival(cm, "early", cfg, s)  # noqa: E731
            risk, _, _ = cv_survival(fac, X, ev.values, tm.values, cfg, groups=sites.values)
            loso[name] = {g: S.harrell_c(ev.values[sites.values == g], tm.values[sites.values == g],
                                         risk[0][sites.values == g]) for g in vc.index}
    else:
        loso["reason"] = f"patients per site {vc.to_dict()}, events per site {ev_site.to_dict()}"
    write_json(loso, out / f"{ep}_loso.json")

    # ---- ablation / robustness
    if not args.skip_ablation:
        abl = []
        e, t = ev.values, tm.values
        base = exp.mean_risk("VL_full|early")
        for code in sets["VL_full"]:
            codes = [c for c in sets["VL_full"] if c != code]
            r = exp.run(f"VL_full-minus-{code}", codes, "early", record=False)
            d = S.paired_bootstrap_diff(S.harrell_c, (e, t, exp.mean_risk(f"VL_full-minus-{code}|early")), (e, t, base))
            abl.append({"task": ep.upper(), "ablation": f"drop {code}", "reference": "VL_full", "metric": "C-index",
                        "kind": "ablation", "value": r["harrell_c_pooled"], "ref_value": S.harrell_c(e, t, base),
                        "delta": d[0], "delta_lo": d[1], "delta_hi": d[2], "p": d[3]})
        for name in ("VL_full", "VO_full"):  # fusion strategy ablation
            for fusion in ("late", "stack"):
                k = f"{name}|{fusion}"
                if k in exp.risk:
                    d = S.paired_bootstrap_diff(S.harrell_c, (e, t, exp.mean_risk(k)), (e, t, exp.mean_risk(f"{name}|early")))
                    abl.append({"task": ep.upper(), "ablation": f"{fusion} fusion", "reference": f"{name} early",
                                "metric": "C-index", "kind": "ablation", "value": S.harrell_c(e, t, exp.mean_risk(k)),
                                "ref_value": S.harrell_c(e, t, exp.mean_risk(f"{name}|early")),
                                "delta": d[0], "delta_lo": d[1], "delta_hi": d[2], "p": d[3]})
        variants = variant_blocks(cfg, blocks)
        for vname in ABLATION_NAMES + ROBUST_NAMES:
            if vname not in variants:
                continue
            code, df = variants[vname]
            r = exp.run(f"{code}@{vname}", [code], "early", blocks=with_variant(blocks, code, df), record=False)
            ref = exp.mean_risk(f"{code}|early")
            d = S.paired_bootstrap_diff(S.harrell_c, (e, t, exp.mean_risk(f"{code}@{vname}|early")), (e, t, ref))
            abl.append({"task": ep.upper(), "ablation": vname, "reference": code, "metric": "C-index",
                        "kind": "robustness" if vname in ROBUST_NAMES else "ablation",
                        "value": r["harrell_c_pooled"], "ref_value": S.harrell_c(e, t, ref),
                        "delta": d[0], "delta_lo": d[1], "delta_hi": d[2], "p": d[3]})
        pd.DataFrame(abl).to_csv(out / f"{ep}_ablation_robustness.csv", index=False)

    risk_df = pd.DataFrame({k: exp.mean_risk(k) for k in exp.risk}, index=idx)
    risk_df.to_csv(out / f"{ep}_oof_mean_risk.csv")

    # ---- Table 6: multivariable Cox with out-of-fold risk scores
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test

    t6_rows, ph_rows = [], []
    cov = labels.loc[idx, ["age", "male", "stage_advanced", "histology", "adjuvant"]].copy()
    cov["adeno"] = (cov.pop("histology") == "adenocarcinoma").astype(float)
    cov = cov.loc[:, cov.notna().mean() > 0.8]
    cov = cov.fillna(cov.median())
    cov = cov.loc[:, cov.std() > 0]
    for name in ("VL_full|early", "VO_full|early", "VL_full|stack"):
        if name not in exp.risk:
            continue
        d = cov.copy()
        r = exp.mean_risk(name)
        d["risk_score_per_SD"] = (r - r.mean()) / r.std()
        d["T"], d["E"] = tm.values, ev.values
        try:
            cph = CoxPHFitter(penalizer=0.01).fit(d, "T", "E")
            s = cph.summary
            for var, row in s.iterrows():
                t6_rows.append({"risk_model": name, "variable": var, "HR": row["exp(coef)"],
                                "HR_lo": row["exp(coef) lower 95%"], "HR_hi": row["exp(coef) upper 95%"],
                                "p": row["p"], "model_c_index": cph.concordance_index_})
            ph = proportional_hazard_test(cph, d, time_transform="rank").summary
            for var, row in ph.iterrows():
                ph_rows.append({"risk_model": name, "variable": var, "ph_test_p": row["p"]})
        except Exception as ex:
            log.warning("Multivariable Cox failed for %s: %s", name, ex)
    pd.DataFrame(t6_rows).to_csv(out / f"table6_multivariable_cox_{ep}.csv", index=False)
    pd.DataFrame(ph_rows).to_csv(out / f"table6_ph_assumption_{ep}.csv", index=False)

    # ---- calibration at horizons (tertiles of predicted survival)
    from lifelines import KaplanMeierFitter

    cal_rows = []
    grid = exp.grid
    for k in [k for k in ("VL_full|early", "VO_full|early", "K|early") if k in exp.surv]:
        Sp = np.nanmean(exp.surv[k], axis=0)
        for h in H:
            if h > grid.max() or h < grid.min():
                continue
            j = int(np.argmin(np.abs(grid - h)))
            pred = Sp[:, j]
            if not np.isfinite(pred).all():
                continue
            groups = pd.qcut(pred, 3, labels=False, duplicates="drop")
            for g in np.unique(groups):
                m = groups == g
                km = KaplanMeierFitter().fit(tm.values[m], ev.values[m])
                cal_rows.append({"model": k, "horizon_days": h, "tertile": int(g), "pred_surv": float(pred[m].mean()),
                                 "obs_surv_km": float(km.survival_function_at_times(grid[j]).iloc[0]), "n": int(m.sum())})
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(out / f"{ep}_calibration.csv", index=False)

    # ---- figure 5
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    ax = axes[0, 0]
    from lifelines import KaplanMeierFitter as KMF

    key = "VL_full|early"
    r = exp.mean_risk(key)
    p_lr, high = S.logrank_median_split(ev.values, tm.values, r)
    for lab, m, col in (("High risk", high, "#d62728"), ("Low risk", ~high, "#1f77b4")):
        KMF().fit(tm.values[m] / 365.25, ev.values[m], label=f"{lab} (n={m.sum()})").plot_survival_function(ax=ax, color=col, ci_show=True)
    ax.set_xlabel("Years from CT")
    ax.set_ylabel(f"{ep.upper()} probability")
    ax.text(0.05, 0.05, f"log-rank p = {p_lr:.3g}", transform=ax.transAxes)
    ax.set_title("a  KM by median out-of-fold risk (VL full)", loc="left", fontweight="bold")

    ax = axes[0, 1]
    sub = t4.copy()
    sub["key"] = sub.model + " (" + sub.fusion + ")"
    sub = sub.sort_values("harrell_c_pooled")
    ax.errorbar(sub.harrell_c_pooled, np.arange(len(sub)),
                xerr=[sub.harrell_c_pooled - sub.harrell_c_lo, sub.harrell_c_hi - sub.harrell_c_pooled], fmt="o")
    ax.set_yticks(np.arange(len(sub)))
    ax.set_yticklabels(sub.key, fontsize=7)
    ax.axvline(0.5, ls="--", c="grey")
    ax.set_xlabel("Harrell C-index (95% bootstrap CI)")
    ax.set_title("b  Discrimination by feature set and fusion", loc="left", fontweight="bold")

    ax = axes[1, 0]
    from sksurv.metrics import cumulative_dynamic_auc

    ys = S.surv_array(ev.values, tm.values)
    tg = grid[(grid > tm[ev == 1].min()) & (grid < tm.max())]
    for k in [k for k in ("VL_full|early", "VO_full|early", "VL_full|stack", "K|early", "G|early") if k in exp.risk]:
        try:
            aucs, _ = cumulative_dynamic_auc(ys, ys, exp.mean_risk(k), tg)
            ax.plot(tg / 365.25, aucs, label=k)
        except Exception:
            pass
    ax.axhline(0.5, ls="--", c="grey")
    ax.set_xlabel("Years")
    ax.set_ylabel("Cumulative/dynamic AUC")
    ax.legend(fontsize=7)
    ax.set_title("c  Time-dependent AUC", loc="left", fontweight="bold")

    ax = axes[1, 1]
    if not cal.empty:
        for (k, h), c in cal.groupby(["model", "horizon_days"]):
            ax.plot(c.pred_surv, c.obs_surv_km, "o-", label=f"{k.split('|')[0]} @ {h / 365.25:.0f}y")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Predicted survival")
    ax.set_ylabel("Observed (Kaplan-Meier)")
    ax.legend(fontsize=6)
    ax.set_title("d  Calibration by risk tertile", loc="left", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig5_survival{'' if ep == 'rfs' else '_os'}.{ext}", dpi=300)
    plt.close(fig)
    log.info("Survival analysis (%s) done.", ep)


if __name__ == "__main__":
    main()
