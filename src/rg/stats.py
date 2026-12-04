"""Statistics: AUC CIs and DeLong tests, bootstrap, FDR, calibration, decision curves, survival metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score

# ----------------------------------------------------------------------------- DeLong


def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N)
    T2[J] = T
    return T2


def _fast_delong(preds_sorted, m):
    """Sun & Xu (2014) fast DeLong. preds_sorted: k x n with positives first (m of them)."""
    n = preds_sorted.shape[1] - m
    k = preds_sorted.shape[0]
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(preds_sorted[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def _order(y):
    y = np.asarray(y).astype(int)
    order = np.r_[np.where(y == 1)[0], np.where(y == 0)[0]]
    return order, int(y.sum())


def delong_ci(y, p, alpha=0.95):
    order, m = _order(y)
    auc, cov = _fast_delong(np.asarray(p, float)[None, order], m)
    se = np.sqrt(cov[0, 0])
    z = stats.norm.ppf(1 - (1 - alpha) / 2)
    return float(auc[0]), float(max(0, auc[0] - z * se)), float(min(1, auc[0] + z * se))


def delong_test(y, p1, p2):
    """Two-sided DeLong test for paired ROC curves. Returns (auc1, auc2, z, p)."""
    order, m = _order(y)
    P = np.vstack([np.asarray(p1, float), np.asarray(p2, float)])[:, order]
    aucs, cov = _fast_delong(P, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 0.0, 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(z), float(2 * stats.norm.sf(abs(z)))


# ----------------------------------------------------------------------------- bootstrap


def bootstrap_ci(metric, *arrays, n_boot=2000, seed=0, alpha=0.95, stratify=None):
    """Percentile bootstrap CI of metric(*arrays). Resamples rows jointly."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    est = metric(*arrays)
    vals = []
    for _ in range(n_boot):
        if stratify is not None:
            s = np.asarray(stratify)
            idx = np.concatenate([rng.choice(np.where(s == c)[0], (s == c).sum()) for c in np.unique(s)])
        else:
            idx = rng.integers(0, n, n)
        try:
            v = metric(*[a[idx] for a in arrays])
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            pass
    lo, hi = np.percentile(vals, [(1 - alpha) / 2 * 100, (1 + alpha) / 2 * 100]) if vals else (np.nan, np.nan)
    return float(est), float(lo), float(hi)


def paired_bootstrap_diff(metric, a_args, b_args, n_boot=2000, seed=0):
    """Bootstrap difference metric(a) - metric(b) on the same resampled patients.
    a_args/b_args: tuples of arrays (same length). Returns (diff, lo, hi, p_two_sided)."""
    rng = np.random.default_rng(seed)
    a_args = [np.asarray(x) for x in a_args]
    b_args = [np.asarray(x) for x in b_args]
    n = len(a_args[0])
    d0 = metric(*a_args) - metric(*b_args)
    ds = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            d = metric(*[x[idx] for x in a_args]) - metric(*[x[idx] for x in b_args])
            if np.isfinite(d):
                ds.append(d)
        except Exception:
            pass
    ds = np.asarray(ds)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return float(d0), float(lo), float(hi), float(min(1.0, max(p, 1.0 / (len(ds) + 1))))


def fdr_bh(p):
    from statsmodels.stats.multitest import multipletests

    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def holm(p):
    from statsmodels.stats.multitest import multipletests

    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="holm")[1]
    return q


# ----------------------------------------------------------------------------- classification


def safe_auc(y, p):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, p)


def calibration_stats(y, p, n_bins=5):
    """Calibration intercept/slope (logistic recalibration), Brier, ECE, binned curve."""
    import statsmodels.api as sm

    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    try:
        slope_fit = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
        slope = float(slope_fit.params[1])
        int_fit = sm.GLM(y, np.ones_like(lp)[:, None], family=sm.families.Binomial(), offset=lp).fit()
        intercept = float(int_fit.params[0])
    except Exception:
        slope, intercept = np.nan, np.nan
    q = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    bins = np.clip(np.digitize(p, q[1:-1]), 0, len(q) - 2)
    curve = pd.DataFrame({"bin": bins, "p": p, "y": y}).groupby("bin").agg(mean_pred=("p", "mean"),
                                                                           obs=("y", "mean"), n=("y", "size"))
    ece = float((curve["n"] * (curve["mean_pred"] - curve["obs"]).abs()).sum() / len(y))
    return {"cal_intercept": intercept, "cal_slope": slope, "brier": float(brier_score_loss(y, p)),
            "ece": ece}, curve.reset_index()


def decision_curve(y, p, thresholds=None):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    thresholds = np.linspace(0.05, 0.6, 23) if thresholds is None else thresholds
    n = len(y)
    prev = y.mean()
    rows = []
    for t in thresholds:
        pred = p >= t
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        nb = tp / n - fp / n * t / (1 - t)
        nb_all = prev - (1 - prev) * t / (1 - t)
        rows.append({"threshold": t, "net_benefit": nb, "treat_all": nb_all, "treat_none": 0.0})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- survival


def surv_array(event, time):
    from sksurv.util import Surv

    return Surv.from_arrays(event=np.asarray(event).astype(bool), time=np.asarray(time, float))


def harrell_c(event, time, risk):
    from sksurv.metrics import concordance_index_censored

    return float(concordance_index_censored(np.asarray(event).astype(bool), np.asarray(time, float),
                                            np.asarray(risk, float))[0])


def uno_c(event, time, risk, tau=None):
    from sksurv.metrics import concordance_index_ipcw

    y = surv_array(event, time)
    try:
        return float(concordance_index_ipcw(y, y, np.asarray(risk, float), tau=tau)[0])
    except Exception:
        return np.nan


def td_auc(event, time, risk, horizons):
    from sksurv.metrics import cumulative_dynamic_auc

    y = surv_array(event, time)
    t = np.asarray(time, float)
    ev = np.asarray(event).astype(bool)
    hz = [h for h in horizons if t[ev].min() < h < t.max()]
    if not hz:
        return {}
    try:
        aucs, mean_auc = cumulative_dynamic_auc(y, y, np.asarray(risk, float), hz)
        out = {f"tdAUC_{int(h)}d": float(a) for h, a in zip(hz, aucs)}
        out["tdAUC_mean"] = float(mean_auc)
        return out
    except Exception:
        return {}


def ibs(event, time, surv_probs: np.ndarray, grid: np.ndarray):
    """Integrated Brier score. surv_probs: n x len(grid)."""
    from sksurv.metrics import integrated_brier_score

    y = surv_array(event, time)
    try:
        return float(integrated_brier_score(y, y, surv_probs, grid))
    except Exception:
        return np.nan


def time_grid(event, time, n=30):
    t = np.asarray(time, float)
    lo, hi = np.percentile(t, [10, 85])
    return np.linspace(lo, hi, n)


def logrank_median_split(event, time, risk):
    from lifelines.statistics import logrank_test

    risk = np.asarray(risk)
    high = risk > np.median(risk)
    e, t = np.asarray(event).astype(bool), np.asarray(time, float)
    r = logrank_test(t[high], t[~high], e[high], e[~high])
    return float(r.p_value), high
