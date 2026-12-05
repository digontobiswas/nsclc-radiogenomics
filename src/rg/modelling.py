"""Leakage-safe pipelines, learners, fusion strategies and repeated nested cross-validation.

All preprocessing (imputation, scaling, correlation filtering, PCA) sits inside sklearn pipelines,
so it is re-fitted on each training fold. Hyperparameters are tuned by an inner CV inside the
training fold (nested CV).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
try:
    from sklearn.exceptions import ConvergenceWarning

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except ImportError:
    pass

BLOCK_FILES = {
    "R": "R_radiomics.csv",
    "F": "F_fmcib.csv",
    "V": "V_biomedclip.csv",
    "T": "T_concepts.csv",
    "C": "C_resnet50.csv",
    "G": "G_pathways.csv",
    "K": "K_clinical.csv",
}
BLOCK_NAMES = {
    "R": "Radiomics", "F": "FMCIB", "V": "BiomedCLIP image", "T": "BiomedCLIP concepts",
    "C": "ResNet-50", "G": "Pathways (ssGSEA+MCP)", "K": "Clinical",
}
HIGH_DIM = {"R", "F", "V", "C"}
MAX_PCS = 20


# ----------------------------------------------------------------------------- data


def load_blocks(feat_dir: Path, codes=None, icc: pd.Series | None = None, icc_thr: float = 0.75,
                overrides: dict[str, Path] | None = None) -> dict[str, pd.DataFrame]:
    """Load feature blocks; missing files are skipped. ICC filter drops unstable radiomics
    (label-free, so it can be applied before CV)."""
    blocks = {}
    for code in (codes or BLOCK_FILES):
        path = (overrides or {}).get(code, feat_dir / BLOCK_FILES[code])
        if not Path(path).exists():
            continue
        df = pd.read_csv(path, index_col=0)
        df.index = df.index.astype(str)
        df = df.apply(pd.to_numeric, errors="coerce")
        # rename columns to carry the block code (variants keep their original names)
        df.columns = [c if str(c).startswith(code + "_") else f"{code}_{c}" for c in df.columns]
        if code == "R" and icc is not None:
            unstable = [c for c in icc.index if icc[c] < icc_thr]
            # drop the unstable original features and every filtered version of them
            stems = {c.replace("R_", "") for c in unstable}
            keep = [c for c in df.columns if not any(c.endswith("_" + s) or c == "R_" + s for s in stems)]
            df = df[keep]
        df = df.loc[:, df.notna().mean() > 0.8]
        blocks[code] = df
    return blocks


def assemble(blocks: dict[str, pd.DataFrame], codes: list[str], index) -> tuple[pd.DataFrame, dict]:
    cols, parts = {}, []
    for c in codes:
        if c not in blocks:
            continue
        b = blocks[c].reindex(index)
        parts.append(b)
        cols[c] = list(b.columns)
    X = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=index)
    return X, cols


# ----------------------------------------------------------------------------- transformers


class CorrFilter(BaseEstimator, TransformerMixin):
    """Greedy removal of one feature from every pair with |r| > threshold (fit on train only)."""

    def __init__(self, threshold=0.9):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        if X.shape[1] <= 1:
            self.keep_ = np.arange(X.shape[1])
            return self
        C = np.abs(np.corrcoef(X, rowvar=False))
        C = np.nan_to_num(C)
        order = np.argsort(-X.var(axis=0))  # prefer high-variance features (all scaled -> stable order)
        keep = []
        for j in order:
            if all(C[j, k] <= self.threshold for k in keep):
                keep.append(j)
        self.keep_ = np.array(sorted(keep))
        return self

    def transform(self, X):
        return np.asarray(X, float)[:, self.keep_]


class CappedPCA(BaseEstimator, TransformerMixin):
    def __init__(self, variance=0.9, max_components=MAX_PCS, random_state=0):
        self.variance = variance
        self.max_components = max_components
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        n = min(self.max_components, X.shape[0] - 1, X.shape[1])
        self.pca_ = PCA(n_components=max(1, n), random_state=self.random_state).fit(X)
        cum = np.cumsum(self.pca_.explained_variance_ratio_)
        self.k_ = int(min(len(cum), np.searchsorted(cum, self.variance) + 1))
        return self

    def transform(self, X):
        return self.pca_.transform(np.asarray(X, float))[:, : self.k_]


def block_pre(code: str, cfg: dict) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median")),
             ("var", VarianceThreshold(1e-8)),
             ("scale", StandardScaler()),
             ("corr", CorrFilter(cfg["modelling"]["corr_threshold"]))]
    if code in HIGH_DIM:
        steps += [("pca", CappedPCA(cfg["modelling"]["pca_variance"], random_state=cfg["modelling"]["seed"])),
                  ("scale2", StandardScaler())]
    return Pipeline(steps)


def fused_pre(colmap: dict[str, list[str]], cfg: dict) -> ColumnTransformer:
    return ColumnTransformer([(c, block_pre(c, cfg), cols) for c, cols in colmap.items()], remainder="drop")


# ----------------------------------------------------------------------------- classifiers


class MarginSVC(SVC):
    """RBF SVM whose predict_proba is the logistic of the decision function.

    SVC(probability=True) fits Platt scaling with an internal 5-fold CV, which on ~75 training
    cases with 15 positives can flip the ranking (it gave AUC 0.18 for the clinical block while
    the margin itself ranks correctly). A monotone map of the margin keeps the ranking exact.
    """

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])


def make_learner(name: str, cfg: dict, seed: int):
    inner = StratifiedKFold(cfg["modelling"]["inner_folds"], shuffle=True, random_state=seed)
    if name == "lr":
        return LogisticRegressionCV(Cs=np.logspace(-3, 1, 8), cv=inner, penalty="elasticnet", solver="saga",
                                    l1_ratios=[0.2, 0.8], scoring="roc_auc", class_weight="balanced",
                                    max_iter=3000, tol=1e-3, n_jobs=1, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                      class_weight="balanced_subsample", n_jobs=1, random_state=seed)
    if name == "svm":
        return GridSearchCV(MarginSVC(kernel="rbf", class_weight="balanced", random_state=seed),
                            {"C": [0.1, 1.0, 10.0]}, cv=inner, scoring="roc_auc", n_jobs=1)
    raise ValueError(name)


# Bump when a fusion's code changes so cached CV results for it are recomputed.
FUSION_VERSION = {"early": 1, "vote": 1, "late": 1, "stack": 2}


class NonNegLogistic(ClassifierMixin, BaseEstimator):
    """Stacking meta-learner: logistic regression whose member weights are constrained >= 0.

    With weak blocks and ~75 training cases, inner-CV predictions of a null block are slightly
    ANTI-correlated with the label (the held-out case is missing from its own training class).
    An unconstrained meta-learner then gives that block a negative weight, which flips its
    ranking on the outer test fold and pushes the stacked AUC below 0.5. Members with a negative
    weight are dropped and the model refitted; if none remain, members are averaged.
    """

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.classes_ = np.unique(y)
        keep = np.arange(X.shape[1])
        while len(keep):
            m = LogisticRegression(C=self.C, class_weight="balanced").fit(X[:, keep], y)
            if (m.coef_[0] >= 0).all():
                break
            keep = keep[m.coef_[0] > 0]
        self.keep_, self.model_ = keep, (m if len(keep) else None)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        p = self.model_.predict_proba(X[:, self.keep_])[:, 1] if self.model_ is not None else X.mean(axis=1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def make_classifier(colmap: dict[str, list[str]], learner: str, fusion: str, cfg: dict, seed: int):
    """fusion: 'early' (concatenate preprocessed blocks), 'vote' (soft vote of per-block models),
    'stack' (stacked generalisation with logistic meta-learner on inner-CV probabilities)."""
    if fusion == "early" or len(colmap) == 1:
        return Pipeline([("pre", fused_pre(colmap, cfg)), ("clf", make_learner(learner, cfg, seed))])
    ests = [(c, Pipeline([("pre", fused_pre({c: cols}, cfg)), ("clf", make_learner(learner, cfg, seed))]))
            for c, cols in colmap.items()]
    if fusion == "vote":
        return VotingClassifier(ests, voting="soft", n_jobs=1)
    if fusion == "stack":
        return StackingClassifier(ests, final_estimator=NonNegLogistic(C=1.0),
                                  cv=StratifiedKFold(cfg["modelling"]["inner_folds"], shuffle=True, random_state=seed),
                                  stack_method="predict_proba", n_jobs=1)
    raise ValueError(fusion)


def _fit_predict_clf(factory, X, y, tr, te, seed):
    m = factory(seed)
    m.fit(X.iloc[tr], y[tr])
    return te, m.predict_proba(X.iloc[te])[:, 1]


def cv_classify(factory, X: pd.DataFrame, y: np.ndarray, cfg: dict, repeats=None, n_jobs=1, seed=None,
                groups=None):
    """Repeated stratified K-fold. Returns OOF probability matrix (repeats x n).
    groups: optional array of site labels -> leave-one-group-out (single 'repeat')."""
    seed = cfg["modelling"]["seed"] if seed is None else seed
    repeats = cfg["modelling"]["repeats"] if repeats is None else repeats
    tasks = []
    if groups is not None:
        for g in np.unique(groups):
            te = np.where(groups == g)[0]
            tr = np.where(groups != g)[0]
            tasks.append((0, tr, te, seed))
        repeats = 1
    else:
        for r in range(repeats):
            skf = StratifiedKFold(cfg["modelling"]["outer_folds"], shuffle=True, random_state=seed + r)
            for tr, te in skf.split(X, y):
                tasks.append((r, tr, te, seed + r))
    res = Parallel(n_jobs=n_jobs)(delayed(_fit_predict_clf)(factory, X, y, tr, te, s) for _, tr, te, s in tasks)
    oof = np.full((repeats, len(y)), np.nan)
    for (r, _, _, _), (te, p) in zip(tasks, res):
        oof[r, te] = p
    return oof


# ----------------------------------------------------------------------------- survival


class CoxnetCV(BaseEstimator):
    """Elastic-net Cox (sksurv Coxnet) with alpha chosen by inner K-fold Harrell C."""

    def __init__(self, l1_ratio=0.5, n_alphas=30, alpha_min_ratio=0.05, inner_folds=5, seed=0):
        self.l1_ratio = l1_ratio
        self.n_alphas = n_alphas
        self.alpha_min_ratio = alpha_min_ratio
        self.inner_folds = inner_folds
        self.seed = seed

    def _coxnet(self, **kw):
        from sksurv.linear_model import CoxnetSurvivalAnalysis

        return CoxnetSurvivalAnalysis(l1_ratio=self.l1_ratio, max_iter=100000, **kw)

    def fit(self, X, y):
        from sksurv.metrics import concordance_index_censored

        X = np.asarray(X, float)
        try:
            path = self._coxnet(n_alphas=self.n_alphas, alpha_min_ratio=self.alpha_min_ratio).fit(X, y)
        except Exception:
            path = self._coxnet(n_alphas=self.n_alphas, alpha_min_ratio=0.2).fit(X, y)
        alphas = path.alphas_
        ev = y[y.dtype.names[0]]
        scores = np.zeros((self.inner_folds, len(alphas)))
        skf = StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.seed)
        for f, (tr, va) in enumerate(skf.split(X, ev)):
            try:
                m = self._coxnet(alphas=alphas).fit(X[tr], y[tr])
            except Exception:
                scores[f] = np.nan
                continue
            for a_i, a in enumerate(alphas):
                try:
                    r = m.predict(X[va], alpha=a)
                    scores[f, a_i] = concordance_index_censored(y[va][y.dtype.names[0]], y[va][y.dtype.names[1]], r)[0]
                except Exception:
                    scores[f, a_i] = np.nan
        mean = np.nanmean(scores, axis=0)
        self.alpha_ = float(alphas[int(np.nanargmax(mean))]) if np.isfinite(mean).any() else float(alphas[len(alphas) // 2])
        # numerical failures at small alphas happen with n << p; fall back to stronger penalties
        cands = [self.alpha_] + sorted([a for a in alphas if a > self.alpha_])
        for a in cands:
            try:
                self.model_ = self._coxnet(alphas=[a], fit_baseline_model=True).fit(X, y)
                self.alpha_ = float(a)
                break
            except Exception:
                continue
        else:
            raise RuntimeError("Coxnet failed for every alpha")
        self.coef_ = self.model_.coef_[:, 0]
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, float))


class SurvPipeline(BaseEstimator):
    def __init__(self, pre, model):
        self.pre = pre
        self.model = model

    def fit(self, X, y):
        self.pre_ = clone(self.pre).fit(X)
        self.model_ = clone(self.model).fit(self.pre_.transform(X), y)
        return self

    def predict(self, X):
        return self.model_.predict(self.pre_.transform(X))


class LateFusionSurv(BaseEstimator):
    """Average of per-block Cox risk scores, each standardised on the training fold."""

    def __init__(self, members):
        self.members = members  # list of (name, SurvPipeline)

    def fit(self, X, y):
        self.fitted_ = []
        for n, m in self.members:
            mm = clone(m).fit(X, y)
            r = mm.predict(X)
            self.fitted_.append((n, mm, r.mean(), r.std() + 1e-9))
        return self

    def member_risks(self, X):
        return np.column_stack([(m.predict(X) - mu) / sd for _, m, mu, sd in self.fitted_])

    def predict(self, X):
        return self.member_risks(X).mean(axis=1)


class StackedSurv(LateFusionSurv):
    """Per-block risks from an inner CV feed a ridge Cox meta-model (stacked generalisation)."""

    def __init__(self, members, inner_folds=5, seed=0):
        super().__init__(members)
        self.inner_folds = inner_folds
        self.seed = seed

    def fit(self, X, y):
        from sksurv.linear_model import CoxPHSurvivalAnalysis

        ev = y[y.dtype.names[0]]
        Z = np.zeros((len(X), len(self.members)))
        skf = StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.seed)
        for tr, va in skf.split(np.zeros(len(ev)), ev):
            for j, (_, m) in enumerate(self.members):
                mm = clone(m).fit(X.iloc[tr], y[tr])
                r_tr = mm.predict(X.iloc[tr])
                Z[va, j] = (mm.predict(X.iloc[va]) - r_tr.mean()) / (r_tr.std() + 1e-9)
        # non-negative member weights (see NonNegLogistic for why): drop members with a
        # negative Cox coefficient and refit; with none left fall back to the plain average.
        keep = np.arange(Z.shape[1])
        while len(keep):
            meta = CoxPHSurvivalAnalysis(alpha=1.0).fit(Z[:, keep], y)
            if (meta.coef_ >= 0).all():
                break
            keep = keep[meta.coef_ > 0]
        self.keep_, self.meta_ = keep, (meta if len(keep) else None)
        super().fit(X, y)
        return self

    def predict(self, X):
        R = self.member_risks(X)
        return self.meta_.predict(R[:, self.keep_]) if self.meta_ is not None else R.mean(axis=1)


def make_survival(colmap: dict[str, list[str]], fusion: str, cfg: dict, seed: int, l1_ratio=0.5):
    def single(cm):
        return SurvPipeline(fused_pre(cm, cfg), CoxnetCV(l1_ratio=l1_ratio, inner_folds=cfg["modelling"]["inner_folds"],
                                                       seed=seed))
    if fusion == "early" or len(colmap) == 1:
        return single(colmap)
    members = [(c, single({c: cols})) for c, cols in colmap.items()]
    if fusion == "late":
        return LateFusionSurv(members)
    if fusion == "stack":
        return StackedSurv(members, cfg["modelling"]["inner_folds"], seed)
    raise ValueError(fusion)


def _fit_predict_surv(factory, X, y, tr, te, seed, grid):
    from sksurv.linear_model import CoxPHSurvivalAnalysis

    m = factory(seed)
    try:
        m.fit(X.iloc[tr], y[tr])
        r_tr, r_te = m.predict(X.iloc[tr]), m.predict(X.iloc[te])
    except Exception as e:
        import logging

        logging.getLogger("modelling").warning("survival fold failed (%s); risk set to 0", e)
        return te, np.zeros(len(te)), np.full((len(te), len(grid)), np.nan)
    mu, sd = r_tr.mean(), r_tr.std() + 1e-9
    r_tr, r_te = (r_tr - mu) / sd, (r_te - mu) / sd
    # 1-covariate Cox on the training risk gives calibrated survival curves for IBS / calibration
    try:
        cal = CoxPHSurvivalAnalysis(alpha=1e-4).fit(r_tr[:, None], y[tr])
        fns = cal.predict_survival_function(r_te[:, None])
        S = np.vstack([[1.0 if t < fn.x[0] else float(fn(min(t, fn.x[-1]))) for t in grid] for fn in fns])
    except Exception as e:
        import logging

        logging.getLogger("modelling").warning("survival calibration failed (%s)", e)
        S = np.full((len(te), len(grid)), np.nan)
    return te, r_te, S


def cv_survival(factory, X: pd.DataFrame, event, time, cfg: dict, repeats=None, n_jobs=1, seed=None, groups=None):
    """Returns OOF risk (repeats x n), OOF survival probabilities (repeats x n x grid), grid."""
    from .stats import surv_array, time_grid

    seed = cfg["modelling"]["seed"] if seed is None else seed
    repeats = cfg["modelling"]["repeats"] if repeats is None else repeats
    y = surv_array(event, time)
    grid = time_grid(event, time)
    ev = np.asarray(event).astype(int)
    tasks = []
    if groups is not None:
        for g in np.unique(groups):
            tasks.append((0, np.where(groups != g)[0], np.where(groups == g)[0], seed))
        repeats = 1
    else:
        for r in range(repeats):
            skf = StratifiedKFold(cfg["modelling"]["outer_folds"], shuffle=True, random_state=seed + r)
            for tr, te in skf.split(np.zeros(len(ev)), ev):
                tasks.append((r, tr, te, seed + r))
    res = Parallel(n_jobs=n_jobs)(delayed(_fit_predict_surv)(factory, X, y, tr, te, s, grid) for _, tr, te, s in tasks)
    risk = np.full((repeats, len(ev)), np.nan)
    S = np.full((repeats, len(ev), len(grid)), np.nan)
    for (r, _, _, _), (te, rr, ss) in zip(tasks, res):
        risk[r, te] = rr
        S[r, te] = ss
    return risk, S, grid


# ----------------------------------------------------------------------------- permutation null


def permutation_null_clf(factory, X, y, cfg, B=200, n_jobs=1, seed=0):
    from .stats import safe_auc

    rng = np.random.default_rng(seed)
    perms = [rng.permutation(y) for _ in range(B)]

    def one(yp, b):
        oof = cv_classify(factory, X, yp, cfg, repeats=1, n_jobs=1, seed=seed + 1000 + b)
        return safe_auc(yp, oof[0])
    return np.array(Parallel(n_jobs=n_jobs)(delayed(one)(yp, b) for b, yp in enumerate(perms)))


def permutation_null_surv(factory, X, event, time, cfg, B=200, n_jobs=1, seed=0):
    from .stats import harrell_c

    rng = np.random.default_rng(seed)
    event, time = np.asarray(event), np.asarray(time)
    perms = [rng.permutation(len(event)) for _ in range(B)]

    def one(idx, b):
        e, t = event[idx], time[idx]
        risk, _, _ = cv_survival(factory, X, e, t, cfg, repeats=1, n_jobs=1, seed=seed + 1000 + b)
        return harrell_c(e, t, risk[0])
    return np.array(Parallel(n_jobs=n_jobs)(delayed(one)(idx, b) for b, idx in enumerate(perms)))
