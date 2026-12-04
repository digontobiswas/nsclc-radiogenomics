"""PyRadiomics extraction (IBSI-aligned settings) and mask-perturbation stability (ICC)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import SimpleITK as sitk


def make_extractor(cfg: dict, original_only: bool = False):
    from radiomics import featureextractor

    logging.getLogger("radiomics").setLevel(logging.ERROR)
    rc = cfg["features"]["radiomics"]
    settings = {
        "binWidth": rc["bin_width"],
        "resampledPixelSpacing": None,  # inputs are already 1 mm isotropic
        "interpolator": "sitkBSpline",
        "normalize": False,
        "correctMask": True,
        "geometryTolerance": 1e-4,
        "label": 1,
        "additionalInfo": False,
        "force2D": False,
    }
    ex = featureextractor.RadiomicsFeatureExtractor(**settings)
    ex.disableAllImageTypes()
    ex.enableImageTypeByName("Original")
    if not original_only:
        if rc.get("wavelet", True):
            ex.enableImageTypeByName("Wavelet")
        if rc.get("log_sigma"):
            ex.enableImageTypeByName("LoG", customArgs={"sigma": list(rc["log_sigma"])})
    ex.enableAllFeatures()
    return ex


def extract(ex, ct: sitk.Image, mask: sitk.Image) -> dict:
    res = ex.execute(ct, mask)
    return {k: float(v) for k, v in res.items() if not k.startswith("diagnostics_")}


def icc_2_1(Y: np.ndarray) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single measurement.
    Y: n_subjects x k_conditions."""
    Y = np.asarray(Y, float)
    Y = Y[~np.isnan(Y).any(axis=1)]
    n, k = Y.shape
    if n < 3:
        return np.nan
    gm = Y.mean()
    ssr = k * ((Y.mean(axis=1) - gm) ** 2).sum()
    ssc = n * ((Y.mean(axis=0) - gm) ** 2).sum()
    sst = ((Y - gm) ** 2).sum()
    sse = sst - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denom) if denom > 0 else np.nan


def icc_table(versions: dict[str, pd.DataFrame]) -> pd.Series:
    """versions: name -> patients x features (same columns). Returns ICC per feature."""
    names = list(versions)
    common_idx = versions[names[0]].index
    for n in names[1:]:
        common_idx = common_idx.intersection(versions[n].index)
    cols = versions[names[0]].columns
    out = {}
    for c in cols:
        Y = np.column_stack([versions[n].loc[common_idx, c].values for n in names])
        out[c] = icc_2_1(Y)
    return pd.Series(out, name="icc")
