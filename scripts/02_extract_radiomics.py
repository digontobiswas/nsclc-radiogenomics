#!/usr/bin/env python
"""Model A (R): PyRadiomics features + mask-perturbation stability (ICC 2,1).

Outputs results/features/R_radiomics.csv and results/features/R_radiomics_icc.csv
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import pandas as pd
import SimpleITK as sitk
from joblib import Parallel, delayed

from rg.features.radiomics_ext import extract, icc_table, make_extractor
from rg.io_dicom import mask_perturb
from rg.utils import get_logger, load_config, n_cpus

log = get_logger("radiomics")


def one(cfg, pid, nifti_dir, stability):
    try:
        ct = sitk.ReadImage(str(nifti_dir / f"{pid}_ct.nii.gz"))
        m = sitk.ReadImage(str(nifti_dir / f"{pid}_mask.nii.gz"))
        full = extract(make_extractor(cfg), ct, m)
        stab = {}
        if stability:
            ex0 = make_extractor(cfg, original_only=True)
            for name, r in (("orig", 0), ("erode", -1), ("dilate", 1)):
                stab[name] = extract(ex0, ct, mask_perturb(m, r))
        return pid, full, stab, None
    except Exception as e:
        return pid, None, None, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    nifti = cfg["paths"]["processed"] / "nifti"
    pids = sorted(p.name.replace("_ct.nii.gz", "") for p in nifti.glob("*_ct.nii.gz"))
    stability = cfg["features"]["radiomics"]["stability"]
    jobs = args.jobs or n_cpus()
    log.info("PyRadiomics on %d tumours, %d workers, stability=%s", len(pids), jobs, stability)
    res = Parallel(n_jobs=jobs, verbose=5)(delayed(one)(cfg, p, nifti, stability) for p in pids)

    full, stab = {}, {"orig": {}, "erode": {}, "dilate": {}}
    for pid, f, s, err in res:
        if err:
            log.warning("%s failed: %s", pid, err)
            continue
        full[pid] = f
        for k, v in (s or {}).items():
            stab[k][pid] = v
    R = pd.DataFrame(full).T
    R.index.name = "pid"
    R.columns = ["R_" + c.replace("original_", "") for c in R.columns]
    out = cfg["paths"]["features"]
    R.to_csv(out / "R_radiomics.csv")
    log.info("Radiomics matrix %s", R.shape)
    if stability and stab["orig"]:
        versions = {k: pd.DataFrame(v).T for k, v in stab.items()}
        icc = icc_table(versions)
        icc.index = ["R_" + c.replace("original_", "") for c in icc.index]
        icc.to_csv(out / "R_radiomics_icc.csv")
        thr = cfg["features"]["radiomics"]["icc_threshold"]
        log.info("ICC >= %.2f for %d/%d original features", thr, int((icc >= thr).sum()), len(icc))


if __name__ == "__main__":
    main()
