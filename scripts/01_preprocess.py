#!/usr/bin/env python
"""DICOM CT + SEG -> cropped 1 mm isotropic NIfTI (CT, mask); clinical table; cohort table.

Outputs (data/processed/):
  nifti/<pid>_ct.nii.gz, nifti/<pid>_mask.nii.gz   1 mm iso, cropped to tumour bbox + 40 mm
  imaging_meta.csv     scanner/acquisition metadata + tumour volume per patient
  clinical.csv         tidy clinical + outcomes
  cohort.csv           availability flags (CT+mask, RNA, EGFR, RFS) used by all analyses
"""
from __future__ import annotations

import argparse
import shutil
import sys

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import SimpleITK as sitk
from joblib import Parallel, delayed

from rg.clinical import load_clinical
from rg.io_dicom import crop_to_mask, largest_component, read_ct_series, resample_iso, seg_to_mask
from rg.omics import normalise_pid
from rg.utils import get_logger, load_config, n_cpus

log = get_logger("preprocess")


def process_one(row, raw, out_dir, spacing, keep_lcc, cleanup):
    pid = normalise_pid(row["PatientID"])
    ct_path, m_path = out_dir / f"{pid}_ct.nii.gz", out_dir / f"{pid}_mask.nii.gz"
    try:
        ct_dir = raw / "dicom" / "CT" / row["ref_ct_uid"]
        seg_files = sorted((raw / "dicom" / "SEG" / row["seg_uid"]).glob("*.dcm"))
        if ct_path.exists() and m_path.exists():
            meta = {}
            if ct_dir.exists():
                _, _, meta = read_ct_series(ct_dir)
            ct_r, m_r = sitk.ReadImage(str(ct_path)), sitk.ReadImage(str(m_path))
        else:
            ct, sop_to_z, meta = read_ct_series(ct_dir)
            mask = seg_to_mask(seg_files[0], ct, sop_to_z)
            if keep_lcc:
                mask = largest_component(mask)
            ct_c, m_c = crop_to_mask(ct, mask, margin_mm=40.0)
            ct_r, m_r = resample_iso(ct_c, m_c, spacing)
            sitk.WriteImage(ct_r, str(ct_path), useCompression=True)
            sitk.WriteImage(m_r, str(m_path), useCompression=True)
        m = sitk.GetArrayFromImage(m_r)
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(m_r)
        meta.update(
            pid=pid,
            tumour_volume_ml=float(m.sum() * np.prod(m_r.GetSpacing()) / 1000.0),
            max_diameter_mm=float(stats.GetFeretDiameter(1)) if hasattr(stats, "GetFeretDiameter") else np.nan,
            ok=True,
        )
        if cleanup and ct_dir.exists():
            shutil.rmtree(ct_dir)
        return meta
    except Exception as e:  # keep going, record failure
        return {"pid": pid, "ok": False, "error": str(e)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--cleanup-dicom", action="store_true", help="delete CT DICOM after conversion")
    args = ap.parse_args()
    cfg = load_config(args.config)
    raw, proc = cfg["paths"]["raw"], cfg["paths"]["processed"]
    out_dir = proc / "nifti"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- imaging ----
    pairs_path = raw / "seg_ct_pairs.csv"
    if pairs_path.exists():
        pairs = pd.read_csv(pairs_path, dtype=str)
        prev = None
        if (proc / "imaging_meta.csv").exists():
            prev = pd.read_csv(proc / "imaging_meta.csv", index_col=0)
            done = [normalise_pid(p) in prev.index and bool(prev.loc[normalise_pid(p), "ok"])
                    and (out_dir / f"{normalise_pid(p)}_mask.nii.gz").exists() for p in pairs["PatientID"]]
            log.info("%d/%d pairs already converted; skipping them", sum(done), len(pairs))
            pairs = pairs[[not d for d in done]]
        jobs = args.jobs or n_cpus()
        log.info("Converting %d CT/SEG pairs with %d workers", len(pairs), jobs)
        res = Parallel(n_jobs=jobs, verbose=5)(
            delayed(process_one)(r, raw, out_dir, tuple(cfg["preprocess"]["spacing_mm"]),
                                 cfg["preprocess"]["keep_largest_component"], args.cleanup_dicom)
            for _, r in pairs.iterrows())
        meta = pd.DataFrame(res).set_index("pid") if res else pd.DataFrame(columns=["ok"])
        if prev is not None:
            meta = pd.concat([prev[~prev.index.isin(meta.index)], meta])
        meta.to_csv(proc / "imaging_meta.csv")
        bad = meta[~meta["ok"].astype(bool)]
        log.info("Imaging OK: %d, failed: %d", int(meta["ok"].astype(bool).sum()), len(bad))
        for pid, r in bad.iterrows():
            log.warning("  %s: %s", pid, r.get("error"))
    elif (proc / "imaging_meta.csv").exists():
        meta = pd.read_csv(proc / "imaging_meta.csv", index_col=0)
        log.info("No seg_ct_pairs.csv; using existing imaging_meta.csv")
    else:
        sys.exit("Run 00_download.py first (seg_ct_pairs.csv missing).")

    # ---- clinical ----
    clin = load_clinical(raw / "clinical")
    clin.index = [normalise_pid(i) for i in clin.index]
    clin.index.name = "pid"
    clin.to_csv(proc / "clinical.csv")

    # ---- RNA availability ----
    rna_ids = set()
    rna_path = raw / "rnaseq" / "GSE103584_R01_NSCLC_RNAseq.txt.gz"
    if rna_path.exists():
        hdr = pd.read_csv(rna_path, sep="\t", nrows=1, index_col=0)
        rna_ids = {normalise_pid(c) for c in hdr.columns}

    ok_img = set(meta.index[meta["ok"].astype(bool)])
    allp = sorted(set(clin.index) | ok_img | rna_ids)
    cohort = pd.DataFrame(index=pd.Index(allp, name="pid"))
    cohort["site"] = [p.split("-")[0] for p in cohort.index]
    cohort["in_clinical"] = cohort.index.isin(clin.index)
    cohort["has_ct_mask"] = cohort.index.isin(list(ok_img))
    cohort["has_rna"] = cohort.index.isin(list(rna_ids))
    cohort["has_egfr"] = cohort.index.isin(clin.index[clin["egfr"].notna()])
    cohort["has_rfs"] = cohort.index.isin(clin.index[clin["rfs_days"].notna()])
    cohort.to_csv(proc / "cohort.csv")
    flow = {
        "clinical": int(cohort["in_clinical"].sum()),
        "ct_mask": int(cohort["has_ct_mask"].sum()),
        "ct_mask_rna": int((cohort["has_ct_mask"] & cohort["has_rna"]).sum()),
        "ct_mask_egfr": int((cohort["has_ct_mask"] & cohort["has_egfr"]).sum()),
        "ct_mask_rfs": int((cohort["has_ct_mask"] & cohort["has_rfs"]).sum()),
        "ct_mask_rna_rfs": int((cohort["has_ct_mask"] & cohort["has_rna"] & cohort["has_rfs"]).sum()),
    }
    pd.Series(flow).to_json(cfg["paths"]["results"] / "cohort_flow.json", indent=2)
    log.info("Cohort flow: %s", flow)


if __name__ == "__main__":
    main()
