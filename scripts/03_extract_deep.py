#!/usr/bin/env python
"""Pretrained deep features (no training).

  V  BiomedCLIP image embedding (512-d)            -> V_biomedclip.csv
  T  BiomedCLIP zero-shot concept scores (13)      -> T_concepts.csv
  C  ImageNet ResNet-50 on the same 2D slices      -> C_resnet50.csv  (vision-only 2D control)
  F  FMCIB 3D CT foundation model (4096-d)         -> F_fmcib.csv     (optional)

Variants for ablations / robustness go to results/features/variants/:
  *_k{1,5}       number of slices pooled
  *_erode/_dilate  mask perturbed by 2 mm (changes slice choice and crop)
  T_concepts_single   one prompt per concept side (prompt-ensemble ablation)
  F_fmcib_shift{+,-}  seed point moved 3 mm

Usage: python scripts/03_extract_deep.py --models biomedclip resnet50 fmcib
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import SimpleITK as sitk

from rg.io_dicom import mask_perturb
from rg.utils import get_logger, load_config, seed_everything, set_torch_threads

log = get_logger("deep")


def run_2d(cfg, enc, pids, nifti, out, var_dir):
    from rg.features.deep2d import tumour_slices

    d = cfg["features"]["deep2d"]
    main_k = d["n_slices"]
    ks = sorted(set(d["ablation_slices"]) | {main_k})
    emb = {f"k{k}": {} for k in ks}
    emb.update({"erode": {}, "dilate": {}})
    conc = {"main": {}, "single": {}, "erode": {}, "dilate": {}}
    is_clip = enc.name == "biomedclip"
    t0 = time.time()
    for i, pid in enumerate(pids):
        ct = sitk.ReadImage(str(nifti / f"{pid}_ct.nii.gz"))
        m = sitk.ReadImage(str(nifti / f"{pid}_mask.nii.gz"))
        settings = [(f"k{k}", m, k) for k in ks]
        settings += [("erode", mask_perturb(m, -2), main_k), ("dilate", mask_perturb(m, 2), main_k)]
        for name, mm, k in settings:
            imgs = tumour_slices(ct, mm, k, d["context_margin"], d["min_crop_mm"], tuple(d["window"]))
            e = enc.encode_images(imgs)
            emb[name][pid] = e.mean(axis=0)
            if is_clip:
                if name == f"k{main_k}":
                    conc["main"][pid] = enc.concept_scores(e)
                    conc["single"][pid] = enc.concept_scores(e, single=True)
                elif name in ("erode", "dilate"):
                    conc[name][pid] = enc.concept_scores(e)
        if (i + 1) % 10 == 0:
            log.info("%s: %d/%d tumours (%.1f s/tumour)", enc.name, i + 1, len(pids), (time.time() - t0) / (i + 1))

    code = "V" if is_clip else "C"
    prefix = f"{code}_{enc.name}"

    def frame(dct):
        df = pd.DataFrame(dct).T
        df.columns = [f"{prefix}_{j}" for j in range(df.shape[1])]
        df.index.name = "pid"
        return df

    frame(emb[f"k{main_k}"]).to_csv(out / f"{prefix}.csv")
    for name, dct in emb.items():
        if name != f"k{main_k}":
            frame(dct).to_csv(var_dir / f"{prefix}_{name}.csv")
    if is_clip:
        for name, dct in conc.items():
            df = pd.DataFrame(dct).T
            df.columns = ["T_" + c.replace("concept_", "") for c in df.columns]
            df.index.name = "pid"
            df.to_csv(out / "T_concepts.csv" if name == "main" else var_dir / f"T_concepts_{name}.csv")
    log.info("%s done in %.1f min", enc.name, (time.time() - t0) / 60)


def run_fmcib(cfg, pids, nifti, out, var_dir):
    from rg.features.fmcib import centroid_mm, fmcib_features

    for tag, shift in (("main", (0, 0, 0)), ("shift+", (3, 3, 3)), ("shift-", (-3, -3, -3))):
        rows = []
        for pid in pids:
            c = centroid_mm(nifti / f"{pid}_mask.nii.gz", shift)
            rows.append(dict(pid=pid, image_path=str((nifti / f"{pid}_ct.nii.gz").resolve()),
                             coordX=c[0], coordY=c[1], coordZ=c[2]))
        t0 = time.time()
        F = fmcib_features(rows, var_dir / f"fmcib_input_{tag}.csv")
        F.columns = ["F_" + c for c in F.columns]
        F.index.name = "pid"
        F.to_csv(out / "F_fmcib.csv" if tag == "main" else var_dir / f"F_fmcib_{tag}.csv")
        log.info("FMCIB %s: %s in %.1f min", tag, F.shape, (time.time() - t0) / 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="+", default=["biomedclip", "resnet50", "fmcib"])
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["modelling"]["seed"])
    n = set_torch_threads(args.threads)
    log.info("torch threads: %d", n)
    nifti = cfg["paths"]["processed"] / "nifti"
    out = cfg["paths"]["features"]
    var_dir = out / "variants"
    var_dir.mkdir(exist_ok=True)
    pids = sorted(p.name.replace("_ct.nii.gz", "") for p in nifti.glob("*_ct.nii.gz"))
    log.info("%d tumours", len(pids))

    for mname in args.models:
        try:
            if mname == "biomedclip":
                from rg.features.deep2d import BiomedCLIPEncoder

                run_2d(cfg, BiomedCLIPEncoder(cfg["features"]["biomedclip"]["hf_id"]), pids, nifti, out, var_dir)
            elif mname == "resnet50":
                from rg.features.deep2d import ResNet50Encoder

                run_2d(cfg, ResNet50Encoder(), pids, nifti, out, var_dir)
            elif mname == "fmcib":
                run_fmcib(cfg, pids, nifti, out, var_dir)
        except Exception as e:
            log.error("%s failed: %s", mname, e)
            if mname != "fmcib":
                raise
            log.warning("FMCIB is optional; analyses run without feature set F.")


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
