#!/usr/bin/env python
"""Build a small synthetic dataset to smoke-test the pipeline end to end (no downloads needed).

Writes TCIA-style clinical CSV, a GEO-style RNA-seq matrix, gene-set files and 1 mm NIfTI tumours
into the paths of the given config. Radiomics can be faked (--fake-radiomics) where PyRadiomics
cannot be installed (e.g. Windows without a C compiler).

  python scripts/make_synthetic.py --config smoke_config.yaml --n 60 --fake-radiomics
"""
from __future__ import annotations

import argparse
import gzip

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import SimpleITK as sitk

from rg.utils import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--fake-radiomics", action="store_true")
    ap.add_argument("--fake-fmcib", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(1)
    raw, proc, feat = cfg["paths"]["raw"], cfg["paths"]["processed"], cfg["paths"]["features"]
    n = args.n
    pids = [f"R01-{i:03d}" for i in range(1, n + 1)]
    latent = rng.normal(size=n)  # shared biology driving image, genes and outcome

    # ---- clinical (TCIA-like column names)
    egfr = np.where(rng.random(n) < 1 / (1 + np.exp(-(latent - 0.8))), "Mutant", "Wildtype")
    egfr[rng.random(n) < 0.08] = "Unknown"
    ct_date = pd.Timestamp("2010-01-01") + pd.to_timedelta(rng.integers(0, 1000, n), unit="D")
    t_event = rng.exponential(1500 * np.exp(-0.6 * latent))
    t_cens = rng.uniform(300, 3000, n)
    rec = t_event < t_cens
    dead = rng.random(n) < 0.3
    clin = pd.DataFrame({
        "Case ID": pids, "Patient affiliation": "Stanford",
        "Age at Histological Diagnosis": rng.integers(45, 85, n), "Gender": rng.choice(["Male", "Female"], n),
        "Smoking status": rng.choice(["Current", "Former", "Nonsmoker"], n), "Pack Years": rng.integers(0, 80, n),
        "%GG": rng.choice(["0%", ">0 - 25%", "25 - 50%", "50 - 75%", "75 - < 100%"], n),
        "Histology ": rng.choice(["Adenocarcinoma", "Squamous cell carcinoma", "NSCLC NOS (not otherwise specified)"], n, p=[.7, .25, .05]),
        "Pathological T stage": rng.choice(["T1a", "T1b", "T2a", "T2b", "T3", "T4"], n),
        "Pathological N stage": rng.choice(["N0", "N1", "N2"], n, p=[.7, .2, .1]),
        "Pathological M stage": "M0", "Histopathological Grade": rng.choice(["G1 Well differentiated", "G2 Moderately differentiated", "G3 Poorly differentiated"], n),
        "Lymphovascular invasion": rng.choice(["Absent", "Present"], n),
        "Pleural invasion (elastic, visceral, or parietal)": rng.choice(["No", "Yes"], n),
        "EGFR mutation status": egfr, "KRAS mutation status": rng.choice(["Mutant", "Wildtype"], n, p=[.25, .75]),
        "ALK translocation status": "Wildtype", "Adjuvant Treatment": rng.choice(["Yes", "No"], n),
        "Recurrence": np.where(rec, "yes", "no"),
        "Date of Recurrence": [(d + pd.Timedelta(days=int(t))).strftime("%m/%d/%Y") if r else "" for d, t, r in zip(ct_date, t_event, rec)],
        "Date of Last Known Alive": [(d + pd.Timedelta(days=int(min(t1, t2) + 30))).strftime("%m/%d/%Y") for d, t1, t2 in zip(ct_date, t_event, t_cens)],
        "Survival Status": np.where(dead, "Dead", "Alive"),
        "Date of Death": [(d + pd.Timedelta(days=int(min(t1, t2) + 60))).strftime("%m/%d/%Y") if x else "" for d, t1, t2, x in zip(ct_date, t_event, t_cens, dead)],
        "CT Date": [d.strftime("%m/%d/%Y") for d in ct_date],
    })
    (raw / "clinical").mkdir(parents=True, exist_ok=True)
    clin.to_csv(raw / "clinical" / "clinical.csv", index=False)

    # ---- gene sets + RNA-seq
    genes = [f"GENE{i}" for i in range(3000)]
    sets = {f"HALLMARK_SET_{k}": list(rng.choice(genes, 40, replace=False)) for k in range(20)}
    (raw / "genesets").mkdir(parents=True, exist_ok=True)
    with open(raw / "genesets" / "hallmark.gmt", "w") as fh:
        for k, g in sets.items():
            fh.write(k + "\tna\t" + "\t".join(g) + "\n")
    mk = pd.DataFrame({"HUGO symbols": rng.choice(genes, 40, replace=False),
                       "Cell population": np.repeat(["T cells", "B lineage", "Fibroblasts", "Endothelial cells"], 10),
                       "ENTREZID": 0, "ENSEMBL ID": ""})
    mk.to_csv(raw / "genesets" / "mcpcounter_genes.txt", sep="\t", index=False)
    expr = rng.lognormal(3, 1, (len(genes), n))
    for g in sets["HALLMARK_SET_0"]:
        expr[genes.index(g)] *= np.exp(0.8 * latent)
    rna = pd.DataFrame(expr, index=genes, columns=pids[: int(n * 0.9)] + [f"X{i}" for i in range(n - int(n * 0.9))])
    rna = rna[pids[: int(n * 0.9)]]
    (raw / "rnaseq").mkdir(parents=True, exist_ok=True)
    with gzip.open(raw / "rnaseq" / "GSE103584_R01_NSCLC_RNAseq.txt.gz", "wt") as fh:
        rna.to_csv(fh, sep="\t")

    # ---- NIfTI tumours (1 mm iso): ellipsoids with texture inside lung-like background
    nd = proc / "nifti"
    nd.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, pid in enumerate(pids):
        s = 64
        zz, yy, xx = np.mgrid[:s, :s, :s] - s / 2
        r = 8 + 4 * (latent[i] + 2) / 2
        shape = (zz / r) ** 2 + (yy / (r * rng.uniform(.7, 1.3))) ** 2 + (xx / (r * rng.uniform(.7, 1.3))) ** 2
        spic = 0.15 * np.sin(np.arctan2(yy, xx) * (6 + int(3 * max(latent[i], 0))))
        m = (shape < 1 + spic).astype(np.uint8)
        ct = rng.normal(-800, 60, (s, s, s))
        ct[m > 0] = rng.normal(30 + 10 * latent[i], 25 + 10 * abs(latent[i]), int(m.sum()))
        img = sitk.GetImageFromArray(ct.astype(np.float32))
        msk = sitk.GetImageFromArray(m)
        for im in (img, msk):
            im.SetSpacing((1.0, 1.0, 1.0))
        sitk.WriteImage(img, str(nd / f"{pid}_ct.nii.gz"), useCompression=True)
        sitk.WriteImage(msk, str(nd / f"{pid}_mask.nii.gz"), useCompression=True)
        meta.append({"pid": pid, "ok": True, "tumour_volume_ml": m.sum() / 1000, "slice_thickness": 1.25})
    pd.DataFrame(meta).set_index("pid").to_csv(proc / "imaging_meta.csv")

    if args.fake_radiomics:
        names = [f"{t}_{c}_{f}" for t in ("shape", "firstorder", "glcm") for c in ("a", "b") for f in range(10)]
        R = pd.DataFrame(rng.normal(size=(n, len(names))) + latent[:, None] * rng.normal(0, .5, len(names)),
                         index=pd.Index(pids, name="pid"), columns=["R_" + x for x in names])
        Rw = R.add_prefix("W").rename(columns=lambda c: "R_wavelet-LLH_" + c[3:])
        pd.concat([R, Rw], axis=1).to_csv(feat / "R_radiomics.csv")
        pd.Series(rng.uniform(0.5, 1, len(names)), index=["R_" + x for x in names], name="icc").to_csv(feat / "R_radiomics_icc.csv")
    if args.fake_fmcib:
        F = pd.DataFrame(rng.normal(size=(n, 64)) + latent[:, None] * 0.3, index=pd.Index(pids, name="pid"),
                         columns=[f"F_fmcib_{j}" for j in range(64)])
        F.to_csv(feat / "F_fmcib.csv")
    print("synthetic data written")


if __name__ == "__main__":
    main()
