#!/usr/bin/env python
"""Feature sets G (Hallmark ssGSEA + MCP-counter) and K (clinical), plus reference semantic labels.

Outputs (results/features/):
  G_pathways.csv            50 Hallmark ssGSEA scores + MCP-counter immune/stromal scores
  variants/G_pathways_zscore.csv   combined z-score gene-set scores (sensitivity analysis)
  K_clinical.csv            clinical covariates used as model inputs
  labels.csv                EGFR, KRAS, RFS/OS outcomes, site
  semantic_reference.csv    radiologist / pathology / measured references for concept validation
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import pandas as pd

from rg.clinical import CLINICAL_MODEL_COLS
from rg.omics import load_rnaseq, mcp_counter, read_gmt, ssgsea, zscore_scores
from rg.semantic import parse_aim, reference_labels
from rg.utils import get_logger, load_config

log = get_logger("omics")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    raw, proc, out = cfg["paths"]["raw"], cfg["paths"]["processed"], cfg["paths"]["features"]
    (out / "variants").mkdir(exist_ok=True)

    expr = load_rnaseq(raw / "rnaseq" / "GSE103584_R01_NSCLC_RNAseq.txt.gz", cfg["omics"]["min_expr_fraction"])
    sets = read_gmt(raw / "genesets" / "hallmark.gmt")
    ss = ssgsea(expr, sets, alpha=cfg["omics"]["ssgsea_alpha"])
    ss.columns = ["G_" + c for c in ss.columns]
    mcp_path = raw / "genesets" / "mcpcounter_genes.txt"
    expr_all = load_rnaseq(raw / "rnaseq" / "GSE103584_R01_NSCLC_RNAseq.txt.gz", filtered=False)
    mcp = mcp_counter(expr_all, mcp_path) if mcp_path.exists() else pd.DataFrame(index=expr.columns)
    mcp.columns = ["G_" + c for c in mcp.columns]
    G = ss.join(mcp)
    G.index.name = "pid"
    G.to_csv(out / "G_pathways.csv")
    z = zscore_scores(expr, sets)
    z.columns = ["G_" + c for c in z.columns]
    z.join(mcp).rename_axis("pid").to_csv(out / "variants" / "G_pathways_zscore.csv")
    log.info("G: %s", G.shape)

    clin = pd.read_csv(proc / "clinical.csv", index_col=0)
    K = clin[CLINICAL_MODEL_COLS].copy()
    K.columns = ["K_" + c for c in K.columns]
    K.rename_axis("pid").to_csv(out / "K_clinical.csv")
    labels = clin[["site", "egfr", "kras", "rfs_event", "rfs_days", "os_event", "os_days", "stage_advanced",
                   "histology", "age", "male", "smoking", "pack_years", "pT", "pN", "grade", "adjuvant"]]
    labels.rename_axis("pid").to_csv(out / "labels.csv")

    meta = pd.read_csv(proc / "imaging_meta.csv", index_col=0)
    aim = parse_aim(raw / "aim") if (raw / "aim").exists() else pd.DataFrame()
    ref = reference_labels(clin, meta, aim)
    ref.rename_axis("pid").to_csv(out / "semantic_reference.csv")
    log.info("Semantic reference columns: %s", list(ref.columns))


if __name__ == "__main__":
    main()
