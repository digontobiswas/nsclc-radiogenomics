"""RNA-seq loading, ssGSEA Hallmark scores and MCP-counter immune/stromal scores."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import get_logger

log = get_logger("omics")


def load_rnaseq(path: Path, min_expr_fraction: float = 0.2, filtered: bool = True,
                max_linear: float = 1e5) -> pd.DataFrame:
    """Return genes x samples on log2(x+1) scale. Sample ids normalised to R01-xxx style.

    GSE103584 stores normalised expression (FPKM-like, smallest value ~0.12) and leaves genes
    that were not detected in a sample EMPTY. Empty cells therefore mean "not expressed" and are
    set to 0, not imputed. A handful of implausible values (up to 2e9) are capped at `max_linear`
    before the log. With filtered=True genes expressed in < min_expr_fraction of samples are
    dropped (for ssGSEA); MCP-counter uses filtered=False so low-abundance markers are kept.
    """
    df = pd.read_csv(path, sep="\t", index_col=0, compression="infer")
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = df.index.astype(str).str.strip()
    df = df[~df.index.duplicated()]
    df.columns = [normalise_pid(c) for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    n_na = int(df.isna().sum().sum())
    n_cap = int((df > max_linear).sum().sum())
    log.info("RNA-seq raw: %d genes x %d samples; %d empty cells set to 0 (not detected); %d values > %.0g capped",
             df.shape[0], df.shape[1], n_na, n_cap, max_linear)
    df = df.fillna(0.0).clip(lower=0, upper=max_linear)
    df = np.log2(df + 1)
    if filtered:
        keep = (df > 0).mean(axis=1) >= min_expr_fraction
        df = df[keep]
    log.info("RNA-seq: %d genes x %d samples (%s)", *df.shape, "filtered" if filtered else "unfiltered")
    return df


def normalise_pid(x: str) -> str:
    x = str(x).strip()
    m = re.search(r"(R01|AMC)[-_ ]?(\d+)", x, flags=re.I)
    if m:
        return f"{m.group(1).upper()}-{int(m.group(2)):03d}"
    return x


def read_gmt(path: Path) -> dict[str, list[str]]:
    sets = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].strip()
            genes = [g.split(",")[0].strip() for g in parts[2:] if g.strip()]
            # Enrichr text format puts genes from column 2 with empty column 1
            if not genes and parts[1]:
                genes = [parts[1]]
            sets[name] = genes
    return sets


def clean_set_name(n: str) -> str:
    n = n.replace("HALLMARK_", "")
    return re.sub(r"[^A-Za-z0-9]+", "_", n).strip("_").upper()


def ssgsea(expr: pd.DataFrame, gene_sets: dict[str, list[str]], alpha: float = 0.25,
           min_size: int = 10, normalise: bool = True) -> pd.DataFrame:
    """Single-sample GSEA (Barbie et al. 2009) as implemented in GSVA::gsva(method='ssgsea').

    expr: genes x samples. Returns samples x gene sets.
    """
    genes = expr.index.values
    gidx = {g: i for i, g in enumerate(genes)}
    X = expr.values
    n_genes, n_samp = X.shape
    # ranks 1..N (ties averaged, as R's rank()) per sample
    R = pd.DataFrame(X).rank(axis=0, method="average").values
    sets = {}
    for name, gs in gene_sets.items():
        idx = np.array(sorted({gidx[g] for g in gs if g in gidx}), dtype=int)
        if len(idx) >= min_size:
            sets[name] = idx
    log.info("ssGSEA: %d/%d gene sets with >= %d genes present", len(sets), len(gene_sets), min_size)
    out = np.zeros((n_samp, len(sets)))
    for j in range(n_samp):
        order = np.argsort(-R[:, j], kind="mergesort")
        w = np.abs(R[order, j]) ** alpha
        pos = np.empty(n_genes, dtype=int)
        pos[order] = np.arange(n_genes)
        for k, idx in enumerate(sets.values()):
            hit = np.zeros(n_genes, dtype=bool)
            hit[pos[idx]] = True
            hw = np.where(hit, w, 0.0)
            p_hit = np.cumsum(hw) / hw.sum()
            p_miss = np.cumsum(~hit) / (n_genes - hit.sum())
            out[j, k] = np.sum(p_hit - p_miss)
    if normalise:
        out = out / (out.max() - out.min())
    return pd.DataFrame(out, index=expr.columns, columns=[clean_set_name(s) for s in sets])


def zscore_scores(expr: pd.DataFrame, gene_sets: dict[str, list[str]], min_size: int = 10) -> pd.DataFrame:
    """Combined z-score (Lee et al. 2008) gene-set scores; used as a sensitivity analysis."""
    z = expr.sub(expr.mean(axis=1), axis=0).div(expr.std(axis=1).replace(0, np.nan), axis=0).fillna(0)
    res = {}
    for name, gs in gene_sets.items():
        g = [x for x in gs if x in z.index]
        if len(g) >= min_size:
            res[clean_set_name(name)] = z.loc[g].sum(axis=0) / np.sqrt(len(g))
    return pd.DataFrame(res)


def mcp_counter(expr: pd.DataFrame, markers_path: Path) -> pd.DataFrame:
    """MCP-counter (Becht et al. 2016): mean log2 expression of population-specific markers."""
    mk = pd.read_csv(markers_path, sep="\t")
    sym = [c for c in mk.columns if "hugo" in c.lower()][0]
    pop = [c for c in mk.columns if "population" in c.lower()][0]
    res = {}
    for p, g in mk.groupby(pop):
        genes = [x for x in g[sym].astype(str) if x in expr.index]
        if len(genes) >= 1:
            res["MCP_" + re.sub(r"[^A-Za-z0-9]+", "_", p).strip("_").upper()] = expr.loc[genes].mean(axis=0)
        log.info("MCP-counter %-28s %d/%d markers present", p, len(genes), len(g))
    return pd.DataFrame(res)
