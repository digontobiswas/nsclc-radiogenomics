"""FMCIB (Pai et al., Nat Mach Intell 2024) 4096-d embeddings via the official package.

Uses fmcib.run.get_features, which does its own preprocessing (patch around the seed point) and
downloads the weights on first use. The seed point is the tumour centroid in physical (LPS) mm.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import SimpleITK as sitk


def load_fmcib(cfg):
    """Trigger the weight download (used by 00_download.py --prefetch-models)."""
    from fmcib.models import fmcib_model  # noqa: F401

    return fmcib_model()


def centroid_mm(mask_path: Path, shift_mm=(0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    m = sitk.ReadImage(str(mask_path))
    st = sitk.LabelShapeStatisticsImageFilter()
    st.Execute(m)
    c = st.GetCentroid(1)
    return tuple(float(a + b) for a, b in zip(c, shift_mm))


def fmcib_features(rows: list[dict], work_csv: Path) -> pd.DataFrame:
    """rows: dicts with pid, image_path, coordX/Y/Z. Returns pid x 4096 DataFrame."""
    from fmcib.run import get_features

    df = pd.DataFrame(rows)
    df[["image_path", "coordX", "coordY", "coordZ"]].to_csv(work_csv, index=False)
    feats = get_features(str(work_csv))
    cols = [c for c in feats.columns if str(c).startswith("pred_")]
    out = feats[cols].copy()
    out.index = df["pid"].values
    out.columns = [f"fmcib_{i}" for i in range(len(cols))]
    return out
