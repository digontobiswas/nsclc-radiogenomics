"""Shared helpers: config, paths, logging, seeding, CPU threads."""
from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    # Resolve paths relative to repository root; allow env override (e.g. scratch on HPC).
    data_root = os.environ.get("RG_DATA_ROOT")
    for key, val in cfg["paths"].items():
        p = Path(val)
        if not p.is_absolute():
            base = Path(data_root) if (data_root and key in ("raw", "processed")) else ROOT
            p = base / p
        cfg["paths"][key] = p
        p.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cfg["paths"]["models_cache"] / "hf"))
    os.environ.setdefault("TORCH_HOME", str(cfg["paths"]["models_cache"] / "torch"))
    return cfg


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def n_cpus() -> int:
    """CPUs granted by SLURM if present, else all visible cores."""
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "RG_NCPUS"):
        if os.environ.get(var):
            try:
                return max(1, int(os.environ[var]))
            except ValueError:
                pass
    try:
        return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except AttributeError:
        return os.cpu_count() or 1


def set_torch_threads(n: int | None = None) -> int:
    import torch

    n = n or n_cpus()
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(max(1, min(4, n // 4)))
    except RuntimeError:
        pass
    return n


def read_table(path: Path, index_col: str | int = 0):
    import pandas as pd

    df = pd.read_csv(path, index_col=index_col)
    df.index = df.index.astype(str)
    return df
