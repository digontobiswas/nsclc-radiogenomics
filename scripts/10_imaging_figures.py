#!/usr/bin/env python
"""CT image figures: what the models actually see, and where BiomedCLIP finds each concept.

Outputs (results/figures, 300 dpi PNG + PDF; results/imaging/):
  fig2b_ct_examples        4 patients (EGFR-mutant / wild-type, high / low ground-glass score):
                           axial CT at the largest tumour cross-section with the segmentation
                           contour, plus the 224-px lung-window crop fed to BiomedCLIP / ResNet-50
  fig7b_concept_saliency   occlusion maps of BiomedCLIP concept scores (ground glass, spiculation,
                           pleural contact, necrosis/heterogeneity) on the same crops
  imaging/example_patients.csv     who was shown and why, with concept scores and references
  imaging/saliency_<pid>.npz       raw occlusion maps (all 13 concepts)

Occlusion saliency: a 32-px grey patch slides over the crop (stride 16); the drop in a concept
score when a region is hidden is that region's contribution. Model-agnostic and needs no gradients.
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from PIL import Image  # noqa: E402

from rg.features.concepts import CONCEPTS  # noqa: E402
from rg.utils import disk_cache, get_logger, load_config, set_torch_threads  # noqa: E402

log = get_logger("imgfig")
SHOW_CONCEPTS = ["ground_glass", "spiculation", "pleural_contact", "necrosis_heterogeneity"]


def pick_patients(T: pd.DataFrame, labels: pd.DataFrame, ref: pd.DataFrame, avail: set[str]) -> pd.DataFrame:
    d = T.join(labels[["egfr"]], how="inner").join(ref, how="left")
    d = d[d.index.isin(avail) & d["egfr"].notna()]
    picks = []
    for status, lab in ((1, "EGFR-mutant"), (0, "EGFR wild-type")):
        g = d[d["egfr"] == status].sort_values("T_ground_glass")
        if len(g) == 0:
            continue
        picks.append((g.index[-1], lab, "highest ground-glass score"))
        if len(g) > 1:
            picks.append((g.index[0], lab, "lowest ground-glass score"))
    out = d.loc[[p for p, _, _ in picks]].copy()
    out["group"] = [lab for _, lab, _ in picks]
    out["reason"] = [r for _, _, r in picks]
    return out


def largest_slice(ct: sitk.Image, mask: sitk.Image):
    a = sitk.GetArrayFromImage(ct).astype(np.float32)
    m = sitk.GetArrayFromImage(mask) > 0
    z = int(np.argmax(m.sum(axis=(1, 2))))
    return a[z], m[z]


def lung_window(x, window):
    lo, hi = window
    return np.clip((x - lo) / (hi - lo), 0, 1)


def occlusion_maps(enc, img: Image.Image, patch=32, stride=16, batch=32) -> dict[str, np.ndarray]:
    """Return concept -> 224x224 map of (baseline score - occluded score)."""
    base = np.asarray(img).astype(np.float32)
    fill = base.mean(axis=(0, 1), keepdims=True)
    H = base.shape[0]
    coords = [(y, x) for y in range(0, H - patch + 1, stride) for x in range(0, H - patch + 1, stride)]
    ims = []
    for y, x in coords:
        o = base.copy()
        o[y:y + patch, x:x + patch] = fill
        ims.append(Image.fromarray(o.astype(np.uint8)))
    emb0 = enc.encode_images([img])
    s0 = enc.concept_scores(emb0)
    embs = np.concatenate([enc.encode_images(ims[i:i + batch]) for i in range(0, len(ims), batch)])
    occl = [enc.concept_scores(e[None]) for e in embs]
    maps = {}
    for c in CONCEPTS:
        acc, cnt = np.zeros((H, H)), np.zeros((H, H))
        for (y, x), sc in zip(coords, occl):
            drop = s0[f"concept_{c}"] - sc[f"concept_{c}"]
            acc[y:y + patch, x:x + patch] += drop
            cnt[y:y + patch, x:x + patch] += 1
        maps[c] = acc / np.maximum(cnt, 1)
    return maps


def save(fig, path):
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    feat, F = cfg["paths"]["features"], cfg["paths"]["figures"]
    out = cfg["paths"]["results"] / "imaging"
    out.mkdir(parents=True, exist_ok=True)
    nifti = cfg["paths"]["processed"] / "nifti"
    d = cfg["features"]["deep2d"]
    window = tuple(d["window"])

    T = pd.read_csv(feat / "T_concepts.csv", index_col=0)
    labels = pd.read_csv(feat / "labels.csv", index_col=0)
    ref = pd.read_csv(feat / "semantic_reference.csv", index_col=0)
    avail = {p.name.replace("_mask.nii.gz", "") for p in nifti.glob("*_mask.nii.gz")}
    picks = pick_patients(T, labels, ref, avail)
    picks.to_csv(out / "example_patients.csv")
    log.info("Example patients: %s", list(zip(picks.index, picks["group"], picks["reason"])))

    from rg.features.deep2d import BiomedCLIPEncoder, tumour_slices

    set_torch_threads(args.threads)
    enc = None
    crops, maps = {}, {}
    for pid in picks.index:
        ct = sitk.ReadImage(str(nifti / f"{pid}_ct.nii.gz"))
        m = sitk.ReadImage(str(nifti / f"{pid}_mask.nii.gz"))
        crops[pid] = tumour_slices(ct, m, 1, d["context_margin"], d["min_crop_mm"], window)[0]

        def run(pid=pid):
            nonlocal enc
            if enc is None:
                enc = BiomedCLIPEncoder(cfg["features"]["biomedclip"]["hf_id"])
            return occlusion_maps(enc, crops[pid])
        maps[pid] = disk_cache(f"occl_{pid}", (pid, np.asarray(crops[pid]), list(CONCEPTS)), run)
        np.savez_compressed(out / f"saliency_{pid}.npz", **maps[pid])
        log.info("Saliency done for %s", pid)

    # ---------------- fig2b: CT examples
    n = len(picks)
    fig, axes = plt.subplots(2, n, figsize=(3.3 * n, 6.8))
    axes = np.atleast_2d(axes).reshape(2, n)
    for j, pid in enumerate(picks.index):
        ct = sitk.ReadImage(str(nifti / f"{pid}_ct.nii.gz"))
        m = sitk.ReadImage(str(nifti / f"{pid}_mask.nii.gz"))
        sl, ms = largest_slice(ct, m)
        ax = axes[0, j]
        ax.imshow(lung_window(sl, window), cmap="gray")
        ax.contour(ms, levels=[0.5], colors="#ff3b30", linewidths=1.0)
        r = picks.loc[pid]
        vol = r.get("tumour_volume_ml", np.nan)
        title = f"{pid}\n{r['group']}"
        if pd.notna(vol):
            title += f", {vol:.1f} mL"
        ax.set_title(title, fontsize=8)
        ax.axis("off")
        ax = axes[1, j]
        ax.imshow(np.asarray(crops[pid]))
        gg = r.get("gg_ordinal", np.nan)
        cap = f"BiomedCLIP input (224 px)\nGGO score {r['T_ground_glass']:+.2f}"
        if pd.notna(gg):
            cap += f"; radiologist GG grade {gg:.0f}"
        ax.set_title(cap, fontsize=7)
        ax.axis("off")
    axes[0, 0].text(-0.08, 0.5, "Axial CT, largest tumour section\n(1 mm iso, lung window)", rotation=90,
                    va="center", ha="right", transform=axes[0, 0].transAxes, fontsize=8)
    fig.suptitle("Segmented NSCLC CT examples (red: tumour segmentation)", fontsize=10)
    fig.tight_layout()
    save(fig, F / "fig2b_ct_examples")

    # ---------------- fig7b: concept saliency
    cs = [c for c in SHOW_CONCEPTS if c in CONCEPTS]
    fig, axes = plt.subplots(n, len(cs) + 1, figsize=(2.6 * (len(cs) + 1), 2.6 * n))
    axes = np.atleast_2d(axes)
    for i, pid in enumerate(picks.index):
        img = np.asarray(crops[pid])
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"{pid} ({picks.loc[pid, 'group']})", fontsize=7)
        for j, c in enumerate(cs, start=1):
            s = maps[pid][c]
            v = np.nanmax(np.abs(s)) or 1.0
            axes[i, j].imshow(img[..., 0], cmap="gray")
            axes[i, j].imshow(s, cmap="RdBu_r", vmin=-v, vmax=v, alpha=0.55)
            axes[i, j].set_title(f"{c.replace('_', ' ')}\nscore {picks.loc[pid, 'T_' + c]:+.2f}", fontsize=7)
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle("BiomedCLIP concept occlusion saliency (red: region raises the concept score)", fontsize=10)
    fig.tight_layout()
    save(fig, F / "fig7b_concept_saliency")
    log.info("Imaging figures written")


if __name__ == "__main__":
    main()
