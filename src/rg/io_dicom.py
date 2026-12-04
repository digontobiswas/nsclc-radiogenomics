"""DICOM CT + DICOM SEG -> aligned SimpleITK images, cropping and resampling."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk


def read_ct_series(series_dir: Path) -> tuple[sitk.Image, dict, dict]:
    """Read a CT series. Returns image, {SOPInstanceUID: z-index}, acquisition metadata."""
    reader = sitk.ImageSeriesReader()
    uids = reader.GetGDCMSeriesIDs(str(series_dir))
    if not uids:
        raise RuntimeError(f"No DICOM series in {series_dir}")
    # Use the series with most files if the folder holds more than one.
    files = max((reader.GetGDCMSeriesFileNames(str(series_dir), u) for u in uids), key=len)
    reader.SetFileNames(files)
    img = reader.Execute()
    img = sitk.Cast(img, sitk.sitkFloat32)
    sop_to_z = {}
    meta = {}
    for z, f in enumerate(files):
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        sop_to_z[str(ds.SOPInstanceUID)] = z
        if z == 0:
            meta = {
                "manufacturer": str(ds.get("Manufacturer", "")),
                "model": str(ds.get("ManufacturerModelName", "")),
                "kvp": _num(ds.get("KVP")),
                "slice_thickness": _num(ds.get("SliceThickness")),
                "pixel_spacing": _num(ds.PixelSpacing[0]) if "PixelSpacing" in ds else np.nan,
                "convolution_kernel": str(ds.get("ConvolutionKernel", "")),
                "contrast": str(ds.get("ContrastBolusAgent", "")) != "",
                "n_slices": len(files),
            }
    return img, sop_to_z, meta


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def seg_to_mask(seg_path: Path, ct: sitk.Image, sop_to_z: dict) -> sitk.Image:
    """Rasterise a DICOM SEG (binary or fractional) onto the CT grid (union of all segments)."""
    ds = pydicom.dcmread(str(seg_path))
    frames = ds.pixel_array
    if frames.ndim == 2:
        frames = frames[None]
    if str(ds.get("SegmentationType", "BINARY")).upper() == "FRACTIONAL":
        maxv = float(ds.get("MaximumFractionalValue", frames.max() or 1))
        frames = frames >= 0.5 * maxv
    frames = frames.astype(bool)

    size = ct.GetSize()  # (x, y, z)
    mask = np.zeros((size[2], size[1], size[0]), dtype=np.uint8)
    pffg = ds.PerFrameFunctionalGroupsSequence
    n_placed = 0
    for i, fr in enumerate(frames):
        if not fr.any():
            continue
        g = pffg[i]
        z = None
        try:
            src = g.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID
            z = sop_to_z.get(str(src))
        except (AttributeError, IndexError):
            pass
        if z is None:
            try:
                pos = [float(v) for v in g.PlanePositionSequence[0].ImagePositionPatient]
                idx = ct.TransformPhysicalPointToContinuousIndex(pos)
                z = int(round(idx[2]))
            except (AttributeError, IndexError):
                continue
        if not (0 <= z < size[2]):
            continue
        if fr.shape != (size[1], size[0]):
            raise RuntimeError(f"SEG frame shape {fr.shape} != CT slice {(size[1], size[0])}")
        mask[z] |= fr.astype(np.uint8)
        n_placed += 1
    if n_placed == 0 or mask.sum() == 0:
        raise RuntimeError("SEG produced an empty mask on the referenced CT")
    out = sitk.GetImageFromArray(mask)
    out.CopyInformation(ct)
    return out


def largest_component(mask: sitk.Image) -> sitk.Image:
    cc = sitk.ConnectedComponent(mask > 0)
    cc = sitk.RelabelComponent(cc, sortByObjectSize=True)
    out = sitk.Cast(cc == 1, sitk.sitkUInt8)
    out.CopyInformation(mask)
    return out


def crop_to_mask(ct: sitk.Image, mask: sitk.Image, margin_mm: float = 40.0):
    """Crop CT and mask to the mask bounding box plus a margin (keeps files small)."""
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(mask)
    x, y, z, sx, sy, sz = stats.GetBoundingBox(1)
    sp = ct.GetSpacing()
    m = [int(np.ceil(margin_mm / s)) for s in sp]
    lo = [max(0, x - m[0]), max(0, y - m[1]), max(0, z - m[2])]
    size = ct.GetSize()
    hi = [min(size[0], x + sx + m[0]), min(size[1], y + sy + m[1]), min(size[2], z + sz + m[2])]
    ext = [h - l for h, l in zip(hi, lo)]
    return sitk.RegionOfInterest(ct, ext, lo), sitk.RegionOfInterest(mask, ext, lo)


def resample_iso(ct: sitk.Image, mask: sitk.Image, spacing=(1.0, 1.0, 1.0)):
    old_sp = np.array(ct.GetSpacing())
    old_sz = np.array(ct.GetSize())
    new_sz = [int(round(s)) for s in old_sz * old_sp / np.array(spacing)]
    common = dict(
        size=new_sz,
        outputOrigin=ct.GetOrigin(),
        outputSpacing=spacing,
        outputDirection=ct.GetDirection(),
    )
    ct_r = sitk.Resample(ct, transform=sitk.Transform(), interpolator=sitk.sitkBSpline,
                         defaultPixelValue=-1024.0, outputPixelType=sitk.sitkFloat32, **common)
    m_r = sitk.Resample(sitk.Cast(mask, sitk.sitkFloat32), transform=sitk.Transform(),
                        interpolator=sitk.sitkLinear, defaultPixelValue=0.0,
                        outputPixelType=sitk.sitkFloat32, **common)
    m_r = sitk.Cast(m_r >= 0.5, sitk.sitkUInt8)
    m_r.CopyInformation(ct_r)
    return ct_r, m_r


def to_lps_array(img: sitk.Image) -> np.ndarray:
    """(z, y, x) numpy array."""
    return sitk.GetArrayFromImage(img)


def mask_perturb(mask: sitk.Image, radius_vox: int) -> sitk.Image:
    """Erode (negative radius) or dilate (positive) by a ball; used for robustness analyses."""
    if radius_vox == 0:
        return mask
    f = sitk.BinaryDilateImageFilter() if radius_vox > 0 else sitk.BinaryErodeImageFilter()
    f.SetKernelRadius(abs(radius_vox))
    f.SetKernelType(sitk.sitkBall)
    f.SetForegroundValue(1)
    out = f.Execute(mask)
    if sitk.GetArrayViewFromImage(out).sum() == 0:  # tiny lesion eroded away
        return mask
    return out
