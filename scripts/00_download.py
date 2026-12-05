#!/usr/bin/env python
"""Download everything the study needs.

Run this on a machine with internet (on most HPCs: the LOGIN node), because compute nodes are
often offline. Steps:

  1. List all series of the TCIA "NSCLC Radiogenomics" collection (public NBIA API v1).
  2. Download every DICOM SEG series (tumour masks, small).
  3. Read each SEG's ReferencedSeriesSequence -> download ONLY the CT series that were segmented.
  4. Clinical CSV, GEO GSE103584 RNA-seq matrix, MSigDB Hallmark GMT, AIM annotations (optional).
  5. --prefetch-models: cache BiomedCLIP, ResNet-50 and FMCIB weights for offline compute nodes.

A .tcia manifest of the selected series is also written, so the images can be fetched with the
NBIA Data Retriever if the API route fails.

Examples
  python scripts/00_download.py --dry-run            # list series and total size only
  python scripts/00_download.py --workers 6           # full download
  python scripts/00_download.py --skip-images --prefetch-models
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
import requests

from rg.utils import get_logger, load_config

log = get_logger("download")
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) nsclc-radiogenomics-research/1.0"}


def http_get(url: str, *, stream=False, timeout=(20, 120), retries=4, params=None):
    """GET with (connect, read) timeouts so a dead host can never hang the script."""
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=UA, stream=stream, timeout=timeout)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code} for {r.url}")
        except requests.RequestException as e:  # network hiccup
            last = e
        if attempt < retries - 1:
            time.sleep(min(30, 2 ** attempt * 3))
    raise last  # type: ignore[misc]


SOURCE_PAGES = [
    "https://www.cancerimagingarchive.net/collection/nsclc-radiogenomics/",
    "https://wiki.cancerimagingarchive.net/exportword?pageId=28672347",
    "https://wiki.cancerimagingarchive.net/display/Public/NSCLC+Radiogenomics",
    "https://wiki.cancerimagingarchive.net/pages/viewpageattachments.action?pageId=28672347",
]
BROWSER_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}


def discover_links() -> dict[str, list[str]]:
    """Read the TCIA collection / wiki pages and pick out the clinical CSV and AIM zip links
    (absolute or relative hrefs)."""
    import re
    from html import unescape
    from urllib.parse import urljoin

    clinical, aim = [], []
    for page in SOURCE_PAGES:
        try:
            r = requests.get(page, headers=BROWSER_UA, timeout=(15, 45))
            log.info("Page %s -> HTTP %s, %d bytes", page, r.status_code, len(r.content))
            if r.status_code != 200:
                continue
        except requests.RequestException as e:
            log.warning("Could not read %s (%s)", page, e)
            continue
        hrefs = re.findall(r"""(?:href|src)\s*=\s*["']([^"']+)["']""", r.text) + re.findall(r"https?://[^\"'\s<>]+", r.text)
        for h in hrefs:
            u = urljoin(page, unescape(h)).split("#")[0]
            low = u.lower().split("?")[0]
            if low.endswith(".csv") and u not in clinical:
                clinical.append(u)
            if low.endswith(".zip") and "aim" in low and u not in aim:
                aim.append(u)
    # prefer files that look like the clinical/data-labels table
    clinical.sort(key=lambda u: (0 if ("radiogenomic" in u.lower() or "clinical" in u.lower()) else 1, u))
    log.info("Found clinical CSV candidates: %s", clinical)
    log.info("Found AIM zip candidates: %s", aim)
    return {"clinical": clinical, "aim": aim}


def clinical_from_idc(dest: Path) -> bool:
    """NCI Imaging Data Commons mirrors the TCIA clinical table (idc-index package)."""
    try:
        from idc_index import IDCClient

        c = IDCClient()
        c.fetch_index("clinical_index")
        df = c.get_clinical_table("nsclc_radiogenomics_clinical")
        df = df.drop(columns=[x for x in ("dicom_patient_id", "source_batch") if x in df.columns])
        df.columns = [x.replace("_", " ") for x in df.columns]
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False)
        log.info("Clinical CSV from IDC (nsclc_radiogenomics_clinical): %d rows", len(df))
        return True
    except Exception as e:
        log.warning("IDC clinical table failed: %s", e)
        return False


def valid_clinical(path: Path) -> bool:
    try:
        df = pd.read_csv(path, nrows=5)
        cols = " ".join(map(str, df.columns)).lower()
        return "egfr" in cols or "case id" in cols or "recurrence" in cols
    except Exception:
        return False


def list_series(cfg) -> pd.DataFrame:
    api = cfg["data"]["nbia_api"]
    coll = cfg["data"]["tcia_collection"]
    try:
        r = http_get(f"{api}/getSeries", params={"Collection": coll, "format": "json"})
        df = pd.DataFrame(r.json())
    except Exception as e:  # fall back to tcia_utils
        log.warning("NBIA v1 getSeries failed (%s); trying tcia_utils", e)
        from tcia_utils import nbia

        df = pd.DataFrame(nbia.getSeries(collection=coll))
    if df.empty:
        raise SystemExit("No series returned for the collection; check network / collection name.")
    return df


def download_series(cfg, uid: str, out_dir: Path) -> tuple[str, bool, str]:
    """Download one series zip (read timeout 10 min per chunk) and unpack it."""
    target = out_dir / uid
    if target.exists() and any(target.glob("*.dcm")):
        return uid, True, "cached"
    api = cfg["data"]["nbia_api"]
    try:
        r = http_get(f"{api}/getImage", params={"SeriesInstanceUID": uid}, stream=True, timeout=(30, 600))
        buf = io.BytesIO()
        for chunk in r.iter_content(1 << 20):
            buf.write(chunk)
        buf.seek(0)
        tmp = out_dir / (uid + ".partial")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        with zipfile.ZipFile(buf) as zf:
            for i, name in enumerate(zf.namelist()):
                if name.endswith("/"):
                    continue
                data = zf.read(name)
                stem = Path(name).name
                if not stem.lower().endswith(".dcm"):
                    stem = f"{i:05d}_{stem}.dcm"
                (tmp / stem).write_bytes(data)
        if target.exists():
            shutil.rmtree(target)
        tmp.rename(target)
        return uid, True, "ok"
    except Exception as e:
        return uid, False, str(e)


def seg_reference(seg_dir: Path) -> dict:
    import pydicom

    files = sorted(seg_dir.glob("*.dcm"))
    if not files:
        return {}
    ds = pydicom.dcmread(str(files[0]), stop_before_pixels=True)
    ref = None
    if "ReferencedSeriesSequence" in ds and len(ds.ReferencedSeriesSequence):
        ref = str(ds.ReferencedSeriesSequence[0].SeriesInstanceUID)
    return {
        "seg_uid": seg_dir.name,
        "PatientID": str(ds.get("PatientID", "")),
        "StudyInstanceUID": str(ds.get("StudyInstanceUID", "")),
        "ref_ct_uid": ref,
        "n_segments": len(ds.get("SegmentSequence", [])),
    }


def write_manifest(uids: list[str], path: Path) -> None:
    lines = [
        "downloadServerUrl=https://nbia.cancerimagingarchive.net/nbia-download/servlet/DownloadServlet",
        "includeAnnotation=true",
        "noOfrRetry=4",
        f"databasketId=manifest-{int(time.time())}.tcia",
        "manifestVersion=3.0",
        "ListOfSeriesToDownload=",
        *uids,
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fetch_first(urls: list[str], dest: Path, what: str) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        log.info("%s already present: %s", what, dest)
        return True
    for url in urls:
        log.info("%s: trying %s", what, url)
        try:
            r = http_get(url, timeout=(15, 120), retries=2)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.content)
            log.info("%s downloaded from %s (%.1f kB)", what, url, len(r.content) / 1024)
            return True
        except Exception as e:
            log.warning("%s: %s failed (%s)", what, url, e)
    return False


def prefetch_models(cfg) -> None:
    log.info("Caching pretrained weights in %s", cfg["paths"]["models_cache"])
    try:
        import open_clip

        open_clip.create_model_from_pretrained(cfg["features"]["biomedclip"]["hf_id"])
        open_clip.get_tokenizer(cfg["features"]["biomedclip"]["hf_id"])
        log.info("BiomedCLIP cached")
    except Exception as e:
        log.error("BiomedCLIP prefetch failed: %s", e)
    try:
        import torchvision

        torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        log.info("ResNet-50 (ImageNet V2) cached")
    except Exception as e:
        log.error("ResNet-50 prefetch failed: %s", e)
    try:
        from rg.features.fmcib import load_fmcib

        load_fmcib(cfg)
        log.info("FMCIB cached")
    except Exception as e:
        log.warning("FMCIB prefetch failed (optional model, pipeline continues without it): %s", e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="list series and sizes, download nothing")
    ap.add_argument("--skip-images", action="store_true")
    ap.add_argument("--only-clinical", action="store_true", help="fetch the clinical CSV (and AIM) and stop")
    ap.add_argument("--prefetch-models", action="store_true")
    ap.add_argument("--max-patients", type=int, default=None, help="debug: limit number of segmented CTs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw = cfg["paths"]["raw"]
    dicom_root = raw / "dicom"
    dicom_root.mkdir(parents=True, exist_ok=True)

    # ---------- non-imaging files ----------
    if not args.dry_run:
        ok = fetch_first([cfg["data"]["geo_rnaseq_url"]], raw / "rnaseq" / "GSE103584_R01_NSCLC_RNAseq.txt.gz", "RNA-seq")
        if not ok:
            log.error("RNA-seq download failed")
        clin_dir = raw / "clinical"
        clin_dir.mkdir(parents=True, exist_ok=True)
        found = {"clinical": [], "aim": []}
        if not list(clin_dir.glob("*.csv")) and clinical_from_idc(clin_dir / "clinical.csv"):
            pass
        if not list(clin_dir.glob("*.csv")):
            found = discover_links()
            dest = clin_dir / "clinical.csv"
            ok = False
            for url in found["clinical"] + cfg["data"]["clinical_urls"]:
                if fetch_first([url], dest, "Clinical CSV") and valid_clinical(dest):
                    ok = True
                    break
                dest.unlink(missing_ok=True)
            if not ok:
                log.error("Clinical CSV not downloaded. Get it from the TCIA collection page "
                          "(https://www.cancerimagingarchive.net/collection/nsclc-radiogenomics/, Data Access -> "
                          "Clinical Data) and put it in %s", clin_dir)
        gmt = raw / "genesets" / "hallmark.gmt"
        fetch_first(cfg["data"]["hallmark_gmt_urls"], gmt, "Hallmark GMT")
        fetch_first([cfg["data"]["mcpcounter_genes_url"]], raw / "genesets" / "mcpcounter_genes.txt", "MCP-counter markers")
        aim_zip = raw / "aim" / "aim.zip"
        if fetch_first(found["aim"] + cfg["data"]["aim_urls"], aim_zip, "AIM annotations (optional)"):
            try:
                with zipfile.ZipFile(aim_zip) as zf:
                    zf.extractall(raw / "aim")
            except zipfile.BadZipFile:
                log.warning("AIM file is not a zip; ignored")
        if args.only_clinical:
            n = len(list(clin_dir.glob("*.csv")))
            log.info("Clinical CSV files in %s: %d", clin_dir, n)
            return 0 if n else 1

    if args.prefetch_models and not args.dry_run:
        prefetch_models(cfg)

    if args.skip_images:
        return

    # ---------- imaging ----------
    series = list_series(cfg)
    series.to_csv(raw / "series_inventory.csv", index=False)
    log.info("Collection has %d series; modalities: %s", len(series), series["Modality"].value_counts().to_dict())
    seg = series[series["Modality"] == "SEG"]
    log.info("SEG series: %d (patients: %d)", len(seg), seg["PatientID"].nunique())

    log.info("Step: imaging (SEG first, then the referenced CT series)")
    if args.dry_run:
        size_col = "FileSize" if "FileSize" in series else None
        if size_col:
            seg_studies = set(seg["StudyInstanceUID"])
            ct_same = series[(series["Modality"] == "CT") & series["StudyInstanceUID"].isin(seg_studies)]
            log.info("Upper bound of CT size in segmented studies: %.2f GB (exact set is known after SEG download)",
                     ct_same[size_col].astype(float).sum() / 1e9)
        return

    seg_dir = dicom_root / "SEG"
    seg_dir.mkdir(exist_ok=True)
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(download_series, cfg, uid, seg_dir) for uid in seg["SeriesInstanceUID"]]
        for n, f in enumerate(as_completed(futs), 1):
            uid, ok, msg = f.result()
            if not ok:
                log.warning("SEG %s failed: %s", uid, msg)
            if n % 10 == 0 or n == len(futs):
                log.info("SEG %d/%d done", n, len(futs))

    refs = pd.DataFrame([r for d in sorted(seg_dir.iterdir()) if d.is_dir() for r in [seg_reference(d)] if r])
    # Fallback for SEGs without ReferencedSeriesSequence: largest CT series of the same study.
    ct = series[series["Modality"] == "CT"]
    for i, row in refs[refs["ref_ct_uid"].isna()].iterrows():
        cand = ct[ct["StudyInstanceUID"] == row["StudyInstanceUID"]].sort_values("ImageCount", ascending=False)
        if len(cand):
            refs.loc[i, "ref_ct_uid"] = cand.iloc[0]["SeriesInstanceUID"]
    refs = refs.dropna(subset=["ref_ct_uid"]).drop_duplicates("PatientID")
    if args.max_patients:
        refs = refs.head(args.max_patients)
    refs.to_csv(raw / "seg_ct_pairs.csv", index=False)

    ct_sel = ct[ct["SeriesInstanceUID"].isin(refs["ref_ct_uid"])]
    if "FileSize" in ct_sel:
        log.info("Selected %d segmented CT series, %.2f GB", len(ct_sel), ct_sel["FileSize"].astype(float).sum() / 1e9)
    write_manifest(list(refs["ref_ct_uid"]) + list(refs["seg_uid"]), raw / "segmented_ct.tcia")

    ct_dir = dicom_root / "CT"
    ct_dir.mkdir(exist_ok=True)
    failed = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(download_series, cfg, uid, ct_dir): uid for uid in refs["ref_ct_uid"]}
        for n, f in enumerate(as_completed(futs), 1):
            uid, ok, msg = f.result()
            if not ok:
                failed.append(uid)
                log.warning("CT %s failed: %s", uid, msg)
            log.info("CT %d/%d %s (%s)", n, len(futs), "ok" if ok else "FAILED", msg if not ok else uid[-12:])
    if failed:
        log.error("%d CT series failed. Re-run the script (cached series are skipped) or use the manifest "
                  "%s with the NBIA Data Retriever.", len(failed), raw / "segmented_ct.tcia")
    log.info("Download finished.")


if __name__ == "__main__":
    sys.exit(main())
