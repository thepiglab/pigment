#!/usr/bin/env python3
"""
Download Kaggle `rsna-intracranial-aneurysm-detection` (RSNA-ICA) and convert ALL 1,808 Head CTAs
(plus check for any same-patient paired CTA + MRI!) directly from the zip into canonical RAS+ NIfTI (.nii.gz),
preserving PatientAge, PatientSex, and Aneurysm Present metadata, then cleaning up the raw zip.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

COMP = "rsna-intracranial-aneurysm-detection"
BASE_DIR = Path("data/datasets_v2/rsna_ica")
ZIP_PATH = BASE_DIR / f"{COMP}.zip"
CSV_PATH = BASE_DIR / "train.csv"
OUT_CTA = BASE_DIR / "cta_nifti"
OUT_PAIRED_MR = BASE_DIR / "paired_mr_nifti"
META_OUT = BASE_DIR / "rsna_ica_manifest.json"


def download_competition_zip() -> None:
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size > 10_000_000_000:
        print(f"Competition zip already exists: {ZIP_PATH.stat().st_size/1e9:.2f} GB", flush=True)
        return
    os.environ["KAGGLE_API_TOKEN"] = open(os.path.expanduser("~/.kaggle/access_token")).read().strip()
    from kaggle.api.kaggle_api_extended import KaggleApi
    kapi = KaggleApi()
    kapi.authenticate()
    t0 = time.time()
    print(f"Downloading full Kaggle competition archive `{COMP}` -> {BASE_DIR} ...", flush=True)
    kapi.competition_download_files(COMP, path=str(BASE_DIR), quiet=False)
    print(f"Download COMPLETE in {(time.time()-t0)/60:.1f} min! Size={ZIP_PATH.stat().st_size/1e9:.2f} GB", flush=True)


def convert_series_worker(tasks: list[tuple]) -> list[dict]:
    """Convert CTA (or paired MR) DICOM series directly from ZIP to canonical RAS+ NIfTI."""
    out = []
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for suid, row_meta, members, dst_dir, is_ct in tasks:
            scan_id = f"rsna_ica__{suid}"
            dst = Path(dst_dir) / f"{scan_id}.nii.gz"
            if dst.exists() and dst.stat().st_size > 100_000:
                out.append({"scan_id": scan_id, "series_uid": suid, **row_meta, "ct_path": str(dst.resolve()), "ok": True})
                continue
            try:
                slices = []
                pid = ""
                stuid = ""
                manuf = ""
                for m in members:
                    raw = zf.read(m)
                    ds = pydicom.dcmread(io.BytesIO(raw), force=True)
                    if not pid:
                        pid = str(getattr(ds, "PatientID", "") or "")
                        stuid = str(getattr(ds, "StudyInstanceUID", "") or "")
                        manuf = str(getattr(ds, "Manufacturer", "") or "")
                    ipp = getattr(ds, "ImagePositionPatient", None)
                    iop = getattr(ds, "ImageOrientationPatient", None)
                    ps = getattr(ds, "PixelSpacing", None)
                    if ipp is None or iop is None or ps is None:
                        continue
                    arr = ds.pixel_array.astype(np.float32)
                    if arr.ndim == 3:
                        # Enhanced multi-frame DICOM! Skip or handle single frame
                        continue
                    if is_ct:
                        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
                        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
                        arr = arr * slope + intercept
                    slices.append((
                        np.array([float(v) for v in ipp], dtype=np.float64),
                        np.array([float(v) for v in iop], dtype=np.float64),
                        np.array([float(v) for v in ps], dtype=np.float64),
                        arr,
                    ))
                if len(slices) < 24:
                    continue

                # Dominant (rows, cols)
                sh_cnt = defaultdict(int)
                for s in slices:
                    sh_cnt[s[3].shape] += 1
                dom = max(sh_cnt.items(), key=lambda x: x[1])[0]
                slices = [s for s in slices if s[3].shape == dom]
                if len(slices) < 24:
                    continue

                iop0 = slices[0][1]
                r_dir, c_dir = iop0[:3], iop0[3:6]
                n_dir = np.cross(r_dir, c_dir)
                n_dir /= max(np.linalg.norm(n_dir), 1e-8)
                slices.sort(key=lambda s: float(np.dot(s[0], n_dir)))

                dedup = [slices[0]]
                for s in slices[1:]:
                    if abs(float(np.dot(s[0] - dedup[-1][0], n_dir))) > 0.05:
                        dedup.append(s)
                if len(dedup) < 24:
                    continue

                zs = np.array([float(np.dot(s[0], n_dir)) for s in dedup])
                dz = float(np.median(np.diff(zs)))
                z_span = float(zs[-1] - zs[0])
                if dz <= 0.05 or dz > 6.5 or z_span < 95.0:
                    continue

                vol = np.stack([s[3].T for s in dedup], axis=-1)
                if is_ct:
                    if float(np.percentile(vol, 99.5)) < 350.0:
                        continue
                    vol_out = np.clip(np.rint(vol), -1024, 3071).astype(np.int16)
                else:
                    vol_out = vol.astype(np.float32)

                ps0 = dedup[0][2]
                ipp0 = dedup[0][0]
                ipp_last = dedup[-1][0]
                aff_lps = np.eye(4, dtype=np.float64)
                aff_lps[:3, 0] = r_dir * ps0[1]
                aff_lps[:3, 1] = c_dir * ps0[0]
                aff_lps[:3, 2] = (ipp_last - ipp0) / max(len(dedup) - 1, 1)
                aff_lps[:3, 3] = ipp0
                aff_ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ aff_lps

                img = nib.as_closest_canonical(nib.Nifti1Image(vol_out, aff_ras))
                img.header["descrip"] = b""
                img.header["aux_file"] = b""
                nib.save(img, str(dst))
                out.append({
                    "scan_id": scan_id,
                    "series_uid": suid,
                    "patient_id": pid,
                    "study_uid": stuid,
                    "manufacturer": manuf,
                    **row_meta,
                    "dims": list(img.shape),
                    "spacing_mm": [round(float(x), 3) for x in img.header.get_zooms()[:3]],
                    "z_span_mm": round(z_span, 1),
                    "ct_path": str(dst.resolve()),
                    "ok": True,
                })
            except Exception:
                continue
    return out


def peek_pid_worker(items: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """Peek PatientID from 1 DICOM slice per series to discover any same-patient CTA+MRI pairs."""
    res = []
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for suid, member in items:
            try:
                ds = pydicom.dcmread(io.BytesIO(zf.read(member)), stop_before_pixels=True, force=True)
                res.append((suid, str(getattr(ds, "PatientID", "") or ""), str(getattr(ds, "StudyInstanceUID", "") or "")))
            except Exception:
                continue
    return res


def main() -> None:
    t0 = time.time()
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CTA.mkdir(parents=True, exist_ok=True)
    OUT_PAIRED_MR.mkdir(parents=True, exist_ok=True)

    download_competition_zip()

    # Load train.csv metadata
    meta_by_suid = {}
    with open(CSV_PATH) as f:
        for r in csv.DictReader(f):
            meta_by_suid[r["SeriesInstanceUID"]] = {
                "modality": r.get("Modality", ""),
                "age": r.get("PatientAge", ""),
                "sex": r.get("PatientSex", ""),
                "aneurysm_present": int(r.get("Aneurysm Present", 0) or 0),
            }

    # Index all series/<suid>/*.dcm inside zip
    print("Indexing series entries inside competition zip...", flush=True)
    by_suid: dict[str, list[str]] = defaultdict(list)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for n in zf.namelist():
            if n.startswith("series/") and n.endswith(".dcm"):
                parts = n.split("/")
                if len(parts) >= 3:
                    by_suid[parts[1]].append(n)
    print(f"Found {len(by_suid)} series folders in zip (CSV rows={len(meta_by_suid)})", flush=True)

    n_workers = min(16, os.cpu_count() or 8)

    # 1. Peek PatientID across ALL series to detect same-patient CTA + MRI pairs!
    peek_items = [(suid, mlist[0]) for suid, mlist in by_suid.items() if mlist]
    peek_chunks = [peek_items[i::n_workers * 2] for i in range(n_workers * 2)]
    pid_to_series: dict[str, list[tuple[str, str]]] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(peek_pid_worker, peek_chunks):
            for suid, pid, stuid in res:
                if pid:
                    mod = meta_by_suid.get(suid, {}).get("modality", "")
                    pid_to_series[pid].append((suid, mod))

    paired_mr_suids = set()
    n_paired_pats = 0
    for pid, slist in pid_to_series.items():
        has_cta = any(m == "CTA" for _, m in slist)
        mrs = [s for s, m in slist if m in ("MRI T1post", "MRI T2", "MRA")]
        if has_cta and mrs:
            n_paired_pats += 1
            paired_mr_suids.update(mrs)
    print(f"Same-patient PAIRED CTA + MRI/MRA patients found: {n_paired_pats} ({len(paired_mr_suids)} MR series)!", flush=True)

    # 2. Convert ALL CTA series!
    cta_tasks = []
    for suid, mlist in sorted(by_suid.items()):
        rm = meta_by_suid.get(suid)
        if rm and rm["modality"] == "CTA":
            cta_tasks.append((suid, rm, mlist, str(OUT_CTA), True))
    print(f"Converting {len(cta_tasks)} Head CTA series to canonical RAS+ NIfTI ({n_workers} workers)...", flush=True)

    batches = [cta_tasks[i::n_workers * 4] for i in range(n_workers * 4)]
    cta_ok = []
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, res in enumerate(ex.map(convert_series_worker, batches), 1):
            cta_ok.extend(res)
            if i % 8 == 0 or i == len(batches):
                print(f"  CTA batch {i}/{len(batches)}: {len(cta_ok)} converted ({time.time()-t1:.1f}s)", flush=True)

    # 3. Also convert paired MR series if any exist!
    mr_ok = []
    if paired_mr_suids:
        mr_tasks = [(suid, meta_by_suid[suid], by_suid[suid], str(OUT_PAIRED_MR), False) for suid in sorted(paired_mr_suids) if suid in by_suid]
        mr_batches = [mr_tasks[i::n_workers * 2] for i in range(n_workers * 2)]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for res in ex.map(convert_series_worker, mr_batches):
                mr_ok.extend(res)
        print(f"Converted {len(mr_ok)} paired MRI/MRA series!", flush=True)

    META_OUT.write_text(json.dumps({
        "cta_converted": len(cta_ok),
        "paired_patients": n_paired_pats,
        "paired_mr_converted": len(mr_ok),
        "cta_entries": cta_ok,
        "paired_mr_entries": mr_ok,
    }, indent=2))
    print(f"RSNA-ICA COMPLETE in {(time.time()-t0)/60:.1f} min: {len(cta_ok)} CTAs + {len(mr_ok)} paired MRs -> {META_OUT}", flush=True)

    # Clean up giant raw zip once >= 1,400 CTAs succeeded so disk stays lean!
    if len(cta_ok) >= 1400 and ZIP_PATH.exists():
        ZIP_PATH.unlink()
        print("Cleaned up raw RSNA-ICA zip to save disk space.", flush=True)


if __name__ == "__main__":
    main()
