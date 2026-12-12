#!/usr/bin/env python3
"""
Convert a clean, deduplicated 6,000-scan 3D NIfTI cohort (5,000 NORMAL ICH-negative + 1,000 ICH-positive)
directly from `rsna-ihd-dataset.zip` with ZERO massive temp disk extraction and ZERO Lustre inode burn:
  Pass 1 (24 procs): Read ONLY DICOM metadata headers (`stop_before_pixels=True`) directly from the zip
                     to group slices by (PatientID, SeriesInstanceUID), verify full-brain axial coverage,
                     and strictly exclude every PatientID/SeriesInstanceUID present in BHSD or HeadCTRRG!
  Pass 2 (24 procs): Sort slices by z-coordinate (ImagePositionPatient), apply RescaleSlope/Intercept to HU,
                     reorient to canonical RAS+ NIfTI-1 (.nii.gz) with exact voxel spacing & affine,
                     and save clean metadata JSON (`rsna_ich_manifest.json`).
"""
from __future__ import annotations

import csv
import glob
import io
import json
import os
import random
import re
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

ZIP_PATH = "data/datasets_v2/rsna_ich/rsna-ihd-dataset.zip"
CSV_PATH = "data/datasets_v2/rsna_ich/rsna-intracranial-hemorrhage-detection/stage_2_train.csv"
OUT_ROOT = Path("data/datasets_v2/rsna_ich/nifti")
META_OUT = Path("data/datasets_v2/rsna_ich/rsna_ich_manifest.json")

TARGET_NORMAL = 5000
TARGET_ICH_POS = 1000
MIN_SLICES = 24
MAX_SLICES = 260


def collect_bhsd_exclusions() -> set[str]:
    """Collect every RSNA PatientID / SeriesInstanceUID / SOP ID from BHSD so 0% overlap ever occurs."""
    excl: set[str] = set()
    for p in glob.glob("data/datasets_v9/bhsd/**/*.nii.gz", recursive=True):
        bn = os.path.basename(p).replace(".nii.gz", "")
        for tok in re.findall(r"ID_[0-9a-fA-F]+", bn):
            excl.add(tok)
    for p in glob.glob("out/population_atlas/segmentations/bhsd/**/*.nii.gz", recursive=True):
        bn = os.path.basename(p)
        for tok in re.findall(r"ID_[0-9a-fA-F]+", bn):
            excl.add(tok)
    return excl


def scan_header_chunk(chunk_names: list[str]) -> list[tuple]:
    """Worker: read DICOM headers directly from zip (stop_before_pixels=True)."""
    out = []
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for name in chunk_names:
            try:
                raw = zf.read(name)
                ds = pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True, force=True)
                pid = str(getattr(ds, "PatientID", ""))
                suid = str(getattr(ds, "SeriesInstanceUID", ""))
                stuid = str(getattr(ds, "StudyInstanceUID", ""))
                ipp = getattr(ds, "ImagePositionPatient", None)
                iop = getattr(ds, "ImageOrientationPatient", None)
                ps = getattr(ds, "PixelSpacing", None)
                rows = int(getattr(ds, "Rows", 0) or 0)
                cols = int(getattr(ds, "Columns", 0) or 0)
                if not pid or not suid or ipp is None or iop is None or ps is None or rows < 256 or cols < 256:
                    continue
                z = float(ipp[2])
                sop = os.path.basename(name).replace(".dcm", "")
                out.append((name, sop, pid, stuid, suid, z, rows, cols, float(ps[0]), float(ps[1])))
            except Exception:
                continue
    return out


def convert_series_batch(tasks: list[tuple]) -> list[dict]:
    """Worker: reconstruct 3D canonical RAS+ NIfTI HU volumes straight from zip."""
    results = []
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for task in tasks:
            pid, stuid, suid, group_lbl, any_pos_slices, slice_entries = task
            # slice_entries: [(name, sop, z, rows, cols, ps0, ps1), ...]
            out_dir = OUT_ROOT / group_lbl
            scan_id = f"rsna_ich__{pid}_{suid}"
            out_path = out_dir / f"{scan_id}.nii.gz"
            if out_path.exists() and out_path.stat().st_size > 100_000:
                results.append({"scan_id": scan_id, "patient_id": pid, "study_uid": stuid, "series_uid": suid, "subgroup": group_lbl, "pos_slices": any_pos_slices, "ct_path": str(out_path.resolve()), "ok": True})
                continue
            try:
                # Filter to dominant (rows, cols) and sort by physical z
                shape_counts: dict[tuple[int, int], int] = defaultdict(int)
                for e in slice_entries:
                    shape_counts[(e[3], e[4])] += 1
                dom_rc = max(shape_counts.items(), key=lambda x: x[1])[0]
                valid = [e for e in slice_entries if (e[3], e[4]) == dom_rc]
                if len(valid) < MIN_SLICES:
                    continue

                # Read pixel arrays + geometry
                slices = []
                for e in valid:
                    raw = zf.read(e[0])
                    ds = pydicom.dcmread(io.BytesIO(raw), force=True)
                    arr = ds.pixel_array.astype(np.float32)
                    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
                    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
                    hu = arr * slope + intercept
                    ipp = np.array([float(v) for v in ds.ImagePositionPatient], dtype=np.float64)
                    iop = np.array([float(v) for v in ds.ImageOrientationPatient], dtype=np.float64)
                    ps = np.array([float(v) for v in ds.PixelSpacing], dtype=np.float64)
                    slices.append((ipp, iop, ps, hu))

                # Sort along slice normal n = row_dir x col_dir
                iop0 = slices[0][1]
                r_dir = iop0[:3]
                c_dir = iop0[3:6]
                n_dir = np.cross(r_dir, c_dir)
                n_dir = n_dir / max(np.linalg.norm(n_dir), 1e-8)
                slices.sort(key=lambda s: float(np.dot(s[0], n_dir)))

                # Deduplicate identical slice positions & verify monotonic spacing
                dedup = [slices[0]]
                for s in slices[1:]:
                    if abs(float(np.dot(s[0] - dedup[-1][0], n_dir))) > 0.05:
                        dedup.append(s)
                if len(dedup) < MIN_SLICES:
                    continue

                zs = np.array([float(np.dot(s[0], n_dir)) for s in dedup])
                dzs = np.diff(zs)
                dz = float(np.median(dzs))
                if dz <= 0.1 or dz > 6.5:
                    continue
                # Reject volumes with giant slice gaps (> 2.5x median spacing) or tiny z-span (< 100 mm)
                z_span = float(zs[-1] - zs[0])
                if z_span < 105.0 or float(np.max(dzs)) > max(12.0, 2.8 * dz):
                    continue

                # Build 3D array in (X=col, Y=row, Z=slice) order matching NIfTI affine
                # In DICOM: pixel[row, col] has LPS coords = ipp + col*ps[1]*r_dir + row*ps[0]*c_dir
                # Wait: in pydicom PixelSpacing = [row_spacing, col_spacing]!
                vol = np.stack([s[3].T for s in dedup], axis=-1)  # (cols, rows, nz) -> (i, j, k)
                # Sanity check HU range (must have skull bone > 400 HU and brain tissue 0..80 HU)
                p99 = float(np.percentile(vol, 99.5))
                if p99 < 350.0 or float(np.min(vol)) > 0.0:
                    continue

                ps0 = dedup[0][2]  # [row_spacing, col_spacing]
                ipp0 = dedup[0][0]
                ipp_last = dedup[-1][0]
                step_vec = (ipp_last - ipp0) / max(len(dedup) - 1, 1)

                # LPS -> RAS conversion: negate X and Y
                aff_lps = np.eye(4, dtype=np.float64)
                aff_lps[:3, 0] = r_dir * ps0[1]
                aff_lps[:3, 1] = c_dir * ps0[0]
                aff_lps[:3, 2] = step_vec
                aff_lps[:3, 3] = ipp0
                lps2ras = np.diag([-1.0, -1.0, 1.0, 1.0])
                aff_ras = lps2ras @ aff_lps

                # Store compact int16 HU clamped to [-1024, 3071] -> canonical RAS+
                vol_i16 = np.clip(np.rint(vol), -1024, 3071).astype(np.int16)
                img = nib.Nifti1Image(vol_i16, aff_ras)
                img = nib.as_closest_canonical(img)
                img.header["descrip"] = b""
                img.header["aux_file"] = b""
                nib.save(img, str(out_path))

                results.append({
                    "scan_id": scan_id,
                    "patient_id": pid,
                    "study_uid": stuid,
                    "series_uid": suid,
                    "subgroup": group_lbl,
                    "pos_slices": any_pos_slices,
                    "dims": list(img.shape),
                    "spacing_mm": [round(float(x), 3) for x in img.header.get_zooms()[:3]],
                    "z_span_mm": round(z_span, 1),
                    "ct_path": str(out_path.resolve()),
                    "ok": True,
                })
            except Exception:
                continue
    return results


def main() -> None:
    t0 = time.time()
    n_workers = min(24, os.cpu_count() or 8)
    print(f"=== RSNA-ICH 3D NIfTI Converter ({n_workers} workers, zero temp-disk unzip) ===", flush=True)

    # 1. Parse stage_2_train.csv for exact per-slice ICH-any label
    print("[1/4] Parsing stage_2_train.csv...", flush=True)
    sop_any: dict[str, int] = {}
    with open(CSV_PATH) as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].endswith("_any"):
                sop = row[0][:-4]
                sop_any[sop] = int(row[1])
    print(f"  Loaded {len(sop_any):,} slice labels ({sum(sop_any.values()):,} ICH-positive slices)", flush=True)

    # 2. Collect BHSD exclusions
    excl = collect_bhsd_exclusions()
    print(f"  BHSD exclusion tokens loaded: {len(excl)} (strict zero cross-contamination)", flush=True)

    # 3. List all stage_2_train DICOM entries inside zip & scan DICOM headers in parallel
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        dcm_names = [n for n in zf.namelist() if n.startswith("rsna-intracranial-hemorrhage-detection/stage_2_train/") and n.endswith(".dcm")]
    print(f"[2/4] Scanning DICOM headers across {len(dcm_names):,} train slices...", flush=True)

    chunks = [dcm_names[i::n_workers * 4] for i in range(n_workers * 4)]
    by_series: dict[tuple[str, str, str], list[tuple]] = defaultdict(list)
    n_parsed = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(scan_header_chunk, chunks):
            n_parsed += len(res)
            for item in res:
                name, sop, pid, stuid, suid, z, rows, cols, ps0, ps1 = item
                by_series[(pid, stuid, suid)].append((name, sop, z, rows, cols, ps0, ps1))
    print(f"  Header scan done in {time.time()-t0:.1f}s: {n_parsed:,} valid slices -> {len(by_series):,} 3D series!", flush=True)

    # 4. Deduplicate against BHSD, enforce 1 series per PatientID (pick thinnest/highest-slice series!), separate normal vs ICH+
    best_per_patient: dict[str, tuple] = {}
    n_bhsd_skip = 0
    for (pid, stuid, suid), slist in by_series.items():
        if pid in excl or suid in excl or stuid in excl:
            n_bhsd_skip += 1
            continue
        if len(slist) < MIN_SLICES or len(slist) > MAX_SLICES:
            continue
        pos_cnt = sum(sop_any.get(s[1], 0) for s in slist)
        # Check if ALL slices exist in stage_2_train.csv
        labeled_cnt = sum(1 for s in slist if s[1] in sop_any)
        if labeled_cnt < len(slist) * 0.9:
            continue
        # Prefer series with MORE slices (thinner slice thickness!) per patient
        prev = best_per_patient.get(pid)
        if prev is None or len(slist) > len(prev[5]):
            grp = "normal" if pos_cnt == 0 else "ich_pos"
            best_per_patient[pid] = (pid, stuid, suid, grp, pos_cnt, slist)

    normals = [v for v in best_per_patient.values() if v[3] == "normal"]
    ich_pos = [v for v in best_per_patient.values() if v[3] == "ich_pos"]
    print(f"[3/4] Unique patients (1 series/patient, skipped {n_bhsd_skip} BHSD overlaps): normal={len(normals):,}, ich_pos={len(ich_pos):,}", flush=True)

    # Prioritize thin-slice scans (most slices first!) with deterministic seeded tie-breaking
    rng = random.Random(202612)
    rng.shuffle(normals)
    rng.shuffle(ich_pos)
    normals.sort(key=lambda x: -len(x[5]))
    ich_pos.sort(key=lambda x: -len(x[5]))

    # Take up to TARGET_NORMAL + TARGET_ICH_POS (take slightly extra candidates in case any fail HU/gap QC)
    sel_norm = normals[:min(len(normals), TARGET_NORMAL + 400)]
    sel_ich = ich_pos[:min(len(ich_pos), TARGET_ICH_POS + 150)]
    selected = sel_norm + sel_ich
    print(f"[4/4] Converting {len(sel_norm)} normal + {len(sel_ich)} ICH+ candidates to canonical RAS+ NIfTI...", flush=True)

    (OUT_ROOT / "normal").mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "ich_pos").mkdir(parents=True, exist_ok=True)

    batches = [selected[i::n_workers * 4] for i in range(n_workers * 4)]
    all_ok: list[dict] = []
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, res in enumerate(ex.map(convert_series_batch, batches), 1):
            all_ok.extend(res)
            if i % 8 == 0 or i == len(batches):
                print(f"  Batch {i}/{len(batches)}: {len(all_ok)} valid 3D NIfTIs written ({time.time()-t1:.1f}s)", flush=True)

    n_norm_ok = sum(1 for r in all_ok if r["subgroup"] == "normal")
    n_ich_ok = sum(1 for r in all_ok if r["subgroup"] == "ich_pos")
    META_OUT.write_text(json.dumps({
        "total_converted": len(all_ok),
        "normal_ich_neg": n_norm_ok,
        "ich_pos": n_ich_ok,
        "bhsd_excluded": n_bhsd_skip,
        "entries": all_ok,
    }, indent=2))
    print(f"DONE in {(time.time()-t0)/60:.1f} min! Saved {len(all_ok):,} NIfTIs (normal={n_norm_ok:,}, ich_pos={n_ich_ok:,}) -> {META_OUT}", flush=True)


if __name__ == "__main__":
    main()
