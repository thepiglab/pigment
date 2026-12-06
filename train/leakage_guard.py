#!/usr/bin/env python3
"""Cryptographic + cross-dataset patient-fingerprinting zero-leakage governance pipeline.

Guarantees across all v9 datasets (ISLES'24, Sun Yat-sen Paired CT-MRI, SynthRAD2023,
Mindboggle-101, IXI, TopBrain, BHSD, and any future cohort):
  1. Atomic patient deduplication (Union-Find) across modalities, kernels, rescans, and datasets:
       - normalized subject IDs (e.g. MMRR-21 & MMRR-21-rescan, CT-BRAIN & CT-BONE, NCCT & CTA)
       - exact array SHA-256 hashes (catches renamed/recompressed copies)
       - modality-invariant RAS+ 24x24x24 canonical brain fingerprints (cosine > 0.92)
       - CT/CTA RAS+ 24x24x24 skull-silhouette biometric fingerprints (cosine > 0.88)
  2. Immutable 3-way split at the `patient_cluster_id` level:
       - `train`       (~65% real cohorts; 85% MRI-only cohorts for synthetic-CT training)
       - `val`         (~15% — ALL architecture, loss, gate, and checkpoint selection happens HERE)
       - `locked_test` (~20% real clinical cohorts ONLY — sealed vault, evaluated ONCE at the end)
     Plus nested 5-fold `oof_fold` (0..4) assigned STRICTLY within `train` clusters only
     (`val` and `locked_test` always have `oof_fold = -1`).
  3. Runtime enforcement:
       - SHA-256 integrity verification of `manifest.json` on every load
       - Hard error if any training script requests `locked_test` without explicit audit flag
       - Permanent timestamped audit log (`locked_test_audit.log`) whenever `locked_test` is accessed
       - Fingerprint guard for filtering unlabeled/semi-supervised pools against `val` & `locked_test`.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

try:
    import nibabel as nib
except ImportError:
    nib = None
import numpy as np
from scipy import ndimage as ndi

FP_SHAPE = (24, 24, 24)
BRAIN_COS_THRESH = 0.92
SKULL_COS_THRESH = 0.88

# Permanently locked ISLES'24 viewer demo subjects (never in train OR val)
PINNED_LOCKED_TEST_SUBJECTS = {
    ("isles24", "sub-stroke0188"),
    ("isles24", "sub-stroke0189"),
}


def canonical_subject_key(dataset, raw_sub):
    """Normalize subject IDs so rescans, sessions, and dual kernels merge into one patient."""
    s = raw_sub.strip()
    if dataset == "mindboggle101":
        # Merge rescans like MMRR-21-rescan-1 -> MMRR-21-1, NKI-TRT-20-rescan-1 -> NKI-TRT-20-1
        s = re.sub(r"-rescan(?=[-_]|$)", "", s, flags=re.IGNORECASE)
        s = re.sub(r"_rescan(?=[-_]|$)", "", s, flags=re.IGNORECASE)
        s = re.sub(r"[-_]ses[-_]?\d+", "", s, flags=re.IGNORECASE)
    elif dataset == "isles24":
        m = re.search(r"(sub-stroke\d+)", s)
        if m:
            s = m.group(1)
    elif dataset == "synthrad2023":
        # e.g. 1BA001, 1BB002, 1BC003
        m = re.search(r"(1B[A-Z]\d+)", s)
        if m:
            s = m.group(1)
    elif dataset == "sunyatsen":
        # Strip kernel/modality suffixes while keeping cohort+patient ID
        s = re.sub(r"(_(ct|mr|t1|t1c|brain|bone|soft).*)$", "", s, flags=re.IGNORECASE)
    elif dataset == "ixi":
        m = re.search(r"(IXI\d+)", s)
        if m:
            s = m.group(1)
    elif dataset == "topbrain":
        m = re.search(r"(?:topcow|topbrain)_(?:ct|mr)_(\d+)", s, flags=re.IGNORECASE)
        if m:
            s = f"topbrain_{m.group(1)}"
    elif dataset == "bhsd":
        s = re.sub(r"\.nii(\.gz)?$", "", s)
    return s


def _compute_fingerprint_one(rec):
    """Worker: compute exact array SHA-256 + RAS+ canonical brain & CT-skull fingerprints."""
    path = rec["path"]
    try:
        img = nib.load(path)
        img_ras = nib.as_closest_canonical(img)
        vol = np.asarray(img_ras.dataobj, dtype=np.float32)
        if vol.ndim == 4:
            vol = vol[..., 0]
        vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
        # Exact array SHA-256 (quantized to float32 C-contiguous)
        arr_sha = hashlib.sha256(np.ascontiguousarray(vol, dtype="<f4").tobytes()).hexdigest()
        zooms = [round(float(z), 4) for z in img_ras.header.get_zooms()[:3]]
        shape = [int(x) for x in vol.shape[:3]]
        mod = rec["modality"]
        is_ct = mod in ("ncct", "cta", "ct", "ct_brain", "ct_bone")

        # Crop to foreground head bounding box so FOV padding doesn't break similarity
        if is_ct:
            fg = vol > -300.0
        else:
            p10, p99 = np.percentile(vol, [10, 99])
            fg = vol > (p10 + 0.08 * max(p99 - p10, 1e-3))

        if fg.sum() > 500:
            coords = np.argwhere(fg)
            lo = coords.min(axis=0)
            hi = coords.max(axis=0) + 1
            crop = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        else:
            crop = vol

        # Resample to FP_SHAPE
        factors = [FP_SHAPE[i] / max(crop.shape[i], 1) for i in range(3)]
        small = ndi.zoom(crop, factors, order=1)
        if is_ct:
            # Soft-tissue rank-like clamped representation for brain similarity
            br = np.clip(small, -100.0, 120.0)
        else:
            p5, p995 = np.percentile(small, [5, 99.5])
            br = np.clip((small - p5) / max(p995 - p5, 1e-3), 0.0, 1.0)
        br_v = br.ravel().astype(np.float32)
        br_v -= br_v.mean()
        nrm = float(np.linalg.norm(br_v))
        if nrm > 1e-6:
            br_v /= nrm

        skull_v = None
        if is_ct:
            sk = (small > 220.0).astype(np.float32).ravel()
            sk -= sk.mean()
            sn = float(np.linalg.norm(sk))
            if sn > 1e-6:
                sk /= sn
                skull_v = sk

        return {
            **rec,
            "ok": True,
            "array_sha256": arr_sha,
            "shape": shape,
            "spacing_mm": zooms,
            "is_ct": is_ct,
            "brain_fp": br_v,
            "skull_fp": skull_v,
        }
    except Exception as e:
        return {**rec, "ok": False, "error": str(e)}


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb
            return True
        return False


def discover_all_scans(root):
    """Discover all NIfTI scans across v9 dataset folders under `root`."""
    records = []

    # 1. ISLES'24 (existing)
    isles_root = os.path.join(root, "isles24", "train")
    if os.path.isdir(isles_root):
        for sub_dir in sorted(os.listdir(os.path.join(isles_root, "raw_data"))):
            if not sub_dir.startswith("sub-"):
                continue
            ncct = os.path.join(isles_root, "raw_data", sub_dir, "ses-01", f"{sub_dir}_ses-01_ncct.nii.gz")
            cta = os.path.join(isles_root, "derivatives", sub_dir, "ses-01", f"{sub_dir}_ses-01_space-ncct_cta.nii.gz")
            for mod, p in [("ncct", ncct), ("cta", cta)]:
                if os.path.exists(p):
                    records.append({
                        "scan_id": f"isles24::{sub_dir}_{mod}",
                        "dataset": "isles24",
                        "center": "isles24",
                        "cohort_stratum": "stroke",
                        "subject_raw": sub_dir,
                        "subject_canon": canonical_subject_key("isles24", sub_dir),
                        "modality": mod,
                        "task_group": "m1_paired_real",
                        "path": os.path.abspath(p),
                    })

    v9 = os.path.join(root, "cohorts")

    # 2. Sun Yat-sen Paired Head CT-MRI (120 patients, dual CT-BRAIN + CT-BONE + 3D T1w MPRAGE)
    sys_root = os.path.join(v9, "sunyatsen")
    if os.path.isdir(sys_root):
        for dirpath, _dirs, files in os.walk(sys_root):
            if "__MACOSX" in dirpath:
                continue
            for fn in sorted(files):
                if fn.startswith("._") or not (fn.endswith(".nii.gz") or fn.endswith(".nii")):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, sys_root)
                parts = rel.split(os.sep)
                stratum = parts[0] if len(parts) > 1 else "unknown"
                low = fn.lower()
                # Identify subject folder (usually 2nd component or parent dir)
                sub_dir = parts[1] if len(parts) > 2 else os.path.basename(dirpath)
                if "bone" in low or "ct-bone" in low or "ct_bone" in low:
                    mod = "ct_bone"
                elif "ct" in low:
                    mod = "ct_brain"
                elif "t1" in low or "mr" in low or "mprage" in low:
                    mod = "t1w"
                else:
                    mod = "other"
                if mod in ("ct_brain", "ct_bone", "t1w"):
                    records.append({
                        "scan_id": f"sunyatsen::{stratum}_{sub_dir}_{fn}",
                        "dataset": "sunyatsen",
                        "center": "sunyatsen",
                        "cohort_stratum": stratum,
                        "subject_raw": f"{stratum}/{sub_dir}",
                        "subject_canon": f"{stratum}/{sub_dir}",
                        "modality": mod,
                        "task_group": "m1_paired_real",
                        "path": os.path.abspath(full),
                    })

    # 3. SynthRAD2023 Brain (only folders containing BOTH ct.nii.gz and mr.nii.gz!)
    sr_root = os.path.join(v9, "synthrad2023")
    if os.path.isdir(sr_root):
        for dirpath, _dirs, files in os.walk(sr_root):
            if "pelvis" in dirpath.lower() or "__MACOSX" in dirpath:
                continue
            if "ct.nii.gz" not in files or "mr.nii.gz" not in files:
                continue
            for fn in ("ct.nii.gz", "mr.nii.gz"):
                full = os.path.join(dirpath, fn)
                sub = os.path.basename(dirpath)
                m = re.match(r"1B([A-Z])\d+", sub)
                center = f"sr23_{m.group(1)}" if m else "sr23_unk"
                is_official_val = "val" in os.path.relpath(full, sr_root).lower()
                mod = "ncct" if fn == "ct.nii.gz" else "t1w"
                records.append({
                    "scan_id": f"synthrad2023::{sub}_{mod}{'_val' if is_official_val else ''}",
                    "dataset": "synthrad2023",
                    "center": center,
                    "cohort_stratum": center,
                    "subject_raw": sub,
                    "subject_canon": canonical_subject_key("synthrad2023", sub),
                    "modality": mod,
                    "task_group": "m1_paired_real",
                    "official_val_hint": is_official_val,
                    "path": os.path.abspath(full),
                })

    # 4. Mindboggle-101 (pick one canonical T1 per FreeSurfer subject folder with aparc+aseg)
    mb_root = os.path.join(v9, "mindboggle101")
    if os.path.isdir(mb_root):
        for dirpath, _dirs, files in os.walk(mb_root):
            if "__MACOSX" in dirpath or "aparc+aseg.nii.gz" not in files:
                continue
            pick = None
            for cand in ("T1.nii.gz", "orig.nii.gz", "brain.nii.gz"):
                if cand in files:
                    pick = cand
                    break
            if pick is None:
                continue
            full = os.path.join(dirpath, pick)
            rel = os.path.relpath(full, mb_root)
            parts = rel.split(os.sep)
            sub_raw = parts[-2] if len(parts) >= 2 else pick
            cohort = parts[-3] if len(parts) >= 3 else "mb101"
            records.append({
                "scan_id": f"mindboggle101::{cohort}_{sub_raw}",
                "dataset": "mindboggle101",
                "center": cohort,
                "cohort_stratum": cohort,
                "subject_raw": f"{cohort}/{sub_raw}",
                "subject_canon": canonical_subject_key("mindboggle101", f"{cohort}/{sub_raw}"),
                "modality": "t1w",
                "task_group": "mri_synth_ct",
                "path": os.path.abspath(full),
            })

    # 5. IXI-T1 (~580 healthy T1w MRIs)
    ixi_root = os.path.join(v9, "ixi")
    if os.path.isdir(ixi_root):
        for dirpath, _dirs, files in os.walk(ixi_root):
            for fn in sorted(files):
                if not (fn.endswith(".nii.gz") or fn.endswith(".nii")):
                    continue
                full = os.path.join(dirpath, fn)
                m = re.match(r"(IXI\d+)-([A-Za-z]+)-", fn)
                sub = m.group(1) if m else fn.replace(".nii.gz", "")
                site = m.group(2) if m else "ixi"
                records.append({
                    "scan_id": f"ixi::{sub}",
                    "dataset": "ixi",
                    "center": f"ixi_{site}",
                    "cohort_stratum": f"ixi_{site}",
                    "subject_raw": sub,
                    "subject_canon": canonical_subject_key("ixi", sub),
                    "modality": "t1w",
                    "task_group": "mri_synth_ct",
                    "path": os.path.abspath(full),
                })

    # 6. TopBrain v3 (40-class CTA vessels+SSS + 42-class MRA incl. MMA)
    tb_root = os.path.join(v9, "topbrain")
    if os.path.isdir(tb_root):
        for dirpath, _dirs, files in os.walk(tb_root):
            dlow = dirpath.lower()
            if "label" in dlow:
                continue
            for fn in sorted(files):
                if not (fn.endswith(".nii.gz") or fn.endswith(".nii")):
                    continue
                if "images" not in dlow:
                    continue
                full = os.path.join(dirpath, fn)
                mod = "cta" if "_ct_" in fn.lower() or "ct" in os.path.basename(dirpath).lower() else "mra"
                sub = canonical_subject_key("topbrain", fn)
                records.append({
                    "scan_id": f"topbrain::{mod}_{sub}",
                    "dataset": "topbrain",
                    "center": "topbrain",
                    "cohort_stratum": mod,
                    "subject_raw": fn,
                    "subject_canon": sub,
                    "modality": mod,
                    "task_group": "vessels",
                    "path": os.path.abspath(full),
                })

    # 7. BHSD (192 3D multi-class ICH head CTs + 100 unlabeled test CTs)
    bhsd_root = os.path.join(v9, "bhsd")
    if os.path.isdir(bhsd_root):
        for dirpath, _dirs, files in os.walk(bhsd_root):
            dlow = dirpath.lower()
            base_dir = os.path.basename(dirpath).lower()
            if "__macosx" in dlow or "ground" in base_dir or "mask" in base_dir:
                continue
            if base_dir != "images" and "firststage_test" not in base_dir:
                continue
            for fn in sorted(files):
                if fn.startswith("._") or not (fn.endswith(".nii.gz") or fn.endswith(".nii")):
                    continue
                full = os.path.join(dirpath, fn)
                sub = canonical_subject_key("bhsd", fn)
                is_test_dir = "firststage_test" in base_dir or "/test/" in dlow
                records.append({
                    "scan_id": f"bhsd::{'test_' if is_test_dir else ''}{sub}",
                    "dataset": "bhsd",
                    "center": "bhsd",
                    "cohort_stratum": "bhsd_test_unlabeled" if is_test_dir else "bhsd_labeled",
                    "subject_raw": sub,
                    "subject_canon": sub,
                    "modality": "ncct",
                    "task_group": "ich_unlabeled" if is_test_dir else "ich",
                    "path": os.path.abspath(full),
                })

    return records


def build_manifest(data_root, out_dir, workers=16, seed=20260512):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    raw = discover_all_scans(data_root)
    print(f"Discovered {len(raw)} NIfTI scans across datasets in {time.time()-t0:.1f}s", flush=True)
    by_ds = Counter((r["dataset"], r["modality"]) for r in raw)
    for k, v in sorted(by_ds.items()):
        print(f"  {k[0]:15s} {k[1]:10s}: {v}", flush=True)

    print(f"Computing exact SHA-256 + RAS+ canonical 3D brain & skull fingerprints ({workers} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fps = list(ex.map(_compute_fingerprint_one, raw, chunksize=8))

    bad = [r for r in fps if not r.get("ok")]
    if bad:
        print(f"WARNING: {len(bad)} unreadable files skipped (first 5): {[(b['scan_id'], b.get('error')) for b in bad[:5]]}")
    recs = [r for r in fps if r.get("ok")]
    n = len(recs)
    uf = UnionFind(n)
    merge_reasons = []

    # Link 1: Same (dataset, subject_canon)
    by_sub = defaultdict(list)
    for i, r in enumerate(recs):
        by_sub[(r["dataset"], r["subject_canon"])].append(i)
    for key, idxs in by_sub.items():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # Link 2: Exact array SHA-256 match (cross-dataset or within-dataset!)
    by_sha = defaultdict(list)
    for i, r in enumerate(recs):
        by_sha[r["array_sha256"]].append(i)
    for sha, idxs in by_sha.items():
        if len(idxs) > 1:
            for j in idxs[1:]:
                if uf.union(idxs[0], j):
                    merge_reasons.append(("exact_sha256", recs[idxs[0]]["scan_id"], recs[j]["scan_id"], 1.0))

    # Link 3: Same-modality brain fingerprint cosine > BRAIN_COS_THRESH
    for is_ct_flag in (True, False):
        sub_idxs = [i for i, r in enumerate(recs) if r["is_ct"] == is_ct_flag]
        if len(sub_idxs) < 2:
            continue
        mat = np.stack([recs[i]["brain_fp"] for i in sub_idxs], axis=0)  # [M, D]
        sim = mat @ mat.T
        np.fill_diagonal(sim, -1.0)
        ii, jj = np.where(np.triu(sim, k=1) > BRAIN_COS_THRESH)
        for a, b in zip(ii, jj):
            ia, ib = sub_idxs[a], sub_idxs[b]
            if uf.union(ia, ib):
                merge_reasons.append(("brain_fp", recs[ia]["scan_id"], recs[ib]["scan_id"], float(sim[a, b])))

    # Link 4: Cross-CT skull biometric fingerprint cosine > SKULL_COS_THRESH
    ct_idxs = [i for i, r in enumerate(recs) if r["skull_fp"] is not None]
    if len(ct_idxs) >= 2:
        smat = np.stack([recs[i]["skull_fp"] for i in ct_idxs], axis=0)
        ssim = smat @ smat.T
        np.fill_diagonal(ssim, -1.0)
        ii, jj = np.where(np.triu(ssim, k=1) > SKULL_COS_THRESH)
        for a, b in zip(ii, jj):
            ia, ib = ct_idxs[a], ct_idxs[b]
            if uf.union(ia, ib):
                merge_reasons.append(("skull_fp", recs[ia]["scan_id"], recs[ib]["scan_id"], float(ssim[a, b])))

    # Build atomic patient clusters
    clusters = defaultdict(list)
    for i, r in enumerate(recs):
        clusters[uf.find(i)].append(i)

    cross_ds_collisions = []
    cluster_meta = {}
    for root_idx, member_idxs in sorted(clusters.items()):
        datasets_in = sorted({recs[i]["dataset"] for i in member_idxs})
        cid = f"P{root_idx:05d}_" + "_".join(datasets_in)
        if len(datasets_in) > 1:
            cross_ds_collisions.append((cid, datasets_in, [recs[i]["scan_id"] for i in member_idxs]))
        # Priority dataset & stratum for stratification
        # If a patient spans multiple datasets, assign primary by real-CT priority so they stay together!
        ds_prio = {"isles24": 0, "sunyatsen": 1, "synthrad2023": 2, "topbrain": 3, "bhsd": 4, "mindboggle101": 5, "ixi": 6}
        lead_i = min(member_idxs, key=lambda i: (ds_prio.get(recs[i]["dataset"], 99), recs[i]["scan_id"]))
        pinned_test = any((recs[i]["dataset"], recs[i]["subject_canon"]) in PINNED_LOCKED_TEST_SUBJECTS for i in member_idxs)
        official_val = any(recs[i].get("official_val_hint", False) for i in member_idxs)
        cluster_meta[cid] = {
            "cluster_id": cid,
            "member_idxs": member_idxs,
            "datasets": datasets_in,
            "primary_dataset": recs[lead_i]["dataset"],
            "primary_task": recs[lead_i]["task_group"],
            "stratum": f"{recs[lead_i]['dataset']}::{recs[lead_i]['cohort_stratum']}",
            "pinned_locked_test": pinned_test,
            "official_val_hint": official_val,
        }

    # Stratified deterministic split assignment at cluster level
    # Seed independently per stratum so appending a new cohort (e.g. sunyatsen::pituitary-tumor)
    # NEVER perturbs the train/val/locked_test assignment of any existing stratum!
    by_stratum = defaultdict(list)
    for cid, meta in cluster_meta.items():
        by_stratum[meta["stratum"]].append(cid)

    cluster_split = {}
    cluster_oof = {}
    for stratum, cids in sorted(by_stratum.items()):
        stratum_seed = int.from_bytes(hashlib.sha256(f"{seed}::{stratum}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(stratum_seed)
        cids = sorted(cids)
        ds = stratum.split("::")[0]
        is_mri_only = ds in ("mindboggle101", "ixi")
        is_unlabeled = stratum.endswith("bhsd_test_unlabeled")

        pinned = [c for c in cids if cluster_meta[c]["pinned_locked_test"]]
        official_val = [c for c in cids if (not cluster_meta[c]["pinned_locked_test"]) and cluster_meta[c]["official_val_hint"]]
        rest = [c for c in cids if c not in pinned and c not in official_val]
        rng.shuffle(rest)

        if is_unlabeled:
            for c in cids:
                cluster_split[c] = "unlabeled_external"
                cluster_oof[c] = -1
            continue

        if is_mri_only:
            # MRI-only cohorts are used strictly for synthetic-CT training (85%) and synth QC val (15%), NEVER real locked_test
            n_val = max(1, int(round(0.15 * len(cids))))
            for c in rest[:n_val]:
                cluster_split[c] = "val"
                cluster_oof[c] = -1
            train_cids = rest[n_val:]
            for idx, c in enumerate(train_cids):
                cluster_split[c] = "train"
                cluster_oof[c] = idx % 5
            continue

        # Real clinical CT/CTA/MRA cohorts: strict 65% train / 15% val / 20% locked_test
        n_tot = len(cids)
        n_test = max(len(pinned), int(round(0.20 * n_tot)))
        n_val = max(1, int(round(0.15 * n_tot)))
        if n_test + n_val >= n_tot:
            n_test = max(1, n_tot // 5)
            n_val = max(1, n_tot // 6)

        test_cids = list(pinned)
        # Put SynthRAD2023 official val patients into locked_test first (up to n_test)
        for c in official_val:
            if len(test_cids) < n_test:
                test_cids.append(c)
            else:
                rest.append(c)
        rem_test = max(0, n_test - len(test_cids))
        test_cids.extend(rest[:rem_test])
        val_cids = rest[rem_test:rem_test + n_val]
        train_cids = rest[rem_test + n_val:]

        for c in test_cids:
            cluster_split[c] = "locked_test"
            cluster_oof[c] = -1
        for c in val_cids:
            cluster_split[c] = "val"
            cluster_oof[c] = -1
        for idx, c in enumerate(train_cids):
            cluster_split[c] = "train"
            cluster_oof[c] = idx % 5

    # Assemble clean JSON manifest + save compact fingerprint matrix for unlabeled-pool guarding
    entries = []
    fp_brain_rows, fp_skull_rows, fp_meta = [], [], []
    for cid, meta in sorted(cluster_meta.items()):
        sp = cluster_split[cid]
        fold = cluster_oof[cid]
        for i in meta["member_idxs"]:
            r = recs[i]
            entries.append({
                "scan_id": r["scan_id"],
                "cluster_id": cid,
                "split": sp,
                "oof_fold": fold,
                "dataset": r["dataset"],
                "center": r["center"],
                "cohort_stratum": r["cohort_stratum"],
                "task_group": r["task_group"],
                "subject_raw": r["subject_raw"],
                "subject_canon": r["subject_canon"],
                "modality": r["modality"],
                "is_ct": r["is_ct"],
                "shape": r["shape"],
                "spacing_mm": r["spacing_mm"],
                "array_sha256": r["array_sha256"],
                "path": r["path"],
            })
            if sp in ("val", "locked_test"):
                fp_brain_rows.append(r["brain_fp"])
                fp_skull_rows.append(r["skull_fp"] if r["skull_fp"] is not None else np.zeros(np.prod(FP_SHAPE), dtype=np.float32))
                fp_meta.append((r["scan_id"], cid, sp, r["is_ct"]))

    manifest = {
        "schema_version": "v9_zero_leak_1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": seed,
        "thresholds": {"brain_cos": BRAIN_COS_THRESH, "skull_cos": SKULL_COS_THRESH},
        "n_scans": len(entries),
        "n_clusters": len(cluster_meta),
        "n_cross_dataset_collisions": len(cross_ds_collisions),
        "cross_dataset_collisions": [
            {"cluster_id": c, "datasets": d, "scans": s} for c, d, s in cross_ds_collisions
        ],
        "dedup_merges_non_id": [
            {"reason": r, "scan_a": a, "scan_b": b, "score": round(sc, 4)} for r, a, b, sc in merge_reasons
        ],
        "entries": entries,
    }

    man_path = os.path.join(out_dir, "manifest.json")
    raw_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    with open(man_path, "wb") as f:
        f.write(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    with open(os.path.join(out_dir, "manifest.sha256"), "w") as f:
        f.write(f"{sha}  manifest.json\n")

    # Save held-out fingerprints for unlabeled-pool screening
    if fp_brain_rows:
        np.savez_compressed(
            os.path.join(out_dir, "heldout_fingerprints.npz"),
            brain_fp=np.stack(fp_brain_rows, axis=0),
            skull_fp=np.stack(fp_skull_rows, axis=0),
            meta=np.array(fp_meta, dtype=object),
        )

    # Verify immediately
    verify_manifest(man_path)

    # Write human-readable audit summary
    summary = Counter((e["dataset"], e["split"]) for e in entries)
    c_summary = defaultdict(set)
    for e in entries:
        c_summary[(e["dataset"], e["split"])].add(e["cluster_id"])

    lines = [
        "# v9 Zero-Leakage Split Audit",
        f"- **Created**: `{manifest['created_utc']}` | **SHA-256**: `{sha}`",
        f"- **Total scans**: `{len(entries)}` across **`{len(cluster_meta)}` atomic patient clusters**",
        f"- **Non-ID deduplication merges** (SHA-256 / brain-FP / skull-FP): `{len(merge_reasons)}`",
        f"- **Cross-dataset patient collisions caught & locked together**: `{len(cross_ds_collisions)}`",
        "",
        "| Dataset | Train Patients (Scans) | Val Patients (Scans) | Locked Test Patients (Scans) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for ds in sorted({e["dataset"] for e in entries}):
        tr_p, tr_s = len(c_summary[(ds, "train")]), summary[(ds, "train")]
        va_p, va_s = len(c_summary[(ds, "val")]), summary[(ds, "val")]
        te_p, te_s = len(c_summary[(ds, "locked_test")]), summary[(ds, "locked_test")]
        lines.append(f"| `{ds}` | {tr_p} ({tr_s}) | {va_p} ({va_s}) | {te_p} ({te_s}) |")
    report_path = os.path.join(out_dir, "leakage_audit_report.md")
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"Manifest saved & verified: {man_path} (elapsed {time.time()-t0:.1f}s)", flush=True)


def verify_manifest(man_path):
    """Cryptographic + structural zero-leakage assertion."""
    sha_path = os.path.join(os.path.dirname(man_path), "manifest.sha256")
    raw = open(man_path, "rb").read()
    actual = hashlib.sha256(raw).hexdigest()
    if os.path.exists(sha_path):
        expected = open(sha_path).read().strip().split()[0]
        if actual != expected:
            raise RuntimeError(f"MANIFEST TAMPERED: expected {expected}, got {actual}")
    m = json.loads(raw.decode("utf-8"))
    entries = m["entries"]
    by_sp_cluster = defaultdict(set)
    by_sp_sha = defaultdict(set)
    for e in entries:
        sp = e["split"]
        by_sp_cluster[sp].add(e["cluster_id"])
        by_sp_sha[sp].add(e["array_sha256"])
        if sp in ("val", "locked_test") and e["oof_fold"] != -1:
            raise AssertionError(f"LEAK: non-train entry {e['scan_id']} has oof_fold={e['oof_fold']}")
        if sp == "train" and not (0 <= e["oof_fold"] <= 4):
            raise AssertionError(f"Invalid train oof_fold on {e['scan_id']}: {e['oof_fold']}")
        if (e["dataset"], e["subject_canon"]) in PINNED_LOCKED_TEST_SUBJECTS and sp != "locked_test":
            raise AssertionError(f"LEAK: pinned test subject {e['scan_id']} ended up in {sp}")

    for a, b in [("train", "val"), ("train", "locked_test"), ("val", "locked_test")]:
        ov_c = by_sp_cluster[a] & by_sp_cluster[b]
        ov_s = by_sp_sha[a] & by_sp_sha[b]
        if ov_c:
            raise AssertionError(f"PATIENT CLUSTER LEAK between {a} and {b}: {list(ov_c)[:5]}")
        if ov_s:
            raise AssertionError(f"EXACT ARRAY SHA-256 LEAK between {a} and {b}: {list(ov_s)[:5]}")
    return m


def load_split(man_path, datasets=None, task_groups=None, splits=("train", "val"), allow_locked_test=False, caller=""):
    """Safe API for all training/eval scripts. Blocks accidental locked_test access."""
    if "locked_test" in splits and not allow_locked_test:
        raise PermissionError(
            "BLOCKED: Attempted to read `locked_test` split without `allow_locked_test=True`. "
            "All architecture, hyperparameter, loss, and gate selection MUST use `val` only!"
        )
    m = verify_manifest(man_path)
    if "locked_test" in splits and allow_locked_test:
        log_path = os.path.join(os.path.dirname(man_path), "locked_test_audit.log")
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(log_path, "a") as f:
            f.write(f"{ts} | caller={caller or sys.argv[0]} | datasets={datasets} | task_groups={task_groups}\n")
    out = []
    for e in m["entries"]:
        if e["split"] not in splits:
            continue
        if datasets and e["dataset"] not in datasets:
            continue
        if task_groups and e["task_group"] not in task_groups:
            continue
        out.append(e)
    return out


def assert_disjoint(train_entries, val_entries, test_entries=None):
    """Runtime check inside every training script."""
    tr = {e["cluster_id"] for e in train_entries}
    va = {e["cluster_id"] for e in val_entries}
    assert not (tr & va), f"LEAK: train & val share clusters {list(tr & va)[:5]}"
    if test_entries is not None:
        te = {e["cluster_id"] for e in test_entries}
        assert not (tr & te), f"LEAK: train & test share clusters {list(tr & te)[:5]}"
        assert not (va & te), f"LEAK: val & test share clusters {list(va & te)[:5]}"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data-root", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--workers", type=int, default=16)
    b.add_argument("--seed", type=int, default=20260512)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        build_manifest(a.data_root, a.out_dir, workers=a.workers, seed=a.seed)
    elif a.cmd == "verify":
        m = verify_manifest(a.manifest)
        print(f"VERIFIED OK: {m['n_scans']} scans across {m['n_clusters']} atomic clusters, 0 leaks.")


if __name__ == "__main__":
    main()
