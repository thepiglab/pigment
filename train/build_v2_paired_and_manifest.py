#!/usr/bin/env python3
"""Step 4: Zero-Contamination v2 Paired Cache (SynthRAD2025) + Frozen manifest_v2.json.

Guarantees:
  1. Preserves EVERY v1_old entry & split from data/v9_splits/manifest.json 100% untouched.
  2. Audits all SynthRAD2025 Task1/HN paired CT+MRI+SynthSeg scans for full cranial vault coverage
     (non-clipped M1/S1 vertex + sane M1/S1/Brainstem/whole-brain volumes).
  3. Builds bit-exact v9_cache (m, cls33, walls, lo_w, hi_w) + pigment101_cache (ham101) .npz files
     reusing prepare_v9_multiclass.process_one_paired and prepare_ham101_dataset.process_one.
  4. Runs biometric 3D canonical brain+skull cosine deduplication AND ID/SHA-256 checks against
     ALL v1_old scans (SynthRAD2023, ISLES24, Sun Yat-sen) plus intra-cohort patient clustering.
  5. Splits deduplicated SynthRAD2025 patient clusters 70% train / 15% val / 15% locked_test
     stratified by clinical center (1HNA, 1HNC) with fixed seed 20261206.
"""
import glob
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.abspath("tools/m1"))
import prepare_v9_multiclass as V9
import prepare_ham101_dataset as H101

V1_MANIFEST = "data/v9_splits/manifest.json"
V1_REAL_DIR = "data/v9_cache/real_paired"
V1_LBL_DIR = "data/pigment101_cache/real_paired"

SR25_PAIRED_DIR = "data/datasets_v2/synthrad2025/paired_nifti"
SR25_SSEG_DIR = "data/datasets_v2/synthrad2025/synthseg"

V2_REAL_DIR = "data/v2_cache/real_paired"
V2_LBL_DIR = "data/v2_cache/pigment101_real_paired"
V2_MANIFEST = "data/v2_splits/manifest_v2.json"
V2_AUDIT = "data/v2_splits/dedup_audit_v2.json"

CROSS_BRAIN_COS_THR = 0.90
CROSS_SKULL_COS_THR = 0.92
INTRA_BRAIN_COS_THR = 0.92
INTRA_SKULL_COS_THR = 0.94
SPLIT_SEED = 20261206


def compute_fp_from_npz(npz_path):
    """Exact 32x32x24 L2-normalized canonical brain & skull fingerprints from stored m [2,160,192,152]."""
    d = np.load(npz_path)
    m = d["m"]  # (2, 160, 192, 152) uint8
    # Crop to MASTER region (exclude margin padding) for crisp anatomy fingerprint
    ox, oy, oz = 16, 16, 28  # W9.MARGIN_LO
    sx, sy, sz = 128, 160, 96  # W9.MASTER
    b = m[0, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32)
    s = m[1, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32)
    # 4x5x4 block mean -> (32, 32, 24)
    bf = b.reshape(32, 4, 32, 5, 24, 4).mean(axis=(1, 3, 5)).ravel()
    sf = s.reshape(32, 4, 32, 5, 24, 4).mean(axis=(1, 3, 5)).ravel()
    bf = bf - bf.mean()
    sf = sf - sf.mean()
    bn = np.linalg.norm(bf)
    sn = np.linalg.norm(sf)
    bf = bf / bn if bn > 1e-6 else bf
    sf = sf / sn if sn > 1e-6 else sf
    sha = hashlib.sha256(m.tobytes()).hexdigest()
    return bf.astype(np.float32), sf.astype(np.float32), sha


def audit_one_sr25(cid):
    ct_p = os.path.join(SR25_PAIRED_DIR, f"{cid}_ct.nii.gz")
    mr_p = os.path.join(SR25_PAIRED_DIR, f"{cid}_mr.nii.gz")
    seg_p = os.path.join(SR25_SSEG_DIR, f"{cid}_synthseg.nii.gz")
    if not (os.path.exists(ct_p) and os.path.exists(mr_p) and os.path.exists(seg_p)):
        return cid, {"ok": False, "reason": "missing_file"}
    try:
        s_img = nib.as_closest_canonical(nib.load(seg_p))
        seg = np.asarray(s_img.dataobj, dtype=np.int32)
        sp = np.sqrt((s_img.affine[:3, :3] ** 2).sum(0))
        vox_cm3 = float(sp[0] * sp[1] * sp[2]) / 1000.0
        m1_l = float((seg == 1024).sum()) * vox_cm3
        m1_r = float((seg == 2024).sum()) * vox_cm3
        s1_l = float((seg == 1022).sum()) * vox_cm3
        s1_r = float((seg == 2022).sum()) * vox_cm3
        bs = float((seg == 16).sum()) * vox_cm3
        brain = float((seg > 0).sum()) * vox_cm3
        top_m1 = int(((seg[:, :, -1] == 1024) | (seg[:, :, -1] == 2024)).sum())
        top_s1 = int(((seg[:, :, -1] == 1022) | (seg[:, :, -1] == 2022)).sum())
        top_brain = int((seg[:, :, -1] > 0).sum())

        reasons = []
        if m1_l < 2.0 or m1_r < 2.0:
            reasons.append(f"small_m1({m1_l:.1f},{m1_r:.1f})")
        if s1_l < 2.0 or s1_r < 2.0:
            reasons.append(f"small_s1({s1_l:.1f},{s1_r:.1f})")
        if bs < 10.0:
            reasons.append(f"small_bs({bs:.1f})")
        if brain < 650.0:
            reasons.append(f"small_brain({brain:.0f})")
        if top_m1 > 0 or top_s1 > 0:
            reasons.append(f"vertex_clipped_m1s1({top_m1},{top_s1})")
        if top_brain > 500:
            reasons.append(f"vertex_clipped_brain({top_brain})")

        ct_img = nib.load(ct_p)
        return cid, {
            "ok": len(reasons) == 0,
            "reason": ";".join(reasons) if reasons else "ok",
            "center": cid[:4],
            "shape": list(ct_img.shape[:3]),
            "spacing_mm": [round(float(x), 4) for x in sp],
            "m1_l_cm3": round(m1_l, 2), "m1_r_cm3": round(m1_r, 2),
            "s1_l_cm3": round(s1_l, 2), "s1_r_cm3": round(s1_r, 2),
            "bs_cm3": round(bs, 2), "brain_cm3": round(brain, 1),
            "top_m1": top_m1, "top_s1": top_s1, "top_brain": top_brain,
        }
    except Exception as e:
        return cid, {"ok": False, "reason": f"exc:{e}"}


def build_one_sr25_cache(cid):
    scan_id = f"synthrad2025::{cid}_ncct"
    key = scan_id.replace("::", "__")
    out_v9 = os.path.join(V2_REAL_DIR, f"{key}.npz")
    out_ham = os.path.join(V2_LBL_DIR, f"{key}.npz")
    ct_p = os.path.abspath(os.path.join(SR25_PAIRED_DIR, f"{cid}_ct.nii.gz"))
    mr_p = os.path.abspath(os.path.join(SR25_PAIRED_DIR, f"{cid}_mr.nii.gz"))
    seg_p = os.path.abspath(os.path.join(SR25_SSEG_DIR, f"{cid}_synthseg.nii.gz"))

    j_v9 = {
        "scan_id": scan_id,
        "ct_path": ct_p,
        "t1_path": mr_p,
        "seg_paths": [seg_p],
        "seg_weights": [1.0],
        "out_npz": out_v9,
        "roi_npz": None,
        "label_quality": 0.95,
        "style_id": 2,
    }
    st1, msg1 = V9.process_one_paired(j_v9)
    if st1 == "err":
        return cid, ("err", f"v9:{msg1}", None)

    j_ham = {
        "scan_id": scan_id,
        "ref_npz": out_v9,
        "seg_paths": [seg_p],
        "seg_weights": [1.0],
        "ham_npz": out_ham,
    }
    st2, msg2 = H101.process_one(j_ham)
    if st2 == "err":
        return cid, ("err", f"ham:{msg2}", None)

    bf, sf, sha = compute_fp_from_npz(out_v9)
    return cid, ("ok", key, (bf, sf, sha))


def main():
    t0 = time.time()
    os.makedirs(V2_REAL_DIR, exist_ok=True)
    os.makedirs(V2_LBL_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(V2_MANIFEST), exist_ok=True)

    # 1. Symlink all v1_old real_paired caches into v2_cache (zero disk duplication)
    n_sym1 = n_sym2 = 0
    for src_dir, dst_dir in [(V1_REAL_DIR, V2_REAL_DIR), (V1_LBL_DIR, V2_LBL_DIR)]:
        for p in glob.glob(os.path.join(src_dir, "*.npz")):
            dst = os.path.join(dst_dir, os.path.basename(p))
            if not os.path.lexists(dst):
                os.symlink(os.path.abspath(p), dst)
                if src_dir == V1_REAL_DIR:
                    n_sym1 += 1
                else:
                    n_sym2 += 1
    print(f"[1/5] Symlinked v1_old caches: real_paired={n_sym1}, ham101={n_sym2}", flush=True)

    # 2. Audit SynthRAD2025 Task1/HN cranial completeness
    cids = sorted(os.path.basename(p).replace("_ct.nii.gz", "")
                  for p in glob.glob(os.path.join(SR25_PAIRED_DIR, "*_ct.nii.gz")))
    audits = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for cid, info in ex.map(audit_one_sr25, cids):
            audits[cid] = info

    passed_audit = [c for c in cids if audits[c]["ok"]]
    failed_audit = {c: audits[c]["reason"] for c in cids if not audits[c]["ok"]}
    print(f"[2/5] SynthRAD2025 cranial audit: {len(passed_audit)}/{len(cids)} full-vault passed, {len(failed_audit)} excluded", flush=True)
    if failed_audit:
        rc = Counter(r.split("(")[0] for r in failed_audit.values())
        print(f"      Excluded reasons: {dict(rc)}", flush=True)

    # 3. Build exact v9 + ham101 .npz caches for all passed SynthRAD2025 scans
    sr25_fps = {}
    build_errs = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for cid, (st, info, fp) in ex.map(build_one_sr25_cache, passed_audit):
            if st == "ok":
                sr25_fps[cid] = fp
            else:
                build_errs[cid] = info
    print(f"[3/5] Built SynthRAD2025 v9+HAM101 caches: ok={len(sr25_fps)}, err={len(build_errs)}", flush=True)

    # 4. Compute fingerprints for ALL v1_old real paired scans & check strict cross-deduplication
    with open(V1_MANIFEST) as f:
        v1_man = json.load(f)
    v1_entries = v1_man["entries"]
    v1_ids_lower = {e["subject_canon"].lower() for e in v1_entries}
    v1_shas = {e.get("array_sha256", "") for e in v1_entries if e.get("array_sha256")}

    v1_real_npzs = sorted(glob.glob(os.path.join(V1_REAL_DIR, "*.npz")))
    v1_names, v1_bf_list, v1_sf_list = [], [], []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for p, (bf, sf, sha) in zip(v1_real_npzs, ex.map(compute_fp_from_npz, v1_real_npzs)):
            v1_names.append(os.path.basename(p)[:-4])
            v1_bf_list.append(bf)
            v1_sf_list.append(sf)
            v1_shas.add(sha)

    V1_BF = np.stack(v1_bf_list, axis=0)  # (N_v1, D)
    V1_SF = np.stack(v1_sf_list, axis=0)

    clean_cids = []
    cross_collisions = []
    max_b_all, max_s_all = [], []
    for cid in sorted(sr25_fps.keys()):
        bf, sf, sha = sr25_fps[cid]
        b_cos = V1_BF @ bf
        s_cos = V1_SF @ sf
        bi = int(np.argmax(b_cos))
        si = int(np.argmax(s_cos))
        mb, ms = float(b_cos[bi]), float(s_cos[si])
        max_b_all.append(mb)
        max_s_all.append(ms)
        id_hit = cid.lower() in v1_ids_lower
        sha_hit = sha in v1_shas
        if id_hit or sha_hit or mb >= CROSS_BRAIN_COS_THR or ms >= CROSS_SKULL_COS_THR:
            cross_collisions.append({
                "cid": cid, "id_hit": id_hit, "sha_hit": sha_hit,
                "max_brain_cos": round(mb, 4), "brain_match": v1_names[bi],
                "max_skull_cos": round(ms, 4), "skull_match": v1_names[si],
            })
        else:
            clean_cids.append(cid)

    print(
        f"[4/5] Cross-cohort dedup vs {len(v1_names)} v1_old scans: clean={len(clean_cids)}, "
        f"collisions={len(cross_collisions)} | max_brain_cos={max(max_b_all):.4f} max_skull_cos={max(max_s_all):.4f}",
        flush=True,
    )

    # Intra-cohort deduplication via Union-Find
    parent = {c: c for c in clean_cids}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    intra_merges = []
    if len(clean_cids) > 1:
        C_BF = np.stack([sr25_fps[c][0] for c in clean_cids], axis=0)
        C_SF = np.stack([sr25_fps[c][1] for c in clean_cids], axis=0)
        BM = C_BF @ C_BF.T
        SM = C_SF @ C_SF.T
        for i in range(len(clean_cids)):
            for j in range(i + 1, len(clean_cids)):
                if BM[i, j] >= INTRA_BRAIN_COS_THR or SM[i, j] >= INTRA_SKULL_COS_THR:
                    union(clean_cids[i], clean_cids[j])
                    intra_merges.append({
                        "a": clean_cids[i], "b": clean_cids[j],
                        "brain_cos": round(float(BM[i, j]), 4),
                        "skull_cos": round(float(SM[i, j]), 4),
                    })

    clusters = defaultdict(list)
    for c in clean_cids:
        clusters[find(c)].append(c)

    # 5. Deterministic center-stratified 70/15/15 split on clusters
    rng = random.Random(SPLIT_SEED)
    by_center = defaultdict(list)
    for root, members in sorted(clusters.items()):
        ctr = audits[members[0]]["center"]
        by_center[ctr].append((root, sorted(members)))

    split_map = {}
    split_counts = Counter()
    for ctr, clist in sorted(by_center.items()):
        rng.shuffle(clist)
        n = len(clist)
        n_test = max(1, int(round(0.15 * n)))
        n_val = max(1, int(round(0.15 * n)))
        for idx, (root, members) in enumerate(clist):
            if idx < n_test:
                sp_name = "locked_test"
            elif idx < n_test + n_val:
                sp_name = "val"
            else:
                sp_name = "train"
            for m in members:
                split_map[m] = (sp_name, f"P_v2_{root}")
                split_counts[(ctr, sp_name)] += 1

    # Assemble manifest_v2.json preserving ALL v1_old entries verbatim!
    v2_entries = []
    for e in v1_entries:
        ec = dict(e)
        ec["split_era"] = "v1_old"
        v2_entries.append(ec)

    for cid in clean_cids:
        sp_name, clid = split_map[cid]
        info = audits[cid]
        _, _, sha = sr25_fps[cid]
        v2_entries.append({
            "scan_id": f"synthrad2025::{cid}_ncct",
            "dataset": "synthrad2025",
            "center": info["center"],
            "cohort_stratum": "hn_rt_paired",
            "task_group": "m1_paired_real",
            "modality": "ncct",
            "is_ct": True,
            "subject_raw": cid,
            "subject_canon": cid,
            "cluster_id": clid,
            "split": sp_name,
            "split_era": "v2_new",
            "oof_fold": -1,
            "shape": info["shape"],
            "spacing_mm": info["spacing_mm"],
            "array_sha256": sha,
            "path": os.path.abspath(os.path.join(SR25_PAIRED_DIR, f"{cid}_ct.nii.gz")),
        })

    v2_man = dict(v1_man)
    v2_man["schema_version"] = "v2_zero_leak_1"
    v2_man["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    v2_man["n_scans"] = len(v2_entries)
    v2_man["v2_new_summary"] = {
        "dataset": "synthrad2025",
        "total_raw": len(cids),
        "passed_cranial_audit": len(passed_audit),
        "built_cache": len(sr25_fps),
        "clean_dedup": len(clean_cids),
        "n_clusters": len(clusters),
        "cross_collisions_excluded": len(cross_collisions),
        "intra_merges": len(intra_merges),
        "splits_by_center": {f"{k[0]}_{k[1]}": v for k, v in sorted(split_counts.items())},
        "splits_total": dict(Counter(split_map[c][0] for c in clean_cids)),
    }
    v2_man["entries"] = v2_entries

    with open(V2_MANIFEST, "w") as f:
        json.dump(v2_man, f, indent=2)

    audit_report = {
        "summary": v2_man["v2_new_summary"],
        "max_cross_brain_cos": round(max(max_b_all), 4) if max_b_all else 0.0,
        "max_cross_skull_cos": round(max(max_s_all), 4) if max_s_all else 0.0,
        "p95_cross_brain_cos": round(float(np.percentile(max_b_all, 95)), 4) if max_b_all else 0.0,
        "p95_cross_skull_cos": round(float(np.percentile(max_s_all, 95)), 4) if max_s_all else 0.0,
        "cross_collisions": cross_collisions,
        "intra_merges": intra_merges,
        "failed_audit": failed_audit,
        "build_errors": build_errs,
        "per_case": audits,
    }
    with open(V2_AUDIT, "w") as f:
        json.dump(audit_report, f, indent=2)

    print(f"[5/5] DONE in {time.time()-t0:.1f}s! Wrote {V2_MANIFEST} & {V2_AUDIT}", flush=True)
    print("      v2_new splits:", v2_man["v2_new_summary"]["splits_total"], v2_man["v2_new_summary"]["splits_by_center"], flush=True)


if __name__ == "__main__":
    main()
