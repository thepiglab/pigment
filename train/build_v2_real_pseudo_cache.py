#!/usr/bin/env python3
"""Build strictly zero-leakage v2 Real Clinical CT/CTA Pseudo-Label Cache.

Combines:
  1. All existing 1,910 MBHSeg25 CTs (symlinked from data/pigment101_cache/mbhseg25_pseudo/)
  2. All 1.11B-segmented RSNA-ICA multi-continent high-res Head CTAs (~1,450 CTAs)
  3. Curated RSNA-ICH Normal (healthy ICH-negative, up to --max-rsna-normal) + ICH+ (--max-rsna-ich)
  4. All SinoCT Chinese Head CTs (~241 scans)
  5. All CQ500 Indian thin-slice Head CTs (once segmented; safe to re-run incrementally!)

Excludes SynthRAD2025 Task2/HN completely to eliminate any possible clinical-center proximity
to SynthRAD2025 Task1/HN locked test.

Strict Zero-Leakage Guard:
  Computes 3D canonical brain & skull fingerprints on EVERY candidate scan and rejects ANY scan
  whose cosine similarity against ANY val or locked_test scan in manifest_v2.json (both v1_old
  and v2_new!) exceeds brain_cos >= 0.89 or skull_cos >= 0.91, or matches SHA-256.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.abspath("tools/m1"))
import prepare_m1_dataset as P
import prepare_v9_multiclass as V9

ANT_FRONTAL_CIDS = np.array([41, 42, 69, 70, 73, 74, 83, 84, 85, 86], dtype=np.uint8)

# Exact 101-class -> 33-class LUT so pigment-33 v2 can train on the exact same cache too!
HAM101_TO_CLS33 = np.zeros(101, dtype=np.uint8)
# 0: BG, 1..6: M1_post L/R, M1_ant L/R, S1 L/R
for i in range(7):
    HAM101_TO_CLS33[i] = i
# 7..10: LatVent+InfLatVent -> 19, 20; 11: 3rd -> 21; 12: 4th -> 22; 13: CSF -> 23
HAM101_TO_CLS33[7] = 19; HAM101_TO_CLS33[8] = 20
HAM101_TO_CLS33[9] = 19; HAM101_TO_CLS33[10] = 20
HAM101_TO_CLS33[11] = 21; HAM101_TO_CLS33[12] = 22; HAM101_TO_CLS33[13] = 23
# 14..29: DeepGM L/R -> 17, 18
for i in range(14, 30):
    HAM101_TO_CLS33[i] = 17 if (i % 2 == 0) else 18
# 30: Brainstem -> 24; 31..34: Cerebellum -> 25, 26; 35..36: Cerebral WM -> 27, 28
HAM101_TO_CLS33[30] = 24
HAM101_TO_CLS33[31] = 25; HAM101_TO_CLS33[32] = 26
HAM101_TO_CLS33[33] = 25; HAM101_TO_CLS33[34] = 26
HAM101_TO_CLS33[35] = 27; HAM101_TO_CLS33[36] = 28
# Specific cortical gyri: SMA/SFG(85,86)->7,8; Paracentral(65,66)->9,10; cMFG(41,42)->11,12
# Broca(69,70,73,74)->13,14; Wernicke(49,50,89,90,91,92)->15,16; Insula(99,100)->29,30
for i in range(37, 101):
    HAM101_TO_CLS33[i] = 31 if (i % 2 == 1) else 32
for l_id, r_id, cl, cr in [
    (85, 86, 7, 8), (65, 66, 9, 10), (41, 42, 11, 12),
    (69, 70, 13, 14), (73, 74, 13, 14),
    (49, 50, 15, 16), (89, 90, 15, 16), (91, 92, 15, 16),
    (99, 100, 29, 30),
]:
    HAM101_TO_CLS33[l_id] = cl
    HAM101_TO_CLS33[r_id] = cr


def fp_from_m(m):
    ox, oy, oz = 16, 16, 28
    sx, sy, sz = 128, 160, 96
    b = m[0, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32)
    s = m[1, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32)
    bf = b.reshape(32, 4, 32, 5, 24, 4).mean(axis=(1, 3, 5)).ravel()
    sf = s.reshape(32, 4, 32, 5, 24, 4).mean(axis=(1, 3, 5)).ravel()
    bf -= bf.mean(); sf -= sf.mean()
    bn = np.linalg.norm(bf); sn = np.linalg.norm(sf)
    if bn > 1e-6: bf /= bn
    if sn > 1e-6: sf /= sn
    return bf.astype(np.float32), sf.astype(np.float32), hashlib.sha256(m.tobytes()).hexdigest()


def build_walls_101(cls_u8):
    m1 = (cls_u8 >= 1) & (cls_u8 <= 4)
    s1 = (cls_u8 == 5) | (cls_u8 == 6)
    ant = np.isin(cls_u8, ANT_FRONTAL_CIDS)
    st = np.ones((3, 3, 3), dtype=bool)
    m1_d = ndi.binary_dilation(m1, structure=st)
    cs = (m1_d & ndi.binary_dilation(s1, structure=st)).astype(np.uint8) * 255
    pcs = (m1_d & ndi.binary_dilation(ant, structure=st)).astype(np.uint8) * 255
    return np.stack([cs, pcs], axis=0)


_HOLD_BF = None
_HOLD_SF = None
_HOLD_SHAS = None


def _init_worker(hold_bf, hold_sf, hold_shas):
    global _HOLD_BF, _HOLD_SF, _HOLD_SHAS
    _HOLD_BF = hold_bf
    _HOLD_SF = hold_sf
    _HOLD_SHAS = hold_shas


def process_one(job):
    scan_id, ct_path, seg_path, out_npz, cohort = job
    if os.path.exists(out_npz) and os.path.getsize(out_npz) > 1000:
        return ("skip", cohort, scan_id, "")
    try:
        v_ct, A_ct, sp_ct = P.load_ct(ct_path)
        info = {}
        lo_w, hi_w = P.find_ic_box(v_ct, A_ct, sp_ct, info)
        shift = P.brain_hu_shift(v_ct, A_ct, lo_w, hi_w)
        lo_m, hi_m, sh_m = V9.margin_box(lo_w, hi_w)
        m_f, _ = P.sample_master(v_ct, A_ct, sp_ct, lo_m, hi_m, shape=sh_m, hu_shift=shift)
        m_u8 = np.round(np.clip(m_f, 0.0, 1.0) * 255.0).astype(np.uint8)

        # Strict biometric zero-leakage check against ALL v1_old + v2_new val/locked_test!
        bf, sf, sha = fp_from_m(m_u8)
        if sha in _HOLD_SHAS:
            return ("leak_block", cohort, scan_id, "sha256")
        mb = float((_HOLD_BF @ bf).max()) if len(_HOLD_BF) else 0.0
        ms = float((_HOLD_SF @ sf).max()) if len(_HOLD_SF) else 0.0
        if mb >= 0.89 or ms >= 0.91:
            return ("leak_block", cohort, scan_id, f"b={mb:.3f},s={ms:.3f}")

        # Sample 1.11B 101-class segmentation onto exact master+margin grid
        s_img = nib.as_closest_canonical(nib.load(seg_path))
        seg_arr = np.asarray(s_img.dataobj, dtype=np.uint8)
        A_seg = s_img.affine.astype(np.float64)
        cls101 = V9.sample_nearest_3d(seg_arr, A_seg, lo_m, hi_m, sh_m).astype(np.uint8)

        # Anatomical QC gate on MASTER interior
        ox, oy, oz = 16, 16, 28
        sx, sy, sz = 128, 160, 96
        mc = cls101[ox:ox+sx, oy:oy+sy, oz:oz+sz]
        m1_l = int(((mc == 1) | (mc == 3)).sum())
        m1_r = int(((mc == 2) | (mc == 4)).sum())
        s1_l = int((mc == 5).sum())
        s1_r = int((mc == 6).sum())
        bs = int((mc == 30).sum())
        brain = int((mc > 0).sum())
        if m1_l < 4000 or m1_r < 4000 or s1_l < 3500 or s1_r < 3500 or bs < 1500 or brain < 250000:
            return ("qc_skip", cohort, scan_id, f"m1=({m1_l},{m1_r}),bs={bs},br={brain}")

        walls = build_walls_101(cls101)
        cls33 = HAM101_TO_CLS33[np.minimum(cls101, 100)]
        tmp = f"{out_npz}.{os.getpid()}.tmp.npz"
        np.savez_compressed(
            tmp,
            m=m_u8,
            pigment101=cls101,
            cls33=cls33,
            walls=walls,
            lo_w=lo_w.astype(np.float32),
            hi_w=hi_w.astype(np.float32),
            hu_shift=np.float32(shift),
            label_quality=np.float32(0.92),
            m1_conf=np.float32(0.92),
        )
        os.replace(tmp, out_npz)
        return ("ok", cohort, scan_id, "")
    except Exception as e:
        return ("err", cohort, scan_id, str(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/v2_splits/manifest_v2.json")
    ap.add_argument("--real-npz-dir", default="data/v2_cache/real_paired")
    ap.add_argument("--out-dir", default="data/v2_cache/v2_real_pseudo")
    ap.add_argument("--max-rsna-normal", type=int, default=1800)
    ap.add_argument("--max-rsna-ich", type=int, default=450)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)

    # 1. Symlink all 1,910 existing MBHSeg25 zero-leak pseudo-labels
    n_mbh = 0
    for p in glob.glob("data/pigment101_cache/mbhseg25_pseudo/*.npz"):
        dst = os.path.join(a.out_dir, os.path.basename(p))
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(p), dst)
            n_mbh += 1
    print(f"[1/4] Symlinked MBHSeg25 pseudo-labels: {n_mbh} new (total mbh links ready)", flush=True)

    # 2. Load fingerprints of EVERY val & locked_test scan (both v1_old and v2_new!)
    man_path = a.manifest if os.path.exists(a.manifest) else "data/v9_splits/manifest.json"
    with open(man_path) as f:
        man = json.load(f)
    hold_paths = []
    hold_shas = set()
    for e in man["entries"]:
        if e.get("split") in ("val", "locked_test"):
            if e.get("array_sha256"):
                hold_shas.add(e["array_sha256"])
            key = e["scan_id"].replace("::", "__").replace("/", "_")
            p = os.path.join(a.real_npz_dir, f"{key}.npz")
            if not os.path.exists(p):
                p = os.path.join("data/v9_cache/real_paired", f"{key}.npz")
            if os.path.exists(p):
                hold_paths.append(p)

    def _load_hold(p):
        d = np.load(p)
        return fp_from_m(d["m"])

    h_bf, h_sf = [], []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for bf, sf, sha in ex.map(_load_hold, hold_paths):
            h_bf.append(bf); h_sf.append(sf); hold_shas.add(sha)
    HOLD_BF = np.stack(h_bf, axis=0) if h_bf else np.zeros((0, 32 * 32 * 24), dtype=np.float32)
    HOLD_SF = np.stack(h_sf, axis=0) if h_sf else np.zeros((0, 32 * 32 * 24), dtype=np.float32)
    print(f"[2/4] Loaded {len(HOLD_BF)} holdout (val + locked_test) fingerprints from {man_path}", flush=True)

    # 3. Assemble candidate v2 real clinical CT/CTA jobs
    jobs = []

    # 3a. ALL RSNA-ICA multi-continent high-res Head CTAs
    for seg_p in sorted(glob.glob("out/population_atlas_v2/segmentations/rsna_ica/*/*_seg.nii.gz")):
        sid = os.path.basename(seg_p).replace("_seg.nii.gz", "")
        ct_p = f"data/datasets_v2/rsna_ica/cta_nifti/{sid}.nii.gz"
        if os.path.exists(ct_p):
            jobs.append((sid, ct_p, seg_p, os.path.join(a.out_dir, f"{sid}.npz"), "rsna_ica"))

    # 3b. Stratified RSNA-ICH Normal (preferring higher-res / larger compressed files -> more slices!)
    rsna_norm = sorted(
        glob.glob("out/population_atlas_v2/segmentations/rsna_ich/unlabeled_normal/*_seg.nii.gz"),
        key=lambda p: os.path.getsize(f"data/datasets_v2/rsna_ich/nifti/normal/{os.path.basename(p).replace("_seg.nii.gz", "")}.nii.gz")
        if os.path.exists(f"data/datasets_v2/rsna_ich/nifti/normal/{os.path.basename(p).replace("_seg.nii.gz", "")}.nii.gz") else 0,
        reverse=True,
    )
    for seg_p in rsna_norm[:a.max_rsna_normal]:
        sid = os.path.basename(seg_p).replace("_seg.nii.gz", "")
        ct_p = f"data/datasets_v2/rsna_ich/nifti/normal/{sid}.nii.gz"
        if os.path.exists(ct_p):
            jobs.append((sid, ct_p, seg_p, os.path.join(a.out_dir, f"{sid}.npz"), "rsna_ich_normal"))

    # 3c. RSNA-ICH ICH+
    rsna_pos = sorted(
        glob.glob("out/population_atlas_v2/segmentations/rsna_ich/unlabeled_ich_pos/*_seg.nii.gz"),
        key=lambda p: os.path.getsize(f"data/datasets_v2/rsna_ich/nifti/ich_pos/{os.path.basename(p).replace("_seg.nii.gz", "")}.nii.gz")
        if os.path.exists(f"data/datasets_v2/rsna_ich/nifti/ich_pos/{os.path.basename(p).replace("_seg.nii.gz", "")}.nii.gz") else 0,
        reverse=True,
    )
    for seg_p in rsna_pos[:a.max_rsna_ich]:
        sid = os.path.basename(seg_p).replace("_seg.nii.gz", "")
        ct_p = f"data/datasets_v2/rsna_ich/nifti/ich_pos/{sid}.nii.gz"
        if os.path.exists(ct_p):
            jobs.append((sid, ct_p, seg_p, os.path.join(a.out_dir, f"{sid}.npz"), "rsna_ich_pos"))

    # 3d. ALL SinoCT Chinese Head CTs
    for seg_p in sorted(glob.glob("out/population_atlas_v2/segmentations/sinoct/*/*_seg.nii.gz")):
        sid = os.path.basename(seg_p).replace("_seg.nii.gz", "")
        raw_name = sid.replace("sinoct__", "")
        for cand in [
            f"data/datasets_v2/headctrrg/nifti/{raw_name}.nii.gz",
            f"data/datasets_v2/headctrrg/nifti/{sid}.nii.gz",
        ]:
            if os.path.exists(cand):
                jobs.append((sid, cand, seg_p, os.path.join(a.out_dir, f"{sid}.npz"), "sinoct"))
                break

    # 3e. ALL CQ500 Indian thin-slice Head CTs (if segmented)
    for seg_p in sorted(glob.glob("out/population_atlas_v2/segmentations/cq500/*/*_seg.nii.gz")):
        sid = os.path.basename(seg_p).replace("_seg.nii.gz", "")
        raw_name = sid.replace("cq500__", "")
        for cand in [
            f"data/datasets_v2/cq500/nifti/{sid}.nii.gz",
            f"data/datasets_v2/cq500/nifti/{raw_name}.nii.gz",
        ]:
            if os.path.exists(cand):
                jobs.append((sid, cand, seg_p, os.path.join(a.out_dir, f"{sid}.npz"), "cq500"))
                break

    if a.reverse:
        jobs = list(reversed(jobs))
    print(f"[3/4] Packing {len(jobs)} new clinical CT/CTA pseudo-labels across {a.workers} workers (reverse={a.reverse})...", flush=True)
    counts = Counter()
    leaks = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker, initargs=(HOLD_BF, HOLD_SF, hold_shas)) as ex:
        for i, (st, coh, sid, msg) in enumerate(ex.map(process_one, jobs, chunksize=4), 1):
            counts[(coh, st)] += 1
            if st == "leak_block":
                leaks.append({"cohort": coh, "scan_id": sid, "reason": msg})
            if i % 250 == 0 or i == len(jobs):
                print(f"  [{i}/{len(jobs)}] elapsed={time.time()-t0:.1f}s counts={dict(counts)}", flush=True)

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "total_npz_in_dir": len(glob.glob(os.path.join(a.out_dir, "*.npz"))),
        "counts": {f"{k[0]}__{k[1]}": v for k, v in sorted(counts.items())},
        "leak_blocks": leaks,
    }
    with open("data/v2_splits/v2_pseudo_cache_audit.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[4/4] DONE! Total v2_real_pseudo npzs={summary['total_npz_in_dir']} | leak_blocks={len(leaks)}", flush=True)


if __name__ == "__main__":
    main()
