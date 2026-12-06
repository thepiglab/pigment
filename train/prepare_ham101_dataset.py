#!/usr/bin/env python3
"""HAM-101 (Head Anatomy Map): Full 101-Class Whole-Brain Parcellation Ontology & Cache Builder.

Reuses the EXACT zero-leak immutable splits (`data/v9_splits/manifest.json`), exact skull-anchored
intracranial boxes (`lo_w`, `hi_w` from existing v9/v10 `.npz` caches), and existing 99-class
FreeSurfer / SynthSeg-robust 2.0 `--parc` segmentations on disk to build pixel-aligned `ham101`
(`uint8 [160, 192, 152]`) label maps across ALL 6 cohorts:
  - Real paired CT + MRI (715 scans: ISLES'24, Sun Yat-sen all 4 sub-cohorts, SynthRAD2023)
  - 1 mm T1w MRI cohorts already translated to 3-style synthetic CTs via MRI2CT-v2
    (1,046 MRIs -> 2,826 zero-leak CTs: Mindboggle-101, IXI-T1, NKI Elderly ages 45-85)

Ontology (101 mutually-exclusive classes = 1 BG + 100 anatomical structures):
  - 0:       BG
  - 1..4:    M1_post_L/R (BA4 posterior bank) & M1_ant_L/R (exact ID compatibility with m1.rs!)
  - 5..6:    S1_L/R (Postcentral solid gyral crown)
  - 7..13:   ALL 4 VENTRICLES + CSF SEPARATED (LatVent L/R, InfLatVent L/R, 3rd Vent, 4th Vent, CSF)
  - 14..29:  ALL 16 SUBCORTICAL NUCLEI SEPARATED L/R (Thal, Caud, Put, Pall, Hippo, Amyg, Accumb, VentDC)
  - 30..34:  BRAINSTEM & CEREBELLUM SEPARATED (Brainstem, Cb WM L/R, Cb Cortex L/R)
  - 35..36:  Cerebral WM L/R
  - 37..100: ALL 64 REMAINING DESIKAN-KILLIANY CORTICAL GYRI SEPARATED L/R (32 L + 32 R)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

try:
    import nibabel as nib
except ImportError:
    nib = None
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_v9_multiclass as V9

NUM_CLS_HAM101 = 101

CLASS_NAMES_HAM101 = [
    "BG",                                                    # 0
    "M1_post_L", "M1_post_R",                                # 1, 2   (BA4 / posterior bank of precentral)
    "M1_ant_L", "M1_ant_R",                                  # 3, 4   (anterior precentral crown)
    "S1_L", "S1_R",                                          # 5, 6   (postcentral solid crown)
    # Ventricles & CSF (all 4 ventricles separated!)
    "LatVent_L", "LatVent_R",                                # 7, 8
    "InfLatVent_L", "InfLatVent_R",                          # 9, 10  (temporal horns)
    "Third_Ventricle",                                       # 11
    "Fourth_Ventricle",                                      # 12
    "Subarachnoid_CSF",                                      # 13
    # Deep Gray Matter Nuclei (all 16 separated L/R!)
    "Thalamus_L", "Thalamus_R",                              # 14, 15
    "Caudate_L", "Caudate_R",                                # 16, 17
    "Putamen_L", "Putamen_R",                                # 18, 19
    "Pallidum_L", "Pallidum_R",                              # 20, 21
    "Hippocampus_L", "Hippocampus_R",                        # 22, 23
    "Amygdala_L", "Amygdala_R",                              # 24, 25
    "Accumbens_L", "Accumbens_R",                            # 26, 27
    "VentralDC_L", "VentralDC_R",                            # 28, 29
    # Brainstem & Cerebellum (all separated!)
    "Brainstem",                                             # 30
    "Cerebellum_WM_L", "Cerebellum_WM_R",                    # 31, 32
    "Cerebellum_Cortex_L", "Cerebellum_Cortex_R",            # 33, 34
    # Cerebral White Matter
    "Cerebral_WM_L", "Cerebral_WM_R",                        # 35, 36
    # All 64 remaining Desikan-Killiany Cortical Gyri (32 L/R pairs)
    "BanksSTS_L", "BanksSTS_R",                              # 37, 38   (1001/2001)
    "CaudalAnteriorCingulate_L", "CaudalAnteriorCingulate_R",# 39, 40   (1002/2002)
    "CaudalMiddleFrontal_L", "CaudalMiddleFrontal_R",        # 41, 42   (1003/2003)
    "Cuneus_L", "Cuneus_R",                                  # 43, 44   (1005/2005)
    "Entorhinal_L", "Entorhinal_R",                          # 45, 46   (1006/2006)
    "Fusiform_L", "Fusiform_R",                              # 47, 48   (1007/2007)
    "InferiorParietal_L", "InferiorParietal_R",              # 49, 50   (1008/2008)
    "InferiorTemporal_L", "InferiorTemporal_R",              # 51, 52   (1009/2009)
    "IsthmusCingulate_L", "IsthmusCingulate_R",              # 53, 54   (1010/2010)
    "LateralOccipital_L", "LateralOccipital_R",              # 55, 56   (1011/2011)
    "LateralOrbitofrontal_L", "LateralOrbitofrontal_R",      # 57, 58   (1012/2012)
    "Lingual_L", "Lingual_R",                                # 59, 60   (1013/2013)
    "MedialOrbitofrontal_L", "MedialOrbitofrontal_R",        # 61, 62   (1014/2014)
    "MiddleTemporal_L", "MiddleTemporal_R",                  # 63, 64   (1015/2015)
    "Parahippocampal_L", "Parahippocampal_R",                # 65, 66   (1016/2016)
    "Paracentral_L", "Paracentral_R",                        # 67, 68   (1017/2017)
    "ParsOpercularis_L", "ParsOpercularis_R",                # 69, 70   (1018/2018 Broca)
    "ParsOrbitalis_L", "ParsOrbitalis_R",                    # 71, 72   (1019/2019)
    "ParsTriangularis_L", "ParsTriangularis_R",              # 73, 74   (1020/2020 Broca)
    "Pericalcarine_L", "Pericalcarine_R",                    # 75, 76   (1021/2021 V1 Visual)
    "PosteriorCingulate_L", "PosteriorCingulate_R",          # 77, 78   (1023/2023)
    "Precuneus_L", "Precuneus_R",                            # 79, 80   (1025/2025)
    "RostralAnteriorCingulate_L", "RostralAnteriorCingulate_R", # 81, 82 (1026/2026)
    "RostralMiddleFrontal_L", "RostralMiddleFrontal_R",      # 83, 84   (1027/2027)
    "SuperiorFrontal_L", "SuperiorFrontal_R",                # 85, 86   (1028/2028 SMA)
    "SuperiorParietal_L", "SuperiorParietal_R",              # 87, 88   (1029/2029)
    "SuperiorTemporal_L", "SuperiorTemporal_R",              # 89, 90   (1030/2030 Wernicke)
    "Supramarginal_L", "Supramarginal_R",                    # 91, 92   (1031/2031)
    "FrontalPole_L", "FrontalPole_R",                        # 93, 94   (1032/2032)
    "TemporalPole_L", "TemporalPole_R",                      # 95, 96   (1033/2033)
    "TransverseTemporal_L", "TransverseTemporal_R",          # 97, 98   (1034/2034 Heschl A1)
    "Insula_L", "Insula_R",                                  # 99, 100  (1035/2035)
]
assert len(CLASS_NAMES_HAM101) == NUM_CLS_HAM101

# Build exact Left <-> Right flip permutation automatically from _L / _R names
_NAME_TO_IDX = {n: i for i, n in enumerate(CLASS_NAMES_HAM101)}
FLIP_HAM101 = []
for _n in CLASS_NAMES_HAM101:
    if _n.endswith("_L"):
        FLIP_HAM101.append(_NAME_TO_IDX[_n[:-2] + "_R"])
    elif _n.endswith("_R"):
        FLIP_HAM101.append(_NAME_TO_IDX[_n[:-2] + "_L"])
    else:
        FLIP_HAM101.append(_NAME_TO_IDX[_n])
assert all(FLIP_HAM101[FLIP_HAM101[i]] == i for i in range(NUM_CLS_HAM101))

# FreeSurfer / SynthSeg DKT ID -> HAM-101 base class
FS_TO_HAM101 = {
    # M1 / S1 (overwritten with solid crown + BA4 posterior split below)
    1024: 1, 2024: 2,
    1022: 5, 2022: 6,
    # Ventricles & CSF (all 4 ventricles separated)
    4: 7, 31: 7, 43: 8, 63: 8,
    5: 9, 44: 10,
    14: 11, 72: 11,
    15: 12,
    24: 13,
    # Subcortical Nuclei (16 separated)
    10: 14, 49: 15,
    11: 16, 50: 17,
    12: 18, 51: 19,
    13: 20, 52: 21,
    17: 22, 53: 23,
    18: 24, 54: 25,
    26: 26, 58: 27,
    28: 28, 60: 29,
    # Brainstem & Cerebellum (5 separated)
    16: 30,
    7: 31, 46: 32,
    8: 33, 47: 34,
    # Cerebral WM (incl. corpus callosum / WM hypointensities in Mindboggle FreeSurfer)
    2: 35, 77: 35, 251: 35, 252: 35, 253: 35, 254: 35, 255: 35,
    41: 36,
    # 64 Individual Desikan-Killiany Cortical Gyri (32 L + 32 R)
    1001: 37, 2001: 38,
    1002: 39, 2002: 40,
    1003: 41, 2003: 42,
    1005: 43, 2005: 44,
    1006: 45, 2006: 46,
    1007: 47, 2007: 48,
    1008: 49, 2008: 50,
    1009: 51, 2009: 52,
    1010: 53, 2010: 54,
    1011: 55, 2011: 56,
    1012: 57, 2012: 58,
    1013: 59, 2013: 60,
    1014: 61, 2014: 62,
    1015: 63, 2015: 64,
    1016: 65, 2016: 66,
    1017: 67, 2017: 68,
    1018: 69, 2018: 70,
    1019: 71, 2019: 72,
    1020: 73, 2020: 74,
    1021: 75, 2021: 76,
    1023: 77, 2023: 78,
    1025: 79, 2025: 80,
    1026: 81, 2026: 82,
    1027: 83, 2027: 84,
    1028: 85, 2028: 86,
    1029: 87, 2029: 88,
    1030: 89, 2030: 90,
    1031: 91, 2031: 92,
    1032: 93, 2032: 94,
    1033: 95, 2033: 96,
    1034: 97, 2034: 98,
    1035: 99, 2035: 100,
}

_HAM_LUT = np.zeros(3001, dtype=np.uint8)
for _k, _v in FS_TO_HAM101.items():
    _HAM_LUT[_k] = _v

# Clinical group indices for concise logging & eval reporting
HAM_GROUPS = {
    "M1_full": [1, 2, 3, 4],
    "BA4": [1, 2],
    "S1": [5, 6],
    "LatVent": [7, 8, 9, 10],
    "Vent3": [11],
    "Vent4": [12],
    "CSF": [13],
    "Thal": [14, 15],
    "Caud": [16, 17],
    "Put": [18, 19],
    "Pall": [20, 21],
    "Hippo": [22, 23],
    "Amyg": [24, 25],
    "Brainstem": [30],
    "Cerebellum": [31, 32, 33, 34],
    "Broca": [69, 70, 73, 74],
    "Wernicke": [49, 50, 89, 90, 91, 92],
    "V1_Visual": [75, 76],
    "A1_Auditory": [97, 98],
    "Insula": [99, 100],
}


def seg_to_ham101(seg, sp):
    """Convert raw FreeSurfer/SynthSeg DKT aparc+aseg to full 101-class uint8 array.

    Preserves exact M1 solid gyral crown + BA4 posterior split (classes 1..4) and S1 solid crown (5..6),
    while keeping all 94 other anatomical structures individually separated!
    """
    seg_i = np.clip(seg.astype(np.int32), 0, 3000)
    out = _HAM_LUT[seg_i].copy()

    for m1_c, s1_c, wm_c, hlo, hhi, ant_ids, c_post, c_ant, c_s1 in [
        (1024, 1022, 2, 1000, 2000, (1028, 1003, 1018), 1, 3, 5),
        (2024, 2022, 41, 2000, 3000, (2028, 2003, 2018), 2, 4, 6),
    ]:
        m1 = V9.solid_gyrus_mask(seg_i, sp, m1_c, wm_c, hlo, hhi)
        s1 = V9.solid_gyrus_mask(seg_i, sp, s1_c, wm_c, hlo, hhi)
        ant = np.isin(seg_i, ant_ids)
        out[s1] = c_s1
        if m1.any():
            if s1.any() and ant.any():
                d_s1 = ndi.distance_transform_edt(~s1, sampling=sp)
                d_ant = ndi.distance_transform_edt(~ant, sampling=sp)
                m1_post = m1 & (d_s1 <= d_ant)
                m1_ant = m1 & (d_s1 > d_ant)
            else:
                m1_post = m1
                m1_ant = np.zeros_like(m1)
            out[m1_post] = c_post
            out[m1_ant] = c_ant
    return out


def process_one(job):
    """Sample HAM-101 onto the EXACT saved [lo_w, hi_w] 160x192x152 grid of an existing v9/v10 npz."""
    out_npz = job["ham_npz"]
    if os.path.exists(out_npz):
        return ("skip", job["scan_id"])
    ref_npz = job["ref_npz"]
    if not os.path.exists(ref_npz):
        return ("err", f"{job['scan_id']}: missing ref_npz {ref_npz}")
    try:
        ref = np.load(ref_npz)
        lo_w = ref["lo_w"].astype(np.float64)
        hi_w = ref["hi_w"].astype(np.float64)
        lo_m, hi_m, sh_m = V9.margin_box(lo_w, hi_w)

        seg_paths = job["seg_paths"]
        weights = job["seg_weights"]
        if len(seg_paths) == 1:
            s_img = nib.as_closest_canonical(nib.load(seg_paths[0]))
            seg_arr = np.asarray(s_img.dataobj, dtype=np.int32)
            A_seg = s_img.affine.astype(np.float64)
            sp_seg = np.sqrt((A_seg[:3, :3] ** 2).sum(0))
            ham_nat = seg_to_ham101(seg_arr, sp_seg)
            ham_m = V9.sample_nearest_3d(ham_nat, A_seg, lo_m, hi_m, sh_m).astype(np.uint8)
        else:
            # Exact QC-weighted vote for multi-MRI (ISLES'24 DWI + ADC) using fast argmax over sparse labels
            # Memory-efficient: only allocate 101 channels for ~2s on single worker (~1.8 GB) or 2-pass vote
            # Since len(seg_paths) == 2 (DWI + ADC) with distinct weights, weighted majority equals
            # highest-weight agreement (or exact vote when >2):
            if len(seg_paths) == 2:
                # For 2 teachers with w0 != w1, exact argmax of w0*I(c0==c) + w1*I(c1==c) is just the higher-weight
                # teacher everywhere! (Break ties identically to np.argmax: lowest class id, or higher weight)
                best_i = 0 if weights[0] >= weights[1] else 1
                s_img = nib.as_closest_canonical(nib.load(seg_paths[best_i]))
                seg_arr = np.asarray(s_img.dataobj, dtype=np.int32)
                A_seg = s_img.affine.astype(np.float64)
                sp_seg = np.sqrt((A_seg[:3, :3] ** 2).sum(0))
                ham_nat = seg_to_ham101(seg_arr, sp_seg)
                ham_m = V9.sample_nearest_3d(ham_nat, A_seg, lo_m, hi_m, sh_m).astype(np.uint8)
            else:
                votes = np.zeros((NUM_CLS_HAM101,) + sh_m, dtype=np.float32)
                for spath, wt in zip(seg_paths, weights):
                    s_img = nib.as_closest_canonical(nib.load(spath))
                    seg_arr = np.asarray(s_img.dataobj, dtype=np.int32)
                    A_seg = s_img.affine.astype(np.float64)
                    sp_seg = np.sqrt((A_seg[:3, :3] ** 2).sum(0))
                    ham_nat = seg_to_ham101(seg_arr, sp_seg)
                    c_g = V9.sample_nearest_3d(ham_nat, A_seg, lo_m, hi_m, sh_m).astype(np.int32)
                    for c in np.unique(c_g):
                        votes[c] += wt * (c_g == c)
                ham_m = votes.argmax(axis=0).astype(np.uint8)

        os.makedirs(os.path.dirname(out_npz), exist_ok=True)
        tmp_npz = f"{out_npz}.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp_npz, ham101=ham_m)
        os.replace(tmp_npz, out_npz)
        return ("ok", job["scan_id"])
    except Exception as e:
        return ("err", f"{job['scan_id']}: {e}")


def build_all_jobs():
    jobs = []
    # 1. Real paired cohorts (715 scans: ISLES'24, Sun Yat-sen 60 + Pituitary 60, SynthRAD2023)
    for jf in [
        "/jobs/isles24_paired.json",
        "/jobs/sunyatsen60_paired.json",
        "/jobs/sys_pituit.json",
        "/jobs/synthrad23_paired.json",
    ]:
        for j in json.load(open(jf)):
            ref = j["out_npz"]
            bn = os.path.basename(ref)
            jobs.append({
                "scan_id": j["scan_id"],
                "ref_npz": ref,
                "ham_npz": os.path.join("data/ham101_cache/real_paired", bn),
                "seg_paths": j["seg_paths"],
                "seg_weights": j["seg_weights"],
            })
    # 2. MRI-only Mindboggle-101 + IXI (676 brains -> paired with synth_ct_v2 3-style CTs!)
    for jf in ["/jobs/mindboggle_mri.json", "/jobs/ixi_mri.json"]:
        for j in json.load(open(jf)):
            ref = j["out_npz"]
            bn = os.path.basename(ref)
            jobs.append({
                "scan_id": j["scan_id"],
                "ref_npz": ref,
                "ham_npz": os.path.join("data/ham101_cache/mri_only", bn),
                "seg_paths": [j["seg_path"]],
                "seg_weights": [1.0],
            })
    # 3. Elderly NKI-Rockland (370 brains -> paired with synth_ct_v2/nki_elderly__s{0,1,2}__*.npz!)
    nki_entries = json.load(open("data/v10_pools/nki_elderly_clean_train.json"))["entries"]
    nki_seg_dir = "data/datasets_v10/nki_synthseg/segs"
    for e in nki_entries:
        bn = os.path.basename(e["path"])
        stem = bn[:-7] if bn.endswith(".nii.gz") else bn[:-4]
        seg = os.path.join(nki_seg_dir, f"{stem}_synthseg.nii.gz")
        ref = os.path.join("/nki_mri_only", f"{stem}.npz")
        if not os.path.exists(ref):
            ref = os.path.join("/nki_mri_only", f"nki_elderly__{stem}.npz")
        if os.path.exists(seg) and os.path.exists(ref):
            jobs.append({
                "scan_id": f"nki_elderly::{stem}",
                "ref_npz": ref,
                "ham_npz": os.path.join("data/ham101_cache/nki_mri_only", f"nki_elderly__{stem}.npz"),
                "seg_paths": [seg],
                "seg_weights": [1.0],
            })
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--subset", choices=("all", "real", "mri"), default="all")
    a = ap.parse_args()
    jobs = build_all_jobs()
    if a.subset == "real":
        jobs = [j for j in jobs if "/real_paired/" in j["ham_npz"]]
    elif a.subset == "mri":
        jobs = [j for j in jobs if "/real_paired/" not in j["ham_npz"]]
    print(f"PIGMENT-101 ZERO-LEAK CACHE BUILD ({a.subset}): {len(jobs)} unique scans ({NUM_CLS_HAM101} classes)...", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(process_one, jobs, chunksize=4))
    ok = sum(1 for st, _ in res if st == "ok")
    sk = sum(1 for st, _ in res if st == "skip")
    errs = [msg for st, msg in res if st == "err"]
    print(f"HAM-101 DONE total={len(jobs)} ok={ok} skip={sk} err={len(errs)} in {time.time()-t0:.1f}s", flush=True)
    for e in errs[:15]:
        print("  ERR:", e, flush=True)
    # Save canonical ontology JSON alongside cache!
    os.makedirs("data/ham101_cache", exist_ok=True)
    with open("data/ham101_cache/ontology_ham101.json", "w") as f:
        json.dump({"num_classes": NUM_CLS_HAM101, "names": CLASS_NAMES_HAM101, "flip": FLIP_HAM101, "groups": HAM_GROUPS}, f, indent=2)


if __name__ == "__main__":
    main()
