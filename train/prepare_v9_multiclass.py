#!/usr/bin/env python3
"""Unified v9 33-class whole-brain + BA4/M1_post + sulcal wall dataset builder.

Supports:
  - Paired real CT + co-registered MRI parcellation (`isles24`, `sunyatsen`, `synthrad2023`):
      Produces canonical master+margin (160x192x152) `.npz` with:
        m       uint8 [2, 160, 192, 152]   exact Rust-parity brain & wide HU channels
        t1      uint8 [1, 160, 192, 152]   paired normalized 3D T1w (when available, for MRI->CT training)
        cls33   uint8 [160, 192, 152]      33 mutually-exclusive anatomical classes (0..32)
        walls   uint8 [2, 160, 192, 152]   full-res Central Sulcus (0) & Precentral Sulcus (1) walls
        lo_w, hi_w, hu_shift, label_quality, style_id
  - MRI-only cohorts (`mindboggle101`, `ixi`) for 3D MRI->CT synthetic scaling:
      Uses the brain/CSF mask vertex box matching CT `find_ic_box` geometry and saves (t1, cls33, walls).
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
import leakage_guard as LG
try:
    import prepare_m1_dataset as P
except ImportError:
    P = None

NUM_CLS_V9 = 33
CLASS_NAMES_V9 = [
    "BG",
    "M1_post_L", "M1_post_R",        # 1, 2  (posterior bank / BA4 + hand-knob core)
    "M1_ant_L", "M1_ant_R",          # 3, 4  (anterior precentral crown; M1_full = M1_post | M1_ant)
    "S1_L", "S1_R",                  # 5, 6  (solid postcentral gyrus)
    "SMA_SFG_L", "SMA_SFG_R",        # 7, 8  (superior frontal gyrus / SMA)
    "Paracentral_L", "Paracentral_R",# 9, 10 (medial leg motor/sensory)
    "cMFG_L", "cMFG_R",              # 11, 12 (caudal middle frontal / premotor)
    "Broca_L", "Broca_R",            # 13, 14 (pars opercularis + pars triangularis)
    "Wernicke_L", "Wernicke_R",      # 15, 16 (supramarginal + inferior parietal + STG)
    "SPL_L", "SPL_R",                # 17, 18 (superior parietal + precuneus)
    "Insula_L", "Insula_R",          # 19, 20
    "Frontal_Other_L", "Frontal_Other_R",  # 21, 22
    "TempOcc_Other_L", "TempOcc_Other_R",  # 23, 24
    "DeepGM_L", "DeepGM_R",          # 25, 26 (thalamus, caudate, putamen, pallidum, hippo, amyg)
    "LatVent_L", "LatVent_R",        # 27, 28
    "Cerebral_WM_L", "Cerebral_WM_R",# 29, 30
    "CSF_MidVent",                   # 31 (3rd/4th vent + CSF)
    "Brainstem_Cerebellum",          # 32
]

# Exact Left<->Right flip permutation for 33 classes
FLIP_V9 = [
    0,
    2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15,
    18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29,
    31, 32,
]

# Lookup table from FreeSurfer / SynthSeg DKT aparc+aseg integer ID -> v9 base class
# (M1_post/M1_ant/S1 solid crowns overwrite cortical+crown voxels cleanly afterward)
FS_TO_V9 = {
    # Left cortex (1000..1035)
    1024: 1,   # precentral (split into 1/3 below)
    1022: 5,   # postcentral (expanded to solid crown below)
    1028: 7,   # superiorfrontal / SMA
    1017: 9,   # paracentral
    1003: 11,  # caudalmiddlefrontal
    1018: 13, 1020: 13,  # Broca: parsopercularis, parstriangularis
    1031: 15, 1008: 15, 1030: 15,  # Wernicke/IPL: supramarginal, inferiorparietal, superiortemporal
    1029: 17, 1025: 17,  # superiorparietal, precuneus
    1035: 19,  # insula
    1002: 21, 1010: 21, 1012: 21, 1014: 21, 1019: 21, 1023: 21, 1026: 21, 1027: 21, 1032: 21,  # Frontal/Cingulate other
    1001: 23, 1005: 23, 1006: 23, 1007: 23, 1009: 23, 1011: 23, 1013: 23, 1015: 23, 1016: 23, 1021: 23, 1033: 23, 1034: 23,  # Temp/Occ
    # Right cortex (2000..2035)
    2024: 2,
    2022: 6,
    2028: 8,
    2017: 10,
    2003: 12,
    2018: 14, 2020: 14,
    2031: 16, 2008: 16, 2030: 16,
    2029: 18, 2025: 18,
    2035: 20,
    2002: 22, 2010: 22, 2012: 22, 2014: 22, 2019: 22, 2023: 22, 2026: 22, 2027: 22, 2032: 22,
    2001: 24, 2005: 24, 2006: 24, 2007: 24, 2009: 24, 2011: 24, 2013: 24, 2015: 24, 2016: 24, 2021: 24, 2033: 24, 2034: 24,
    # Deep GM L/R
    10: 25, 11: 25, 12: 25, 13: 25, 17: 25, 18: 25, 26: 25, 28: 25,
    49: 26, 50: 26, 51: 26, 52: 26, 53: 26, 54: 26, 58: 26, 60: 26,
    # Lateral Ventricles L/R
    4: 27, 5: 27, 31: 27,
    43: 28, 44: 28, 63: 28,
    # Cerebral WM L/R
    2: 29, 3: 21,  # 3 = generic left cortex if unparcellated
    41: 30, 42: 22,
    # Midline CSF / 3rd / 4th Ventricles
    14: 31, 15: 31, 24: 31, 72: 31,
    # Brainstem & Cerebellum
    7: 32, 8: 32, 16: 32, 46: 32, 47: 32,
}

# Build fast numpy LUT up to 3000
_LUT = np.zeros(3001, dtype=np.uint8)
for _k, _v in FS_TO_V9.items():
    _LUT[_k] = _v


def solid_gyrus_mask(seg, sp, ctx_lbl, wm_lbl, hemi_lo, hemi_hi, max_mm=5.0):
    """Exact same gyral crown rule as prepare_m1_dataset.py: cortex + WM within <=5mm closer to this gyrus."""
    ctx = seg == ctx_lbl
    if not ctx.any():
        return ctx
    other_ctx = (seg >= hemi_lo) & (seg < hemi_hi) & (seg != ctx_lbl)
    wm = seg == wm_lbl
    if not wm.any():
        return ctx
    d_self = ndi.distance_transform_edt(~ctx, sampling=sp)
    if other_ctx.any():
        d_other = ndi.distance_transform_edt(~other_ctx, sampling=sp)
        crown = wm & (d_self <= max_mm) & (d_self < d_other)
    else:
        crown = wm & (d_self <= max_mm)
    return ctx | crown


def seg_to_33cls_and_walls(seg, sp, ba4_masks=None):
    """Convert FreeSurfer/SynthSeg DKT aparc+aseg integer array to (cls33 [uint8], walls [2, uint8]).

    If `ba4_masks=(ba4_L, ba4_R)` is provided (from FreeSurfer BA_exvivo on 1mm T1w), uses exact
    cytoarchitectonic BA4 inside solid M1 for `M1_post` (classes 1/2); otherwise splits solid M1
    cleanly into posterior Central-Sulcus bank (`d_CS <= d_PCS`) vs anterior crown (`M1_ant`, 3/4).
    """
    seg_i = np.clip(seg.astype(np.int32), 0, 3000)
    cls33 = _LUT[seg_i].copy()

    cs_wall = np.zeros(seg.shape, dtype=bool)
    pcs_wall = np.zeros(seg.shape, dtype=bool)

    for side_idx, (m1_c, s1_c, wm_c, hlo, hhi, ant_ids, c_post, c_ant, c_s1) in enumerate([
        (1024, 1022, 2, 1000, 2000, (1028, 1003, 1018), 1, 3, 5),
        (2024, 2022, 41, 2000, 3000, (2028, 2003, 2018), 2, 4, 6),
    ]):
        m1 = solid_gyrus_mask(seg_i, sp, m1_c, wm_c, hlo, hhi)
        s1 = solid_gyrus_mask(seg_i, sp, s1_c, wm_c, hlo, hhi)
        ant = np.isin(seg_i, ant_ids)

        cls33[s1] = c_s1
        if m1.any():
            if ba4_masks is not None and ba4_masks[side_idx] is not None and (ba4_masks[side_idx] & m1).any():
                m1_post = m1 & ba4_masks[side_idx]
                m1_ant = m1 & (~m1_post)
            elif s1.any() and ant.any():
                d_s1 = ndi.distance_transform_edt(~s1, sampling=sp)
                d_ant = ndi.distance_transform_edt(~ant, sampling=sp)
                m1_post = m1 & (d_s1 <= d_ant)
                m1_ant = m1 & (d_s1 > d_ant)
            else:
                m1_post = m1
                m1_ant = np.zeros_like(m1)
            cls33[m1_post] = c_post
            cls33[m1_ant] = c_ant

            # Crisp 2.5 mm sulcal interface walls
            d_m1 = ndi.distance_transform_edt(~m1, sampling=sp)
            if s1.any():
                d_s1 = ndi.distance_transform_edt(~s1, sampling=sp)
                cs_wall |= (d_m1 <= 2.5) & (d_s1 <= 2.5)
            if ant.any():
                d_ant = ndi.distance_transform_edt(~ant, sampling=sp)
                pcs_wall |= (d_m1 <= 2.5) & (d_ant <= 2.5)

    walls = np.stack([cs_wall, pcs_wall], axis=0).astype(np.uint8) * 255
    return cls33, walls


def margin_box(lo_w, hi_w):
    """Exact 160x192x152 padded master grid corners matching prepare_m1_dataset.py."""
    ms = np.array(P.MASTER_SHAPE, dtype=np.float64)
    mlo = np.array(P.MARGIN_LO, dtype=np.float64)
    mhi = np.array(P.MARGIN_HI, dtype=np.float64)
    step = (hi_w - lo_w) / ms
    lo_m = lo_w - mlo * step
    hi_m = hi_w + mhi * step
    shape_m = tuple(int(P.MASTER_SHAPE[i] + P.MARGIN_LO[i] + P.MARGIN_HI[i]) for i in range(3))
    return lo_m, hi_m, shape_m


def find_mri_ic_box(seg, A, sp):
    """Vertex-anchored canonical intracranial box from MRI parcellation (matching CT find_ic_box)."""
    ic = seg > 0
    if ic.sum() < 1000:
        raise ValueError("Empty MRI parcellation mask")
    ijk = np.argwhere(ic)
    pts_w = (A[:3, :3] @ ijk.T).T + A[:3, 3]
    z_top = float(pts_w[:, 2].max())
    slab = pts_w[pts_w[:, 2] >= z_top - P.TOP_SLAB_MM]
    lo_w = np.array([slab[:, 0].min() - P.PAD_MM, slab[:, 1].min() - P.PAD_MM, 0.0], dtype=np.float64)
    hi_w = np.array([slab[:, 0].max() + P.PAD_MM, slab[:, 1].max() + P.PAD_MM, z_top + P.PAD_MM], dtype=np.float64)
    lo_w[2] = hi_w[2] - P.Z_FRAC * (hi_w[1] - lo_w[1])
    return lo_w, hi_w


def sample_nearest_3d(vol, A, lo_w, hi_w, shape):
    Ainv = np.linalg.inv(A)
    wx, wy, wz = P.world_axes(lo_w, hi_w, shape)
    vx, vy, vz = np.broadcast_arrays(*P.world_to_vox(Ainv, wx, wy, wz))
    return ndi.map_coordinates(vol, [vx, vy, vz], order=0, mode="constant", cval=0)


def sample_linear_3d(vol, A, lo_w, hi_w, shape, cval=0.0):
    Ainv = np.linalg.inv(A)
    wx, wy, wz = P.world_axes(lo_w, hi_w, shape)
    vx, vy, vz = np.broadcast_arrays(*P.world_to_vox(Ainv, wx, wy, wz))
    return ndi.map_coordinates(vol.astype(np.float32), [vx, vy, vz], order=1, mode="constant", cval=cval)


def normalize_t1_u8(t1_vol, brain_mask=None):
    """Robust 0..255 uint8 normalization of 3D T1w MRI inside head/brain."""
    fg = brain_mask if (brain_mask is not None and brain_mask.sum() > 500) else (t1_vol > np.percentile(t1_vol, 25))
    lo, hi = np.percentile(t1_vol[fg], [1.0, 99.5])
    x = np.clip((t1_vol - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    return np.round(x * 255.0).astype(np.uint8)


def extract_peri1mm_roi(ct_vol, A_ct, cls33_native, A_seg, walls_native, hu_shift, roi_shape=(128, 128, 112), vox_mm=1.0):
    """Extract a 1.0 mm isotropic peri-rolandic ROI centered on the bilateral M1+S1 strip.

    Runtime crop is 96x96x80 (1.0 mm); we store 128x128x112 with +/-16mm margin for shift/rot aug!
    """
    m1s1 = (cls33_native >= 1) & (cls33_native <= 6)
    if m1s1.sum() < 200:
        return None
    ijk = np.argwhere(m1s1)
    pts_w = (A_seg[:3, :3] @ ijk.T).T + A_seg[:3, 3]
    ctr = pts_w.mean(axis=0)  # RAS+ mm center of bilateral peri-rolandic band
    half = np.array(roi_shape, dtype=np.float64) * vox_mm * 0.5
    lo_r = ctr - half
    hi_r = ctr + half

    hu = sample_linear_3d(ct_vol, A_ct, lo_r, hi_r, roi_shape, cval=-1000.0)
    ch0 = np.clip(hu - hu_shift, 0.0, 80.0) / 80.0
    ch1 = (np.clip(hu, -50.0, 250.0) + 50.0) / 300.0
    m_roi = np.round(np.stack([ch0, ch1], axis=0) * 255.0).astype(np.uint8)

    cls_roi = sample_nearest_3d(cls33_native, A_seg, lo_r, hi_r, roi_shape).astype(np.uint8)
    w0 = sample_linear_3d(walls_native[0], A_seg, lo_r, hi_r, roi_shape, cval=0.0)
    w1 = sample_linear_3d(walls_native[1], A_seg, lo_r, hi_r, roi_shape, cval=0.0)
    w_roi = np.round(np.clip(np.stack([w0, w1], axis=0), 0.0, 255.0)).astype(np.uint8)
    return dict(m_roi=m_roi, cls_roi=cls_roi, w_roi=w_roi, ctr_w=ctr.astype(np.float32), lo_r=lo_r.astype(np.float32), hi_r=hi_r.astype(np.float32))


def process_one_paired(job):
    """Build master+margin (160x192x152) + optional 1mm peri-rolandic ROI for one paired CT scan."""
    out_npz = job["out_npz"]
    roi_npz = job.get("roi_npz")
    if os.path.exists(out_npz) and (roi_npz is None or os.path.exists(roi_npz)):
        return ("skip", job["scan_id"])
    try:
        v_ct, A_ct, sp_ct = P.load_ct(job["ct_path"])
        info = {}
        lo_w, hi_w = P.find_ic_box(v_ct, A_ct, sp_ct, info)
        shift = P.brain_hu_shift(v_ct, A_ct, lo_w, hi_w)
        lo_m, hi_m, sh_m = margin_box(lo_w, hi_w)
        m_f, _ = P.sample_master(v_ct, A_ct, sp_ct, lo_m, hi_m, shape=sh_m, hu_shift=shift)
        m_u8 = np.round(np.clip(m_f, 0.0, 1.0) * 255.0).astype(np.uint8)

        # Load label parcellation(s) — single 1mm T1w seg or multi-teacher DWI+ADC consensus
        seg_paths = job["seg_paths"]
        weights = job["seg_weights"]
        if len(seg_paths) == 1:
            s_img = nib.as_closest_canonical(nib.load(seg_paths[0]))
            seg_arr = np.asarray(s_img.dataobj, dtype=np.int32)
            A_seg = s_img.affine.astype(np.float64)
            sp_seg = np.sqrt((A_seg[:3, :3] ** 2).sum(0))
            cls_nat, w_nat = seg_to_33cls_and_walls(seg_arr, sp_seg)
            cls_m = sample_nearest_3d(cls_nat, A_seg, lo_m, hi_m, sh_m).astype(np.uint8)
            w0 = sample_linear_3d(w_nat[0], A_seg, lo_m, hi_m, sh_m, cval=0.0)
            w1 = sample_linear_3d(w_nat[1], A_seg, lo_m, hi_m, sh_m, cval=0.0)
            walls_m = np.round(np.clip(np.stack([w0, w1], axis=0), 0.0, 255.0)).astype(np.uint8)
            roi = extract_peri1mm_roi(v_ct, A_ct, cls_nat, A_seg, w_nat, shift) if roi_npz else None
        else:
            # Multi-teacher QC-weighted vote on master grid (for ISLES'24 DWI + ADC teachers)
            votes = np.zeros((NUM_CLS_V9,) + sh_m, dtype=np.float32)
            w_acc = np.zeros((2,) + sh_m, dtype=np.float32)
            w_tot = 0.0
            best_nat = None
            for spath, wt in zip(seg_paths, weights):
                s_img = nib.as_closest_canonical(nib.load(spath))
                seg_arr = np.asarray(s_img.dataobj, dtype=np.int32)
                A_seg = s_img.affine.astype(np.float64)
                sp_seg = np.sqrt((A_seg[:3, :3] ** 2).sum(0))
                cls_nat, w_nat = seg_to_33cls_and_walls(seg_arr, sp_seg)
                c_g = sample_nearest_3d(cls_nat, A_seg, lo_m, hi_m, sh_m).astype(np.int32)
                for c in range(NUM_CLS_V9):
                    votes[c] += wt * (c_g == c)
                w_acc[0] += wt * sample_linear_3d(w_nat[0], A_seg, lo_m, hi_m, sh_m, cval=0.0)
                w_acc[1] += wt * sample_linear_3d(w_nat[1], A_seg, lo_m, hi_m, sh_m, cval=0.0)
                w_tot += wt
                if best_nat is None or wt > best_nat[0]:
                    best_nat = (wt, cls_nat, A_seg, w_nat)
            cls_m = votes.argmax(axis=0).astype(np.uint8)
            walls_m = np.round(np.clip(w_acc / max(w_tot, 1e-6), 0.0, 255.0)).astype(np.uint8)
            roi = extract_peri1mm_roi(v_ct, A_ct, best_nat[1], best_nat[2], best_nat[3], shift) if (roi_npz and best_nat) else None

        save_dict = dict(
            m=m_u8,
            cls33=cls_m,
            walls=walls_m,
            lo_w=lo_w.astype(np.float32),
            hi_w=hi_w.astype(np.float32),
            hu_shift=np.float32(shift),
            label_quality=np.float32(job["label_quality"]),
            style_id=np.int32(job["style_id"]),
        )
        # Optionally sample paired 3D T1w onto the EXACT same master+margin grid for 3D MRI->CT training!
        if job.get("t1_path") and os.path.exists(job["t1_path"]):
            t1_img = nib.as_closest_canonical(nib.load(job["t1_path"]))
            t1_arr = np.asarray(t1_img.dataobj, dtype=np.float32)
            if t1_arr.ndim == 4:
                t1_arr = t1_arr[..., 0]
            t1_g = sample_linear_3d(t1_arr, t1_img.affine.astype(np.float64), lo_m, hi_m, sh_m, cval=0.0)
            save_dict["t1"] = normalize_t1_u8(t1_g, brain_mask=(cls_m > 0))[None]

        os.makedirs(os.path.dirname(out_npz), exist_ok=True)
        np.savez_compressed(out_npz, **save_dict)
        if roi_npz and roi is not None:
            os.makedirs(os.path.dirname(roi_npz), exist_ok=True)
            np.savez_compressed(roi_npz, **roi, label_quality=np.float32(job["label_quality"]), style_id=np.int32(job["style_id"]))
        return ("ok", job["scan_id"])
    except Exception as e:
        return ("err", f"{job['scan_id']}: {e}")


def process_one_mri_only(job):
    """Build canonical (t1, cls33, walls) master+margin grid for MRI-only cohorts (Mindboggle-101, IXI)."""
    out_npz = job["out_npz"]
    if os.path.exists(out_npz):
        return ("skip", job["scan_id"])
    try:
        s_img = nib.as_closest_canonical(nib.load(job["seg_path"]))
        seg_arr = np.asarray(s_img.dataobj, dtype=np.int32)
        A_seg = s_img.affine.astype(np.float64)
        sp_seg = np.sqrt((A_seg[:3, :3] ** 2).sum(0))
        lo_w, hi_w = find_mri_ic_box(seg_arr, A_seg, sp_seg)
        lo_m, hi_m, sh_m = margin_box(lo_w, hi_w)

        cls_nat, w_nat = seg_to_33cls_and_walls(seg_arr, sp_seg)
        cls_m = sample_nearest_3d(cls_nat, A_seg, lo_m, hi_m, sh_m).astype(np.uint8)
        w0 = sample_linear_3d(w_nat[0], A_seg, lo_m, hi_m, sh_m, cval=0.0)
        w1 = sample_linear_3d(w_nat[1], A_seg, lo_m, hi_m, sh_m, cval=0.0)
        walls_m = np.round(np.clip(np.stack([w0, w1], axis=0), 0.0, 255.0)).astype(np.uint8)

        t1_img = nib.as_closest_canonical(nib.load(job["t1_path"]))
        t1_arr = np.asarray(t1_img.dataobj, dtype=np.float32)
        if t1_arr.ndim == 4:
            t1_arr = t1_arr[..., 0]
        t1_g = sample_linear_3d(t1_arr, t1_img.affine.astype(np.float64), lo_m, hi_m, sh_m, cval=0.0)
        t1_u8 = normalize_t1_u8(t1_g, brain_mask=(cls_m > 0))[None]

        os.makedirs(os.path.dirname(out_npz), exist_ok=True)
        np.savez_compressed(
            out_npz,
            t1=t1_u8,
            cls33=cls_m,
            walls=walls_m,
            lo_w=lo_w.astype(np.float32),
            hi_w=hi_w.astype(np.float32),
            label_quality=np.float32(job["label_quality"]),
        )
        return ("ok", job["scan_id"])
    except Exception as e:
        return ("err", f"{job['scan_id']}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs-json", required=True, help="JSON list of job dicts generated by orchestrator")
    ap.add_argument("--mode", choices=("paired", "mri_only"), required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    jobs = json.load(open(a.jobs_json))
    t0 = time.time()
    fn = process_one_paired if a.mode == "paired" else process_one_mri_only
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(fn, jobs, chunksize=2))
    ok = sum(1 for st, _ in res if st == "ok")
    sk = sum(1 for st, _ in res if st == "skip")
    errs = [msg for st, msg in res if st == "err"]
    print(f"DONE mode={a.mode} total={len(jobs)} ok={ok} skip={sk} err={len(errs)} in {time.time()-t0:.1f}s", flush=True)
    for e in errs[:10]:
        print("  ERR:", e, flush=True)


if __name__ == "__main__":
    main()
