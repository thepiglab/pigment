#!/usr/bin/env python3
"""Method C: Pure Non-ML Classical Multi-Atlas Diffeomorphic Registration + Joint Label Fusion (MALF-JLF).

100% pure classical neuroimaging (NumPy + SciPy, zero neural networks, zero ML):
  1. Atlas Library: pre-extracts 4 modality-invariant structural channels + solid-gyrus M1/S1 labels
     strictly from the 20 frozen dev subjects (+ L<->R mirrors = 40 sharp reference brains).
     (Strict Leave-One-Out on dev split excludes self + self-mirror; 129 test subjects are 100% blind.)
  2. Valid-FOV-Aware Pre-Selection & 12-DOF Hydrocephalus-Safe Affine Registration:
     - Masks out clipped FOV boundaries (anterior CTA crop / vertex cut) so global scale/pitch never distorts.
     - Weights skull/brain envelope strongly (2.2) and ventricles gently (0.35) in affine so enlarged
       hydrocephalic ventricles do not tilt the vertex motor cortex.
  3. Multi-Scale Symmetric Diffeomorphic Thirion Demons (6 mm -> 3 mm -> 1.5 mm upper vault):
     each individual sharp atlas locks sulcus-to-sulcus onto the patient's cortical folds.
  4. Joint Label Fusion (Wang et al., IEEE TPAMI 2013) + LNCC Local Patch Weighting:
     solves the voxelwise K x K local patch-error covariance system M(x) w = 1 inside the Rolandic
     corridor to de-correlate biased atlases while exponentially down-weighting 1-gyrus outliers.
  5. M1 vs S1 Competition + CTA-Safe Native Parenchyma Gate.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as G
import demons_m1 as D
import segment_m1 as S
from dev_anatomy_audit import DEV_SUBJECTS, load_teacher_consensus
from eval_classical import compute_cross_mod_dice, discover_subjects, summarize, surface_metrics
from test_pitch_and_build_template import TPL_ISO, TPL_LO, TPL_SHAPE, extract_canonical_channels


@dataclass
class MalfConfig:
    top_k: int = 12
    use_mirrors: bool = True
    # Demons registration params per atlas
    affine_iters_coarse: int = 14
    affine_iters_mid: int = 10
    iters_4x: int = 18
    iters_2x: int = 18
    iters_1x: int = 8
    sigma_fluid: float = 1.6
    sigma_diff_coarse: float = 1.8
    sigma_diff_fine: float = 0.95
    max_step_vox: float = 1.25
    alpha_reg: float = 1.8
    # Local Patch-Similarity & Joint Label Fusion (Wang et al. TPAMI 2013)
    fusion_mode: str = "hybrid"    # "lncc", "jlf", or "hybrid" (JLF covariance + LNCC sharpness)
    patch_sigma_vox: float = 2.2   # ~3.3 mm Gaussian sigma (~10 mm FWHM local patch)
    fusion_beta: float = 6.5       # sharpness of exponential LNCC weighting
    jlf_alpha: float = 0.15        # diagonal regularization on K x K covariance matrix
    # Final native-space extraction
    prob_thr: float = 0.37
    s1_margin: float = 0.0
    use_sulc_snap: bool = False    # optional Stage 4B 3D geodesic sulcal-barrier boundary snap
    csf_cut_rel_hu: float = -12.0


def _local_zscore(vol: np.ndarray, sigma: float) -> np.ndarray:
    """Locally zero-mean unit-std standardized volume (invariant to CTA vs NCCT local contrast!)."""
    mu = ndi.gaussian_filter(vol, sigma=sigma)
    d = vol - mu
    var = np.maximum(ndi.gaussian_filter(d * d, sigma=sigma), 1e-4)
    return (d / np.sqrt(var)).astype(np.float32)


def _local_ncc(a: np.ndarray, b: np.ndarray, sigma: float) -> np.ndarray:
    """Fast O(N) 3D Gaussian-weighted Local Normalized Cross-Correlation in [-1, 1]."""
    ma = ndi.gaussian_filter(a, sigma=sigma)
    mb = ndi.gaussian_filter(b, sigma=sigma)
    da = a - ma
    db = b - mb
    va = np.maximum(ndi.gaussian_filter(da * da, sigma=sigma), 1e-6)
    vb = np.maximum(ndi.gaussian_filter(db * db, sigma=sigma), 1e-6)
    cov = ndi.gaussian_filter(da * db, sigma=sigma)
    return np.clip(cov / np.sqrt(va * vb), -1.0, 1.0).astype(np.float32)


def _fuse_multi_atlas(
    pat_ch: np.ndarray,               # [4, X, Y, Z]
    warped_ch_list: List[np.ndarray], # K x [4, X, Y, Z]
    warped_lb_list: List[np.ndarray], # K x [4, X, Y, Z]
    cfg: MalfConfig,
) -> np.ndarray:
    """Fuse K warped atlas label volumes using LNCC, Joint Label Fusion (JLF), or Hybrid (JLF + LNCC).

    Operates strictly on the tight 3D Rolandic bounding box so K x K covariance inversion runs in < 0.15s!
    """
    K = len(warped_lb_list)
    full_shape = pat_ch.shape[1:]
    fused = np.zeros((4,) + full_shape, dtype=np.float32)

    # Tight 3D bounding box where any atlas predicts M1 or S1 (cuts voxel count ~6x!)
    union = np.zeros(full_shape, dtype=bool)
    for lb in warped_lb_list:
        union |= (lb[0] > 0.04) | (lb[1] > 0.04) | (lb[2] > 0.04) | (lb[3] > 0.04)
    if not union.any():
        return fused

    idxs = np.argwhere(union)
    pad = 6
    lo = np.maximum(idxs.min(axis=0) - pad, 0)
    hi = np.minimum(idxs.max(axis=0) + pad + 1, full_shape)
    sl = (slice(int(lo[0]), int(hi[0])), slice(int(lo[1]), int(hi[1])), slice(int(lo[2]), int(hi[2])))
    cshape = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
    sig = cfg.patch_sigma_vox

    p0 = pat_ch[0][sl]
    p1 = pat_ch[1][sl]
    p2 = pat_ch[2][sl]
    p3 = pat_ch[3][sl]

    # Precompute locally contrast-normalized patient cortical channels once
    pz1 = _local_zscore(p1, sig)
    pz3 = _local_zscore(p3, sig)

    # 1) Compute LNCC + structural similarity maps per atlas
    sim_stack = np.empty((K,) + cshape, dtype=np.float32)
    err_ch_list = []  # for JLF covariance: [K] arrays of shape [4, cx, cy, cz]

    for k in range(K):
        w0 = warped_ch_list[k][0][sl]
        w1 = warped_ch_list[k][1][sl]
        w2 = warped_ch_list[k][2][sl]
        w3 = warped_ch_list[k][3][sl]

        lncc_s = _local_ncc(p3, w3, sig)
        lncc_h = _local_ncc(p1, w1, sig)
        l2_sdf = ndi.gaussian_filter((p0 - w0) ** 2, sigma=sig)
        l2_vnt = ndi.gaussian_filter((p2 - w2) ** 2, sigma=sig)
        sim_stack[k] = 0.60 * lncc_s + 0.45 * lncc_h - 0.85 * l2_sdf - 0.65 * l2_vnt

        if cfg.fusion_mode in ("jlf", "hybrid"):
            wz1 = _local_zscore(w1, sig)
            wz3 = _local_zscore(w3, sig)
            # Signed multi-channel residual vector per voxel (contrast-invariant on cortex!)
            e_k = np.stack([
                0.70 * (p0 - w0),
                0.85 * (pz1 - wz1),
                0.65 * (p2 - w2),
                1.10 * (pz3 - wz3),
            ], axis=0).astype(np.float32)
            err_ch_list.append(e_k)

    # LNCC exponential weights
    sim_rel = sim_stack - sim_stack.max(axis=0, keepdims=True)
    w_lncc = np.exp(np.clip(cfg.fusion_beta * sim_rel, -20.0, 0.0)).astype(np.float32)
    w_lncc /= np.maximum(w_lncc.sum(axis=0, keepdims=True), 1e-6)

    if cfg.fusion_mode == "lncc":
        wts = w_lncc
    else:
        # 2) True Joint Label Fusion (Wang et al. TPAMI 2013):
        #    M_ij(x) = G_sig * <e_i(x), e_j(x)> + alpha * mean_diag(x) * delta_ij
        #    Solve strictly on active `union` voxels inside crop (~5.5x faster & 5.5x less RAM!).
        union_c = union[sl]
        act_idx = np.flatnonzero(union_c)
        n_act = int(act_idx.size)
        M = np.empty((n_act, K, K), dtype=np.float32)
        for i in range(K):
            ei = err_ch_list[i]
            for j in range(i, K):
                dot_ij = np.sum(ei * err_ch_list[j], axis=0)
                m_ij = ndi.gaussian_filter(dot_ij, sigma=sig).ravel()[act_idx]
                M[:, i, j] = m_ij
                if j != i:
                    M[:, j, i] = m_ij

        # Adaptive diagonal regularization proportional to local error scale
        diag_mean = np.maximum(np.trace(M, axis1=1, axis2=2) / float(K), 1e-4)
        reg = (cfg.jlf_alpha * diag_mean)[:, None]
        idx_k = np.arange(K)
        M[:, idx_k, idx_k] += reg

        # Solve M(x) w(x) = 1 for all active voxels in one vectorized LAPACK batch call (NumPy 1.x & 2.x safe!)
        rhs = np.ones((n_act, K, 1), dtype=np.float32)
        w_jlf_act = np.linalg.solve(M, rhs)[..., 0]
        del M
        # Project negative weights to 0 (non-negative convex combination) and normalize
        w_jlf_act = np.clip(w_jlf_act, 0.0, None)
        w_jlf_sum = np.maximum(w_jlf_act.sum(axis=1, keepdims=True), 1e-6)
        w_jlf_act /= w_jlf_sum

        w_jlf = np.zeros((K, int(np.prod(cshape))), dtype=np.float32)
        w_jlf[:, act_idx] = w_jlf_act.T
        w_jlf = w_jlf.reshape((K,) + cshape)

        if cfg.fusion_mode == "jlf":
            wts = w_jlf
        else:
            # Hybrid JLF + LNCC: geometric-mean / product combines JLF error de-correlation with
            # LNCC's sharp exponential suppression of 1-gyrus outliers!
            wts = np.sqrt(np.maximum(w_jlf, 1e-6) * np.maximum(w_lncc, 1e-6))
            wts /= np.maximum(wts.sum(axis=0, keepdims=True), 1e-6)

    # Fuse cropped labels and place back into full volume
    fused_crop = np.zeros((4,) + cshape, dtype=np.float32)
    for k in range(K):
        lb_c = warped_lb_list[k][(slice(None),) + sl]
        fused_crop += wts[k][None, :, :, :] * lb_c
    fused[(slice(None),) + sl] = fused_crop
    return fused


def _extract_dev_atlas_one(args):
    sub, base_dir, teacher_dir = args
    ncct = os.path.join(base_dir, f"isles24/train/raw_data/{sub}/ses-01/{sub}_ses-01_ncct.nii.gz")
    vol, aff, sp = G.load_ct_canonical(ncct)
    bf = G.build_brain_frame(vol, aff, sp)
    ch, pts_v = extract_canonical_channels(vol, aff, sp, bf)
    teachers = load_teacher_consensus(sub, teacher_dir, vol.shape, aff, solid=True)
    labs = np.zeros((4,) + TPL_SHAPE, dtype=np.float32)
    for ci, k in enumerate(("m1_l", "m1_r", "s1_l", "s1_r")):
        labs[ci] = ndi.map_coordinates(
            teachers[k].astype(np.float32), [pts_v[..., 0], pts_v[..., 1], pts_v[..., 2]],
            order=1, mode="constant", cval=0.0,
        )
    return sub, ch.astype(np.float16), np.clip(np.round(labs * 255.0), 0, 255).astype(np.uint8)


def build_atlas_library(base_dir: str, out_path: str, subs: List[str], workers: int = 8):
    """Pre-extract 4-channel structural + solid-gyrus label atlases strictly for the frozen dev subjects."""
    teacher_dir = os.path.join(base_dir, "m1_synthseg/isles24_mri")
    t0 = time.time()
    print(f"Building MALF classical atlas library from {len(subs)} dev subjects on {workers} CPUs...", flush=True)
    tasks = [(s, base_dir, teacher_dir) for s in subs]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        outs = list(ex.map(_extract_dev_atlas_one, tasks))

    sub_ids = np.array([o[0] for o in outs])
    channels = np.stack([o[1] for o in outs], axis=0)
    labels = np.stack([o[2] for o in outs], axis=0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        sub_ids=sub_ids,
        channels=channels,
        labels=labels,
        iso=np.float32(TPL_ISO),
        lo=TPL_LO.astype(np.float32),
    )
    print(f"Saved atlas library ({len(outs)} subjects) in {time.time() - t0:.1f}s -> {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)", flush=True)


def _apply_sulcal_snap(pat_ch: np.ndarray, fused: np.ndarray, blend: float = 0.35) -> np.ndarray:
    """Stage 4B: 3D geodesic sulcal-barrier boundary snap between M1 and S1/Frontal on 1.5 mm grid."""
    out = fused.copy()
    p_m1l, p_m1r, p_s1l, p_s1r = out[0], out[1], out[2], out[3]
    sulc_bar = np.maximum(pat_ch[3], np.clip((0.40 - pat_ch[1]) * 3.0, 0.0, 1.5)).astype(np.float32)
    node_cost = (1.0 + 22.0 * (sulc_bar ** 1.5)).astype(np.float32)
    ic_g = pat_ch[0] > -0.02
    for side_i, (pm, ps) in enumerate(((p_m1l, p_s1l), (p_m1r, p_s1r))):
        act = ic_g & ((pm >= 0.04) | (ps >= 0.08))
        s_m1 = act & (pm >= 0.55) & (pm > ps + 0.15) & (pat_ch[1] >= 0.35)
        s_ot = act & ((ps >= 0.35) | ((pm <= 0.08) & (pat_ch[1] >= 0.35))) & (~s_m1)
        if s_m1.sum() >= 20 and s_ot.sum() >= 20:
            mg = S._solve_geodesic_3d_competition(act, node_cost, s_m1, s_ot)
            p_geo = 1.0 / (1.0 + np.exp(-np.clip(mg * 0.45, -10.0, 10.0)))
            out[side_i] = ((1.0 - blend) * pm + blend * p_geo).astype(np.float32)
    return out


def _extract_native_seg(
    vol: np.ndarray,
    aff: np.ndarray,
    sp: np.ndarray,
    bf: G.BrainFrame,
    pat_ch: np.ndarray,
    fused: np.ndarray,
    cfg: MalfConfig,
    left_id: int = 3,
    right_id: int = 4,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Stage 5: Native-resolution upsampling + M1 vs S1 competition + CTA-safe parenchyma gate."""
    if cfg.use_sulc_snap:
        fused = _apply_sulcal_snap(pat_ch, fused)
    p_m1l, p_m1r, p_s1l, p_s1r = fused[0], fused[1], fused[2], fused[3]

    nx_v, ny_v, nz_v = vol.shape
    out = np.zeros((nx_v, ny_v, nz_v), dtype=np.uint8)
    Ainv = np.linalg.inv(aff)

    m1_any = (p_m1l >= 0.16) | (p_m1r >= 0.16)
    if not m1_any.any():
        return out, {"left_cm3": 0.0, "right_cm3": 0.0}
    idxs = np.argwhere(m1_any)
    b_lo = TPL_LO + (idxs.min(axis=0) - 3) * TPL_ISO
    b_hi = TPL_LO + (idxs.max(axis=0) + 4) * TPL_ISO
    corners_b = np.array([[x, y, z] for x in (b_lo[0], b_hi[0]) for y in (b_lo[1], b_hi[1]) for z in (b_lo[2], b_hi[2])])
    corners_v = bf.brain_to_world(corners_b) @ Ainv[:3, :3].T + Ainv[:3, 3]
    lo = np.clip(np.floor(corners_v.min(axis=0)).astype(int), 0, [nx_v - 1, ny_v - 1, nz_v - 1])
    hi = np.clip(np.ceil(corners_v.max(axis=0)).astype(int) + 1, lo + 1, [nx_v, ny_v, nz_v])
    cx, cy, cz = int(hi[0] - lo[0]), int(hi[1] - lo[1]), int(hi[2] - lo[2])

    raw_crop = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    rel_crop = raw_crop - bf.hu_par
    if bf.is_cta:
        ves_c = (rel_crop > max(40.0, 4.5 * bf.hu_mad)) & (raw_crop < 280.0)
        cl_c = np.where(ves_c, 0.0, np.clip(rel_crop, -45.0, 65.0)).astype(np.float32)
    else:
        ves_c = np.zeros_like(raw_crop, dtype=bool)
        cl_c = np.clip(rel_crop, -45.0, 65.0).astype(np.float32)
    sigs = tuple(0.75 / float(sp[a]) if sp[a] < 1.25 else 0.0 for a in range(3))
    sm_crop = ndi.gaussian_filter(cl_c, sigma=sigs)
    nat_tissue = (sm_crop >= cfg.csf_cut_rel_hu) & (sm_crop <= 42.0) & (raw_crop < 150.0) & (~ves_c)

    aff_crop = aff.copy()
    aff_crop[:3, 3] = aff[:3, 3] + aff[:3, 0] * lo[0] + aff[:3, 1] * lo[1] + aff[:3, 2] * lo[2]
    M_c2b = bf.R @ aff_crop[:3, :3]
    t_c2b = bf.R @ (aff_crop[:3, 3] - bf.origin_w)

    cand = np.flatnonzero(nat_tissue)
    vox_cm3 = float(sp[0] * sp[1] * sp[2]) / 1000.0
    if cand.size == 0:
        return out, {"left_cm3": 0.0, "right_cm3": 0.0}

    ci, cj, ck = np.unravel_index(cand, (cx, cy, cz))
    fx = (M_c2b[0, 0] * ci + M_c2b[0, 1] * cj + M_c2b[0, 2] * ck + t_c2b[0] - TPL_LO[0]) / TPL_ISO
    fy = (M_c2b[1, 0] * ci + M_c2b[1, 1] * cj + M_c2b[1, 2] * ck + t_c2b[1] - TPL_LO[1]) / TPL_ISO
    fz = (M_c2b[2, 0] * ci + M_c2b[2, 1] * cj + M_c2b[2, 2] * ck + t_c2b[2] - TPL_LO[2]) / TPL_ISO
    fcoords = [fx, fy, fz]

    in_ic = ndi.map_coordinates(pat_ch[0], fcoords, order=1, mode="constant", cval=-1.0) > -0.02
    ml_v = ndi.map_coordinates(p_m1l, fcoords, order=1, mode="constant", cval=0.0)
    mr_v = ndi.map_coordinates(p_m1r, fcoords, order=1, mode="constant", cval=0.0)
    sl_v = ndi.map_coordinates(p_s1l, fcoords, order=1, mode="constant", cval=0.0)
    sr_v = ndi.map_coordinates(p_s1r, fcoords, order=1, mode="constant", cval=0.0)

    l_ok = in_ic & (ml_v >= cfg.prob_thr) & (ml_v > sl_v + cfg.s1_margin) & (ml_v >= mr_v)
    r_ok = in_ic & (mr_v >= cfg.prob_thr) & (mr_v > sr_v + cfg.s1_margin) & (mr_v > ml_v)

    crop_lab = np.zeros(cx * cy * cz, dtype=np.uint8)
    crop_lab[cand[l_ok]] = 1
    crop_lab[cand[r_ok]] = 2
    crop_lab = crop_lab.reshape((cx, cy, cz))

    rad_cl = tuple(max(1, int(round(1.0 / float(sp[a])))) if sp[a] <= 1.2 else 0 for a in range(3))
    do_close = any(r > 0 for r in rad_cl)
    if do_close:
        zz_c, yy_c, xx_c = np.ogrid[-rad_cl[0]:rad_cl[0] + 1, -rad_cl[1]:rad_cl[1] + 1, -rad_cl[2]:rad_cl[2] + 1]
        st_cl = ((zz_c / max(rad_cl[0], 1)) ** 2 + (yy_c / max(rad_cl[1], 1)) ** 2 + (xx_c / max(rad_cl[2], 1)) ** 2) <= 1.05

    stats = {}
    for sid, oid, key in ((1, left_id, "left_cm3"), (2, right_id, "right_cm3")):
        m = crop_lab == sid
        if m.any():
            if do_close:
                m = ndi.binary_closing(m, structure=st_cl) & nat_tissue
            lab_cc, n_cc = ndi.label(m)
            if n_cc > 1:
                counts = np.bincount(lab_cc.ravel())
                counts[0] = 0
                mx = int(counts.max())
                m = np.isin(lab_cc, np.flatnonzero(counts >= max(1, int(0.10 * mx))))
            out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]][m] = oid
            stats[key] = round(float(m.sum()) * vox_cm3, 2)
        else:
            stats[key] = 0.0
    return out, stats


def _register_top_k_atlases(
    vol: np.ndarray,
    aff: np.ndarray,
    sp: np.ndarray,
    lib_subs: np.ndarray,
    lib_ch: np.ndarray,
    lib_lb: np.ndarray,
    cfg: MalfConfig,
    exclude_sub: Optional[str] = None,
):
    """Stages 1-3: BrainFrame + valid-FOV Top-K pre-selection + Affine + Diffeomorphic Demons."""
    t0 = time.time()
    bf = G.build_brain_frame(vol, aff, sp)
    pat_ch, _, in_fov = extract_canonical_channels(vol, aff, sp, bf, return_fov=True)
    t1 = time.time()

    pat_2x = D._downsample_4d(pat_ch, 2)
    fov_2x = in_fov[::2, ::2, ::2]
    roi_2x = (pat_2x[0] > -0.25) & fov_2x
    if roi_2x.sum() < 200:
        roi_2x = pat_2x[0] > -0.25
    w_sel = (1.8, 1.0, 0.9, 1.0)

    cands = []
    for idx in range(len(lib_subs)):
        if exclude_sub is not None and str(lib_subs[idx]) == exclude_sub:
            continue
        ch_a = lib_ch[idx].astype(np.float32)
        for mir in ((False, True) if cfg.use_mirrors else (False,)):
            ch_use = ch_a[:, ::-1, :, :] if mir else ch_a
            a_2x = D._downsample_4d(ch_use, 2)
            err = 0.0
            for c, wc in enumerate(w_sel):
                diff = pat_2x[c][roi_2x] - a_2x[c][roi_2x]
                err += wc * float(np.mean(diff * diff))
            cands.append((err, idx, mir))

    cands.sort(key=lambda x: x[0])
    selected = cands[: min(cfg.top_k, len(cands))]

    dcfg = D.DemonsConfig(
        affine_iters_coarse=cfg.affine_iters_coarse,
        affine_iters_mid=cfg.affine_iters_mid,
        iters_4x=cfg.iters_4x,
        iters_2x=cfg.iters_2x,
        iters_1x=cfg.iters_1x,
        sigma_fluid=cfg.sigma_fluid,
        sigma_diff_coarse=cfg.sigma_diff_coarse,
        sigma_diff_fine=cfg.sigma_diff_fine,
        max_step_vox=cfg.max_step_vox,
        alpha_reg=cfg.alpha_reg,
    )
    nx, ny, nz = TPL_SHAPE
    gx, gy, gz = np.meshgrid(
        np.arange(nx, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nz, dtype=np.float32),
        indexing="ij",
    )

    warped_ch_list = []
    warped_lb_list = []
    for _, idx, mir in selected:
        ch_a = lib_ch[idx].astype(np.float32)
        lb_a = lib_lb[idx].astype(np.float32) / 255.0
        if mir:
            ch_a = ch_a[:, ::-1, :, :].copy()
            lb_a = lb_a[[1, 0, 3, 2], ::-1, :, :].copy()

        M_aff, t_aff = D.fit_affine_3d(
            pat_ch, ch_a, weights=(2.2, 0.9, 0.35, 0.45),
            iters_coarse=dcfg.affine_iters_coarse, iters_mid=dcfg.affine_iters_mid,
            valid_fov=in_fov,
        )
        aff_coords = D._affine_coords(TPL_SHAPE, M_aff, t_aff)
        ch_aff = D._warp_channels(ch_a, aff_coords, order=1)

        disp = D.fit_demons_3d(pat_ch, ch_aff, dcfg, valid_fov=in_fov)
        d_coords = [gx + disp[0], gy + disp[1], gz + disp[2]]
        tot_coords = np.stack([
            ndi.map_coordinates(aff_coords[a], d_coords, order=1, mode="nearest") for a in range(3)
        ], axis=0)

        warped_ch_list.append(D._warp_channels(ch_a, tot_coords, order=1))
        warped_lb_list.append(D._warp_channels(lb_a, tot_coords, order=1))

    t2 = time.time()
    return bf, pat_ch, warped_ch_list, warped_lb_list, t1 - t0, t2 - t1


def segment_m1_malf(
    vol: np.ndarray,
    aff: np.ndarray,
    sp: np.ndarray,
    lib_subs: np.ndarray,
    lib_ch: np.ndarray,
    lib_lb: np.ndarray,
    cfg: Optional[MalfConfig] = None,
    exclude_sub: Optional[str] = None,
    left_id: int = 3,
    right_id: int = 4,
) -> Tuple[np.ndarray, G.BrainFrame, Dict[str, float]]:
    """Run full pure non-ML Classical Multi-Atlas Diffeomorphic Registration + Joint Label Fusion."""
    cfg = cfg or MalfConfig()
    t0 = time.time()
    bf, pat_ch, warped_ch_list, warped_lb_list, sec_prep, sec_reg = _register_top_k_atlases(
        vol, aff, sp, lib_subs, lib_ch, lib_lb, cfg, exclude_sub=exclude_sub,
    )
    t_f0 = time.time()
    fused = _fuse_multi_atlas(pat_ch, warped_ch_list, warped_lb_list, cfg)
    t_f1 = time.time()
    out, seg_stats = _extract_native_seg(vol, aff, sp, bf, pat_ch, fused, cfg, left_id=left_id, right_id=right_id)
    t_end = time.time()

    stats = dict(seg_stats)
    stats.update({
        "sec_total": round(t_end - t0, 3),
        "sec_prep": round(sec_prep, 3),
        "sec_reg": round(sec_reg, 3),
        "sec_fuse": round(t_f1 - t_f0, 3),
        "sec_post": round(t_end - t_f1, 3),
        "yaw_deg": round(bf.yaw_deg, 2),
        "roll_deg": round(bf.roll_deg, 2),
        "pitch_deg": round(bf.pitch_deg, 2),
        "is_cta": bool(bf.is_cta),
        "vertex_cut": bool(bf.vertex_cut),
    })
    return out, bf, stats


_LIB_SUBS = None
_LIB_CH = None
_LIB_LB = None


def _init_worker(lib_path: str):
    global _LIB_SUBS, _LIB_CH, _LIB_LB
    d = np.load(lib_path, allow_pickle=False)
    _LIB_SUBS = d["sub_ids"]
    _LIB_CH = d["channels"]
    _LIB_LB = d["labels"]


def _score_seg_vs_teacher(sub: str, mod: str, seg: np.ndarray, sp: np.ndarray, teachers: Dict[str, np.ndarray], stats: Dict[str, float]) -> Dict[str, object]:
    vox_cm3 = float(sp[0] * sp[1] * sp[2]) / 1000.0
    row = {"sub": sub, "mod": mod, "status": "ok", **stats}
    for side_id, key, m1_k, s1_k in ((3, "L", "m1_l", "s1_l"), (4, "R", "m1_r", "s1_r")):
        pm = seg == side_id
        gm = teachers[m1_k]
        s1 = teachers[s1_k]
        inter = int((pm & gm).sum())
        np_ = int(pm.sum())
        ng = int(gm.sum())
        dice = float(2.0 * inter / max(1, np_ + ng))
        in_s1 = float((pm & s1).sum() / max(1, np_))
        assd, hd95, cent = surface_metrics(pm, gm, sp)
        row[f"dice_{key}"] = round(dice, 4)
        row[f"in_s1_{key}"] = round(in_s1, 4)
        row[f"assd_{key}"] = round(assd, 2)
        row[f"hd95_{key}"] = round(hd95, 2)
        row[f"cent_{key}"] = round(cent, 2)
        row[f"cm3_{key}"] = round(np_ * vox_cm3, 2)
        row[f"t_cm3_{key}"] = round(ng * vox_cm3, 2)
    return row


def _save_qc_png(qc_dir: str, sub: str, mod: str, vol: np.ndarray, bf: G.BrainFrame, seg: np.ndarray, teachers: Dict[str, np.ndarray], row: Dict[str, object]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(qc_dir, exist_ok=True)
    zs = np.where((seg == 3) | (seg == 4))[2]
    z_picks = [int(np.percentile(zs, q)) for q in (25, 55, 82)] if zs.size > 0 else [vol.shape[2] // 2] * 3
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="black")
    for k, z in enumerate(z_picks):
        ax = axes[k]
        ax.imshow(np.rot90(vol[:, :, z]), cmap="gray", vmin=bf.hu_par - 35, vmax=bf.hu_par + 45)
        for m, col, ls in [
            (seg[:, :, z] == 3, "#ff4060", "-"), (seg[:, :, z] == 4, "#40a0ff", "-"),
            (teachers["m1_l"][:, :, z], "#ffffff", "--"), (teachers["m1_r"][:, :, z], "#ffffff", "--"),
            (teachers["s1_l"][:, :, z], "#ffe000", ":"), (teachers["s1_r"][:, :, z], "#ffe000", ":"),
        ]:
            rm = np.rot90(m)
            if rm.any():
                ax.contour(rm, levels=[0.5], colors=[col], linewidths=1.4 if ls == "-" else 0.9, linestyles=ls)
        ax.set_title(f"{sub}_{mod} z={z} | D={0.5*(row['dice_L']+row['dice_R']):.3f} S1={0.5*(row['in_s1_L']+row['in_s1_R'])*100:.1f}%", color="w", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(os.path.join(qc_dir, f"{sub}_{mod}.png"), dpi=105, facecolor="black")
    plt.close(fig)


def _eval_one_malf(args):
    sub, mod, ct_path, teacher_dir, cfg_dict, loo, save_qc_dir, save_seg_dir = args
    cfg = MalfConfig(**cfg_dict)
    try:
        vol, aff, sp = G.load_ct_canonical(ct_path)
        seg, bf, stats = segment_m1_malf(
            vol, aff, sp, _LIB_SUBS, _LIB_CH, _LIB_LB, cfg,
            exclude_sub=(sub if loo else None), left_id=3, right_id=4,
        )
        teachers = load_teacher_consensus(sub, teacher_dir, vol.shape, aff, solid=True)
        if teachers is None:
            return {"sub": sub, "mod": mod, "status": "no_teacher"}
        row = _score_seg_vs_teacher(sub, mod, seg, sp, teachers, stats)
        if save_qc_dir:
            _save_qc_png(save_qc_dir, sub, mod, vol, bf, seg, teachers, row)
        if save_seg_dir:
            os.makedirs(save_seg_dir, exist_ok=True)
            nib.save(nib.Nifti1Image(seg, aff), os.path.join(save_seg_dir, f"{sub}_{mod}_seg.nii.gz"))
        return row
    except Exception as e:
        return {"sub": sub, "mod": mod, "status": f"err: {e}"}


# Fast 1-pass multi-arm dev ablation (registers K=16 ONCE, evaluates 11 fusion/K/thr/snap variants!)
ABLATION_ARMS = [
    ("k12_lncc_b65_t37", 12, "lncc", 6.5, 0.37, False),
    ("k12_jlf_t37",      12, "jlf",  6.5, 0.37, False),
    ("k12_hyb_b65_t37",  12, "hybrid", 6.5, 0.37, False),
    ("k16_lncc_b75_t37", 16, "lncc", 7.5, 0.37, False),
    ("k16_jlf_t37",      16, "jlf",  7.5, 0.37, False),
    ("k16_hyb_b75_t37",  16, "hybrid", 7.5, 0.37, False),
    ("k16_hyb_b75_t34",  16, "hybrid", 7.5, 0.34, False),
    ("k16_hyb_b75_t40",  16, "hybrid", 7.5, 0.40, False),
    ("k16_hyb_b75_t43",  16, "hybrid", 7.5, 0.43, False),
    ("k16_hyb_b75_t37_snap", 16, "hybrid", 7.5, 0.37, True),
    ("k16_lncc_b75_t37_snap", 16, "lncc", 7.5, 0.37, True),
]


def _eval_one_ablation(args):
    sub, mod, ct_path, teacher_dir, save_qc_dir = args
    try:
        t0 = time.time()
        vol, aff, sp = G.load_ct_canonical(ct_path)
        teachers = load_teacher_consensus(sub, teacher_dir, vol.shape, aff, solid=True)
        if teachers is None:
            return {"sub": sub, "mod": mod, "status": "no_teacher"}

        reg_cfg = MalfConfig(top_k=16)
        bf, pat_ch, w_ch_16, w_lb_16, sec_prep, sec_reg = _register_top_k_atlases(
            vol, aff, sp, _LIB_SUBS, _LIB_CH, _LIB_LB, reg_cfg, exclude_sub=sub,
        )
        fused_cache = {}
        rows_by_arm = {}
        for arm_name, k_use, mode, beta, thr, snap in ABLATION_ARMS:
            fkey = (k_use, mode, beta)
            if fkey not in fused_cache:
                fcfg = MalfConfig(top_k=k_use, fusion_mode=mode, fusion_beta=beta)
                fused_cache[fkey] = _fuse_multi_atlas(pat_ch, w_ch_16[:k_use], w_lb_16[:k_use], fcfg)
            ecfg = MalfConfig(top_k=k_use, fusion_mode=mode, fusion_beta=beta, prob_thr=thr, use_sulc_snap=snap)
            seg, seg_stats = _extract_native_seg(vol, aff, sp, bf, pat_ch, fused_cache[fkey], ecfg)
            stats = {
                **seg_stats,
                "sec_total": round(time.time() - t0, 2),
                "sec_reg": round(sec_reg, 2),
                "vertex_cut": bool(bf.vertex_cut),
                "is_cta": bool(bf.is_cta),
            }
            row = _score_seg_vs_teacher(sub, mod, seg, sp, teachers, stats)
            rows_by_arm[arm_name] = row
            if save_qc_dir and arm_name == "k16_hyb_b75_t37":
                _save_qc_png(save_qc_dir, sub, mod, vol, bf, seg, teachers, row)
        return {"sub": sub, "mod": mod, "status": "ok", "arms": rows_by_arm}
    except Exception as e:
        return {"sub": sub, "mod": mod, "status": f"err: {e}"}


def main():
    ap = argparse.ArgumentParser(description="Pure non-ML Classical MALF-JLF-Demons M1 segmenter")
    ap.add_argument("--build-atlas-lib", action="store_true")
    ap.add_argument("--data-dir", default=os.environ.get("PIGMENT_DATA_DIR", "data"))
    ap.add_argument("--atlas-lib", default="data/m1_classical/atlas_lib_dev20.npz")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--tag", default="malf_jlf_dev")
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--fusion", choices=["lncc", "jlf", "hybrid"], default="hybrid")
    ap.add_argument("--beta", type=float, default=6.5)
    ap.add_argument("--prob-thr", type=float, default=0.37)
    ap.add_argument("--sulc-snap", action="store_true")
    ap.add_argument("--ablation-sweep", action="store_true", help="Dev-only 1-pass sweep across 11 fusion/K/thr/snap arms")
    ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--save-qc", action="store_true")
    ap.add_argument("--cross-mod", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    base = args.data_dir
    n_workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))

    if args.build_atlas_lib:
        build_atlas_library(base, args.atlas_lib, DEV_SUBJECTS, workers=n_workers)
        return

    teacher_dir = os.path.join(base, "m1_synthseg/isles24_mri")
    out_dir = os.path.join(base, "m1_classical", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    qc_dir = os.path.join(out_dir, "qc") if args.save_qc else None

    if args.ablation_sweep:
        assert args.split == "dev", "--ablation-sweep is strictly dev-only!"
        subs = discover_subjects(base, "dev")
        qc_subs = {"sub-stroke0001", "sub-stroke0003", "sub-stroke0004", "sub-stroke0011",
                   "sub-stroke0012", "sub-stroke0016", "sub-stroke0188", "sub-stroke0189"} if args.save_qc else set()
        tasks = []
        for sub in subs:
            ncct = os.path.join(base, f"isles24/train/raw_data/{sub}/ses-01/{sub}_ses-01_ncct.nii.gz")
            cta = os.path.join(base, f"isles24/train/derivatives/{sub}/ses-01/{sub}_ses-01_space-ncct_cta.nii.gz")
            q = qc_dir if sub in qc_subs else None
            if os.path.exists(ncct):
                tasks.append((sub, "ncct", ncct, teacher_dir, q))
            if os.path.exists(cta):
                tasks.append((sub, "cta", cta, teacher_dir, q))
        t0 = time.time()
        print(f"[{args.tag}] Running 1-pass 11-arm MALF-JLF-Demons v2 LOO Dev Ablation on {len(tasks)} scans ({n_workers} CPUs)...", flush=True)
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks)), initializer=_init_worker, initargs=(args.atlas_lib,)) as ex:
            outs = list(ex.map(_eval_one_ablation, tasks))
        errs = [o for o in outs if o.get("status") != "ok"]
        if errs:
            print(f"WARNING: {len(errs)}/{len(outs)} scans returned non-ok:", errs[:5], flush=True)
        all_summaries = {}
        print(f"\n=== ABLATION SWEEP RESULTS ({time.time()-t0:.1f}s) ===", flush=True)
        print(f"{'ARM':24s} | {'ALL_mn':>6s} {'ALL_md':>6s} {'p10':>5s} {'min':>5s} | {'NCCT':>6s} {'CTA':>6s} | {'ASSD':>5s} {'HD95':>5s} {'cent':>5s} {'S1%':>5s} {'cm3':>5s}", flush=True)
        arm_rows_map = {}
        for arm_name, *_ in ABLATION_ARMS:
            arows = [o["arms"][arm_name] for o in outs if o.get("status") == "ok"]
            if not arows:
                continue
            arm_rows_map[arm_name] = arows
            sm = summarize(arows)
            all_summaries[arm_name] = sm
            a, n, c = sm["all"], sm["ncct"], sm["cta"]
            print(f"{arm_name:24s} | {a['dice_mean']:.4f} {a['dice_median']:.4f} {a['dice_p10']:.3f} {a['dice_min']:.3f} | "
                  f"{n['dice_mean']:.4f} {c['dice_mean']:.4f} | {a['assd_mm']:5.2f} {a['hd95_mm']:5.2f} {a['cent_mm']:5.2f} {a['in_s1']*100:5.1f} {a['cm3']:5.1f}", flush=True)
        if not all_summaries:
            raise RuntimeError("No valid ablation rows produced!")
        best_arm = max(all_summaries.keys(), key=lambda k: all_summaries[k]["all"]["dice_mean"])
        print(f"\nBEST ARM: {best_arm} -> ALL mean={all_summaries[best_arm]['all']['dice_mean']:.4f} med={all_summaries[best_arm]['all']['dice_median']:.4f}", flush=True)
        ok = sorted(arm_rows_map[best_arm], key=lambda r: min(r["dice_L"], r["dice_R"]))
        print("  WORST 8 SCANS ON BEST ARM:")
        for r in ok[:8]:
            print(f"    {r['sub']} {r['mod']:4s} | D_L={r['dice_L']:.3f} D_R={r['dice_R']:.3f} | S1={r['in_s1_L']:.2f}/{r['in_s1_R']:.2f} | "
                  f"cm3={r['cm3_L']:.1f}/{r['cm3_R']:.1f} (t={r['t_cm3_L']:.1f}/{r['t_cm3_R']:.1f}) | cut={r['vertex_cut']}")
        with open(os.path.join(out_dir, "ablation.json"), "w") as f:
            json.dump({"summaries": all_summaries, "best_arm": best_arm, "rows_by_arm": arm_rows_map}, f, indent=2)
        return

    seg_dir = os.path.join(out_dir, f"segs_s{args.shard}" if args.shard >= 0 else "segs") if args.cross_mod else None
    cfg = MalfConfig(top_k=args.top_k, fusion_mode=args.fusion, fusion_beta=args.beta, prob_thr=args.prob_thr, use_sulc_snap=args.sulc_snap)
    cfg_dict = asdict(cfg)

    subs = discover_subjects(base, args.split)
    if args.shard >= 0:
        subs = subs[args.shard::args.n_shards]

    loo = (args.split == "dev")
    qc_subs = set(subs[:8]) if args.save_qc else set()
    tasks = []
    for sub in subs:
        ncct = os.path.join(base, f"isles24/train/raw_data/{sub}/ses-01/{sub}_ses-01_ncct.nii.gz")
        cta = os.path.join(base, f"isles24/train/derivatives/{sub}/ses-01/{sub}_ses-01_space-ncct_cta.nii.gz")
        q = qc_dir if sub in qc_subs else None
        if os.path.exists(ncct):
            tasks.append((sub, "ncct", ncct, teacher_dir, cfg_dict, loo, q, seg_dir))
        if os.path.exists(cta):
            tasks.append((sub, "cta", cta, teacher_dir, cfg_dict, loo, q, seg_dir))

    t0 = time.time()
    print(f"[{args.tag}] Running Classical MALF-JLF-Demons (K={cfg.top_k}, mode={cfg.fusion_mode}, beta={cfg.fusion_beta}, thr={cfg.prob_thr}, LOO={loo}) on {len(tasks)} scans using {n_workers} CPUs...", flush=True)
    with ProcessPoolExecutor(max_workers=min(n_workers, max(1, len(tasks))), initializer=_init_worker, initargs=(args.atlas_lib,)) as ex:
        rows = list(ex.map(_eval_one_malf, tasks))

    summary = summarize(rows)
    cm_vals = []
    if seg_dir:
        cm_stats, cm_vals = compute_cross_mod_dice(seg_dir, subs, return_vals=True)
        summary["cross_mod"] = cm_stats
        for fn in os.listdir(seg_dir):
            os.remove(os.path.join(seg_dir, fn))
        os.rmdir(seg_dir)

    res = {"tag": args.tag, "split": args.split, "shard": args.shard, "cfg": cfg_dict, "summary": summary, "cross_mod_vals": cm_vals, "rows": rows}
    fname = f"eval_shard_{args.shard}.json" if args.shard >= 0 else "eval.json"
    out_json = os.path.join(out_dir, fname)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)

    print(f"[{args.tag}] Done in {time.time() - t0:.1f}s -> {out_json}", flush=True)
    for k, v in summary.items():
        print(f"  {k:10s}: {v}", flush=True)

    ok = [r for r in rows if r.get("status") == "ok"]
    ok.sort(key=lambda r: min(r["dice_L"], r["dice_R"]))
    print("  WORST 8 SCANS:")
    for r in ok[:8]:
        print(f"    {r['sub']} {r['mod']:4s} | D_L={r['dice_L']:.3f} D_R={r['dice_R']:.3f} | S1={r['in_s1_L']:.2f}/{r['in_s1_R']:.2f} | "
              f"cm3={r['cm3_L']:.1f}/{r['cm3_R']:.1f} (t={r['t_cm3_L']:.1f}/{r['t_cm3_R']:.1f}) | "
              f"sec={r['sec_total']:.2f}s cut={r['vertex_cut']}")


if __name__ == "__main__":
    main()
