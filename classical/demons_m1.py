#!/usr/bin/env python3
"""Method B: Pure Non-ML Classical Multi-Channel Diffeomorphic Demons M1 Segmenter.

Zero neural networks, zero learned weights, 100% NumPy + SciPy, CPU-only:
  Stage 1: 3-axis anatomical BrainFrame (yaw + roll + bone-defined whole-cavity PCA pitch)
           -> 4 modality-invariant structural channels on a 1.5 mm grid:
              [0] Intracranial cavity Signed Distance Field (NCCT == CTA)
              [1] CTA-vessel-masked normalized brain parenchyma HU
              [2] Deep lateral ventricle CSF probability
              [3] 3D local black-tophat cortical sulcal trenches + CTA pial vessels
  Stage 2: Multi-scale 12-DOF Gauss-Newton affine registration to a single canonical symmetric
           anatomical brain template (built strictly from the 20 frozen dev subjects).
  Stage 3: Multi-scale Symmetric Diffeomorphic Thirion Demons (6 mm -> 3 mm -> 1.5 mm) aligning
           skull, ventricles, atrophy, and 3D cortical sulci without folding.
  Stage 4: Warp canonical M1/S1 priors -> optional 3D sulcal-barrier geodesic sharpening ->
           native-resolution CTA-safe cortical parenchyma gating.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as G
import segment_m1 as S
from dev_anatomy_audit import DEV_SUBJECTS, load_teacher_consensus
from eval_classical import compute_cross_mod_dice, discover_subjects, summarize, surface_metrics
from test_pitch_and_build_template import TPL_ISO, TPL_LO, TPL_SHAPE, extract_canonical_channels


@dataclass
class DemonsConfig:
    # Affine registration
    affine_iters_coarse: int = 18
    affine_iters_mid: int = 14
    # Multi-scale Symmetric Diffeomorphic Demons
    use_demons: bool = True
    iters_4x: int = 24
    iters_2x: int = 20
    iters_1x: int = 12
    sigma_fluid: float = 1.6
    sigma_diff_coarse: float = 1.8
    sigma_diff_fine: float = 1.15
    max_step_vox: float = 1.25
    alpha_reg: float = 1.8
    # Label extraction & refinement
    prob_thr: float = 0.34
    s1_margin: float = 0.0        # require p_m1 > p_s1 + s1_margin
    use_sulc_snap: bool = False   # optional 3D geodesic sulcal-barrier boundary snap
    csf_cut_rel_hu: float = -11.5
    csf_ribbon_mm: float = 0.0    # optional 3D cortical wall thickness cap


def _downsample_4d(arr: np.ndarray, factor: int) -> np.ndarray:
    """Anti-aliased box/Gaussian downsample of [C, X, Y, Z] by integer factor."""
    if factor <= 1:
        return arr.astype(np.float32, copy=False)
    sm = np.stack([ndi.gaussian_filter(arr[c], sigma=0.55 * factor) for c in range(arr.shape[0])], axis=0)
    return sm[:, ::factor, ::factor, ::factor].astype(np.float32)


def _warp_channels(vol_c: np.ndarray, coords: np.ndarray, order: int = 1) -> np.ndarray:
    """Warp [C, X, Y, Z] at sample coordinates coords [3, X, Y, Z]."""
    out = np.empty((vol_c.shape[0],) + coords.shape[1:], dtype=np.float32)
    for c in range(vol_c.shape[0]):
        out[c] = ndi.map_coordinates(vol_c[c], coords, order=order, mode="nearest")
    return out


def _affine_coords(shape: Tuple[int, int, int], M: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Generate sampling grid y = M @ (x - c) + c + t -> [3, X, Y, Z]."""
    nx, ny, nz = shape
    c = np.array([(nx - 1) * 0.5, (ny - 1) * 0.5, (nz - 1) * 0.5], dtype=np.float64)
    gx = np.arange(nx, dtype=np.float64) - c[0]
    gy = np.arange(ny, dtype=np.float64) - c[1]
    gz = np.arange(nz, dtype=np.float64) - c[2]
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    out = np.empty((3, nx, ny, nz), dtype=np.float32)
    for a in range(3):
        out[a] = (M[a, 0] * X + M[a, 1] * Y + M[a, 2] * Z + c[a] + t[a]).astype(np.float32)
    return out


def fit_affine_3d(
    fixed: np.ndarray,     # [C, X, Y, Z] patient
    moving: np.ndarray,    # [C, X, Y, Z] template
    weights: Tuple[float, ...],
    iters_coarse: int = 18,
    iters_mid: int = 14,
    valid_fov: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Multi-scale 12-DOF Gauss-Newton affine registration mapping patient coords -> template coords.

    Respects `valid_fov` so anterior-clipped CTAs (e.g. 0012_cta) or vertex-cut scans never
    distort global scale/pitch!
    """
    M = np.eye(3, dtype=np.float64)
    t_full = np.zeros(3, dtype=np.float64)

    for factor, n_it in ((4, iters_coarse), (2, iters_mid)):
        F = _downsample_4d(fixed, factor)
        T = _downsample_4d(moving, factor)
        _, nx, ny, nz = F.shape
        c_loc = np.array([(nx - 1) * 0.5, (ny - 1) * 0.5, (nz - 1) * 0.5], dtype=np.float64)
        t_loc = t_full / float(factor)

        gx = np.arange(nx, dtype=np.float64) - c_loc[0]
        gy = np.arange(ny, dtype=np.float64) - c_loc[1]
        gz = np.arange(nz, dtype=np.float64) - c_loc[2]
        X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
        roi = (np.abs(F[0]) < 0.96) | (F[1] > 0.05)
        if valid_fov is not None:
            fov_ds = valid_fov[::factor, ::factor, ::factor]
            # Erode 1 voxel at coarse level so clipped FOV edges never bias sdf_ic
            fov_ds = ndi.binary_erosion(fov_ds, iterations=1) if fov_ds.sum() > 800 else fov_ds
            roi = roi & fov_ds
        xr, yr, zr = X[roi], Y[roi], Z[roi]
        n_roi = xr.size
        if n_roi < 300:
            continue

        # Precompute template gradients on this level
        gT = np.stack([np.stack(np.gradient(T[c]), axis=0) for c in range(T.shape[0])], axis=0)  # [C, 3, X, Y, Z]
        w_arr = np.array(weights, dtype=np.float64)

        def eval_loss(Mm, tt):
            pts0 = Mm[0, 0] * xr + Mm[0, 1] * yr + Mm[0, 2] * zr + c_loc[0] + tt[0]
            pts1 = Mm[1, 0] * xr + Mm[1, 1] * yr + Mm[1, 2] * zr + c_loc[1] + tt[1]
            pts2 = Mm[2, 0] * xr + Mm[2, 1] * yr + Mm[2, 2] * zr + c_loc[2] + tt[2]
            loss = 0.0
            for ci in range(T.shape[0]):
                if w_arr[ci] <= 0.0:
                    continue
                tv = ndi.map_coordinates(T[ci], [pts0, pts1, pts2], order=1, mode="nearest")
                diff = F[ci][roi] - tv
                loss += w_arr[ci] * float(np.mean(diff * diff))
            return loss

        cur_loss = eval_loss(M, t_loc)
        damp = 1e-2

        for _ in range(n_it):
            pts0 = M[0, 0] * xr + M[0, 1] * yr + M[0, 2] * zr + c_loc[0] + t_loc[0]
            pts1 = M[1, 0] * xr + M[1, 1] * yr + M[1, 2] * zr + c_loc[1] + t_loc[1]
            pts2 = M[2, 0] * xr + M[2, 1] * yr + M[2, 2] * zr + c_loc[2] + t_loc[2]
            pts = [pts0, pts1, pts2]

            H = np.zeros((12, 12), dtype=np.float64)
            b = np.zeros(12, dtype=np.float64)

            # Build normal equations H dp = b over all weighted channels
            # Params order: [dM00,dM01,dM02,dt0, dM10,dM11,dM12,dt1, dM20,dM21,dM22,dt2]
            J = np.empty((n_roi, 12), dtype=np.float64)
            for ci in range(T.shape[0]):
                wc = w_arr[ci]
                if wc <= 0.0:
                    continue
                tv = ndi.map_coordinates(T[ci], pts, order=1, mode="nearest")
                res = (F[ci][roi] - tv).astype(np.float64)
                gx_t = ndi.map_coordinates(gT[ci, 0], pts, order=1, mode="nearest")
                gy_t = ndi.map_coordinates(gT[ci, 1], pts, order=1, mode="nearest")
                gz_t = ndi.map_coordinates(gT[ci, 2], pts, order=1, mode="nearest")

                J[:, 0] = gx_t * xr; J[:, 1] = gx_t * yr; J[:, 2] = gx_t * zr; J[:, 3] = gx_t
                J[:, 4] = gy_t * xr; J[:, 5] = gy_t * yr; J[:, 6] = gy_t * zr; J[:, 7] = gy_t
                J[:, 8] = gz_t * xr; J[:, 9] = gz_t * yr; J[:, 10] = gz_t * zr; J[:, 11] = gz_t

                H += (wc / n_roi) * (J.T @ J)
                b += (wc / n_roi) * (J.T @ res)

            # Levenberg-Marquardt damping
            H_d = H + damp * (np.diag(np.diag(H)) + 1e-4 * np.eye(12))
            try:
                dp = np.linalg.solve(H_d, b)
            except np.linalg.LinAlgError:
                break

            dM = np.array([
                [dp[0], dp[1], dp[2]],
                [dp[4], dp[5], dp[6]],
                [dp[8], dp[9], dp[10]],
            ], dtype=np.float64)
            dt = np.array([dp[3], dp[7], dp[11]], dtype=np.float64)

            # Backtracking line search
            accepted = False
            for step in (1.0, 0.5, 0.25):
                M_try = M + step * dM
                t_try = t_loc + step * dt
                # Keep determinant physiological (no reflection or extreme scaling)
                det = float(np.linalg.det(M_try))
                if not (0.55 <= det <= 1.75):
                    continue
                l_try = eval_loss(M_try, t_try)
                if l_try < cur_loss - 1e-7:
                    M, t_loc, cur_loss = M_try, t_try, l_try
                    damp = max(1e-4, damp * 0.5)
                    accepted = True
                    break
            if not accepted:
                damp = min(10.0, damp * 4.0)
                if damp >= 9.9:
                    break

        t_full = t_loc * float(factor)

    return M, t_full


def _compose_disp(d_base: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Compose displacement fields: d_out(x) = d_base(x + u(x)) + u(x), shape [3, X, Y, Z]."""
    _, nx, ny, nz = d_base.shape
    gx, gy, gz = np.meshgrid(
        np.arange(nx, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nz, dtype=np.float32),
        indexing="ij",
    )
    coords = [gx + u[0], gy + u[1], gz + u[2]]
    out = np.empty_like(d_base)
    for a in range(3):
        out[a] = ndi.map_coordinates(d_base[a], coords, order=1, mode="nearest") + u[a]
    return out


def _exp_field(v: np.ndarray, n_sq: int = 3) -> np.ndarray:
    """Scaling-and-squaring exponential map exp(v) for diffeomorphic Demons updates."""
    u = (v / float(2 ** n_sq)).astype(np.float32)
    for _ in range(n_sq):
        u = _compose_disp(u, u)
    return u


def _upsample_disp(disp: np.ndarray, target_shape: Tuple[int, int, int]) -> np.ndarray:
    """Zoom displacement field [3, X, Y, Z] to target_shape, scaling vector magnitudes accordingly."""
    src_shape = disp.shape[1:]
    zooms = [target_shape[a] / float(src_shape[a]) for a in range(3)]
    out = np.empty((3,) + target_shape, dtype=np.float32)
    for a in range(3):
        out[a] = ndi.zoom(disp[a], zooms, order=1) * np.float32(zooms[a])
    return out


def fit_demons_3d(
    fixed: np.ndarray,       # [C, X, Y, Z] patient
    moving_aff: np.ndarray,  # [C, X, Y, Z] affine-warped template
    cfg: DemonsConfig,
    valid_fov: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Multi-scale Symmetric Diffeomorphic Thirion Demons (4x -> 2x -> 1x upper-vault crop).

    Respects `valid_fov` (zeros forces outside scanner FOV) and puts strong sulcal weight at 1.5 mm.
    """
    levels_coarse = [
        (4, cfg.iters_4x, (1.6, 1.0, 0.75, 0.40), cfg.sigma_fluid, cfg.sigma_diff_coarse, 2),
        (2, cfg.iters_2x, (1.1, 1.0, 0.85, 1.35), cfg.sigma_fluid, cfg.sigma_diff_coarse * 0.85, 1),
    ]

    disp = None
    alpha2 = float(cfg.alpha_reg ** 2)

    def _run_level(F_loc, M0_loc, disp_loc, n_it, ch_w, sig_fl, sig_df, n_sq, fov_loc=None):
        n_c, nx, ny, nz = F_loc.shape
        gx, gy, gz = np.meshgrid(
            np.arange(nx, dtype=np.float32),
            np.arange(ny, dtype=np.float32),
            np.arange(nz, dtype=np.float32),
            indexing="ij",
        )
        gF = np.stack([np.stack(np.gradient(F_loc[c]), axis=0) for c in range(n_c)], axis=0).astype(np.float32)
        fov_f = fov_loc.astype(np.float32) if fov_loc is not None else None
        for _ in range(n_it):
            coords = np.stack([gx + disp_loc[0], gy + disp_loc[1], gz + disp_loc[2]], axis=0)
            M = _warp_channels(M0_loc, coords, order=1)

            num = np.zeros((3, nx, ny, nz), dtype=np.float32)
            den = np.full((nx, ny, nz), 1e-4, dtype=np.float32)
            for c in range(n_c):
                wc = np.float32(ch_w[c])
                if wc <= 0.0:
                    continue
                diff = F_loc[c] - M[c]
                gMx, gMy, gMz = np.gradient(M[c])
                gx_s = np.float32(0.5) * (gF[c, 0] + gMx)
                gy_s = np.float32(0.5) * (gF[c, 1] + gMy)
                gz_s = np.float32(0.5) * (gF[c, 2] + gMz)
                num[0] += wc * diff * gx_s
                num[1] += wc * diff * gy_s
                num[2] += wc * diff * gz_s
                den += wc * (gx_s * gx_s + gy_s * gy_s + gz_s * gz_s + np.float32(alpha2) * diff * diff)

            u = num / den[None, :, :, :]
            if fov_f is not None:
                u *= fov_f[None, :, :, :]
            mag = np.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) + np.float32(1e-6)
            scale = np.minimum(np.float32(1.0), np.float32(cfg.max_step_vox) / mag)
            u *= scale[None, :, :, :]
            for a in range(3):
                u[a] = ndi.gaussian_filter(u[a], sigma=sig_fl)
            eu = _exp_field(u, n_sq=n_sq) if n_sq > 0 else u
            disp_loc = _compose_disp(disp_loc, eu)
            for a in range(3):
                disp_loc[a] = ndi.gaussian_filter(disp_loc[a], sigma=sig_df)
        return disp_loc

    for factor, n_it, ch_w, sig_fl, sig_df, n_sq in levels_coarse:
        F = _downsample_4d(fixed, factor)
        M0 = _downsample_4d(moving_aff, factor)
        fov_ds = valid_fov[::factor, ::factor, ::factor] if valid_fov is not None else None
        _, nx, ny, nz = F.shape
        if disp is None:
            disp = np.zeros((3, nx, ny, nz), dtype=np.float32)
        else:
            disp = _upsample_disp(disp, (nx, ny, nz))
        if n_it > 0:
            disp = _run_level(F, M0, disp, n_it, ch_w, sig_fl, sig_df, n_sq, fov_ds)

    full_shape = fixed.shape[1:]
    disp = _upsample_disp(disp, full_shape)

    if cfg.iters_1x > 0:
        z0 = max(0, full_shape[2] - 56)
        x0, x1 = 4, full_shape[0] - 4
        y0, y1 = 10, full_shape[1] - 8
        sl_c = (slice(None), slice(x0, x1), slice(y0, y1), slice(z0, full_shape[2]))
        fov_sub = valid_fov[x0:x1, y0:y1, z0:full_shape[2]] if valid_fov is not None else None
        F_sub = fixed[sl_c]
        M0_sub = moving_aff[sl_c]
        d_sub = disp[sl_c].copy()
        d_sub = _run_level(
            F_sub, M0_sub, d_sub, cfg.iters_1x,
            (0.5, 1.1, 0.45, 2.4), cfg.sigma_fluid * 0.85, cfg.sigma_diff_fine, 1, fov_sub,
        )
        disp[sl_c] = d_sub

    return disp


def segment_m1_demons(
    vol: np.ndarray,
    aff: np.ndarray,
    sp: np.ndarray,
    tpl_channels: np.ndarray,
    tpl_labels: np.ndarray,
    cfg: Optional[DemonsConfig] = None,
    left_id: int = 3,
    right_id: int = 4,
) -> Tuple[np.ndarray, G.BrainFrame, Dict[str, float]]:
    """Run full pure non-ML 4-stage Classical Diffeomorphic Demons M1 segmentation."""
    cfg = cfg or DemonsConfig()
    t0 = time.time()

    # Stage 1: 3-axis anatomical BrainFrame + 4 modality-invariant structural channels
    bf = G.build_brain_frame(vol, aff, sp)
    t1 = time.time()
    pat_ch, _, in_fov = extract_canonical_channels(vol, aff, sp, bf, return_fov=True)
    t2 = time.time()

    # Stage 2: Multi-scale 12-DOF Gauss-Newton affine registration (template -> patient)
    M_aff, t_aff = fit_affine_3d(
        pat_ch, tpl_channels,
        weights=(2.2, 0.9, 0.35, 0.45),
        iters_coarse=cfg.affine_iters_coarse,
        iters_mid=cfg.affine_iters_mid,
        valid_fov=in_fov,
    )
    aff_coords = _affine_coords(TPL_SHAPE, M_aff, t_aff)
    tpl_ch_aff = _warp_channels(tpl_channels, aff_coords, order=1)
    t3 = time.time()

    # Stage 3: Multi-scale Symmetric Diffeomorphic Demons
    if cfg.use_demons:
        disp = fit_demons_3d(pat_ch, tpl_ch_aff, cfg, valid_fov=in_fov)
        # Compose total sampling coordinates into original template grid: aff_coords(x + disp(x))
        nx, ny, nz = TPL_SHAPE
        gx, gy, gz = np.meshgrid(
            np.arange(nx, dtype=np.float32),
            np.arange(ny, dtype=np.float32),
            np.arange(nz, dtype=np.float32),
            indexing="ij",
        )
        d_coords = [gx + disp[0], gy + disp[1], gz + disp[2]]
        tot_coords = np.stack([
            ndi.map_coordinates(aff_coords[a], d_coords, order=1, mode="nearest") for a in range(3)
        ], axis=0)
    else:
        tot_coords = aff_coords
    t4 = time.time()

    # Warp canonical M1/S1 template probability maps onto the patient's canonical 1.5 mm grid
    warped_labs = _warp_channels(tpl_labels, tot_coords, order=1)  # [4, X, Y, Z]: m1_l, m1_r, s1_l, s1_r
    p_m1l, p_m1r, p_s1l, p_s1r = warped_labs[0], warped_labs[1], warped_labs[2], warped_labs[3]

    # Optional Stage 4A: 3D geodesic sulcal-barrier boundary snap between M1 and S1/Frontal!
    if cfg.use_sulc_snap:
        # Build local 3D sulcal barrier cost directly from pat_ch[3] (sulc_3d) & pat_ch[1] (hu_norm)
        sulc_bar = np.maximum(pat_ch[3], np.clip((0.40 - pat_ch[1]) * 3.0, 0.0, 1.5)).astype(np.float32)
        node_cost = (1.0 + 22.0 * (sulc_bar ** 1.5)).astype(np.float32)
        ic_g = pat_ch[0] > -0.02
        for side_i, (pm, ps) in enumerate(((p_m1l, p_s1l), (p_m1r, p_s1r))):
            act = ic_g & ((pm >= 0.04) | (ps >= 0.08))
            s_m1 = act & (pm >= 0.50) & (pm > ps + 0.15) & (pat_ch[1] >= 0.35)
            s_ot = act & ((ps >= 0.32) | ((pm <= 0.08) & (pat_ch[1] >= 0.35))) & (~s_m1)
            if s_m1.sum() >= 20 and s_ot.sum() >= 20:
                mg = S._solve_geodesic_3d_competition(act, node_cost, s_m1, s_ot)
                # Blend smooth geodesic win probability with warped template prior
                p_geo = 1.0 / (1.0 + np.exp(-np.clip(mg * 0.45, -10.0, 10.0)))
                blended = (0.55 * pm + 0.45 * p_geo).astype(np.float32)
                if side_i == 0:
                    p_m1l = blended
                else:
                    p_m1r = blended

    # Stage 4B: Upsample M1/S1 probabilities to tight native voxel crop & apply CTA-safe parenchyma gate
    nx_v, ny_v, nz_v = vol.shape
    out = np.zeros((nx_v, ny_v, nz_v), dtype=np.uint8)
    Ainv = np.linalg.inv(aff)

    # Tight bounding box around predicted M1 (p >= 0.18) on canonical grid
    m1_any = (p_m1l >= 0.18) | (p_m1r >= 0.18)
    if not m1_any.any():
        return out, bf, {"left_cm3": 0.0, "right_cm3": 0.0, "sec_total": round(time.time() - t0, 3)}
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
    nat_tissue = (sm_crop >= cfg.csf_cut_rel_hu) & (sm_crop <= 38.0) & (raw_crop < 150.0) & (~ves_c)

    # Map native candidate voxels -> canonical template grid coordinates
    aff_crop = aff.copy()
    aff_crop[:3, 3] = aff[:3, 3] + aff[:3, 0] * lo[0] + aff[:3, 1] * lo[1] + aff[:3, 2] * lo[2]
    M_c2b = bf.R @ aff_crop[:3, :3]
    t_c2b = bf.R @ (aff_crop[:3, 3] - bf.origin_w)

    cand = np.flatnonzero(nat_tissue)
    vox_cm3 = float(sp[0] * sp[1] * sp[2]) / 1000.0
    if cand.size == 0:
        return out, bf, {"left_cm3": 0.0, "right_cm3": 0.0, "sec_total": round(time.time() - t0, 3)}

    ci, cj, ck = np.unravel_index(cand, (cx, cy, cz))
    fx = (M_c2b[0, 0] * ci + M_c2b[0, 1] * cj + M_c2b[0, 2] * ck + t_c2b[0] - TPL_LO[0]) / TPL_ISO
    fy = (M_c2b[1, 0] * ci + M_c2b[1, 1] * cj + M_c2b[1, 2] * ck + t_c2b[1] - TPL_LO[1]) / TPL_ISO
    fz = (M_c2b[2, 0] * ci + M_c2b[2, 1] * cj + M_c2b[2, 2] * ck + t_c2b[2] - TPL_LO[2]) / TPL_ISO
    fcoords = [fx, fy, fz]

    # Gate strictly inside intracranial cavity (pat_ch[0] > -0.02)
    in_ic = ndi.map_coordinates(pat_ch[0], fcoords, order=1, mode="constant", cval=-1.0) > -0.02
    ml_v = ndi.map_coordinates(p_m1l, fcoords, order=1, mode="constant", cval=0.0)
    mr_v = ndi.map_coordinates(p_m1r, fcoords, order=1, mode="constant", cval=0.0)
    sl_v = ndi.map_coordinates(p_s1l, fcoords, order=1, mode="constant", cval=0.0)
    sr_v = ndi.map_coordinates(p_s1r, fcoords, order=1, mode="constant", cval=0.0)

    # M1 wins over S1 and background (competing against contralateral side too!)
    l_ok = in_ic & (ml_v >= cfg.prob_thr) & (ml_v > sl_v + cfg.s1_margin) & (ml_v >= mr_v)
    r_ok = in_ic & (mr_v >= cfg.prob_thr) & (mr_v > sr_v + cfg.s1_margin) & (mr_v > ml_v)

    crop_lab = np.zeros(cx * cy * cz, dtype=np.uint8)
    crop_lab[cand[l_ok]] = 1
    crop_lab[cand[r_ok]] = 2
    crop_lab = crop_lab.reshape((cx, cy, cz))

    # Physical ~1 mm light closing + keep connected components >= 10% of largest per side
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

    t5 = time.time()
    stats.update({
        "sec_total": round(t5 - t0, 3),
        "sec_frame": round(t1 - t0, 3),
        "sec_chan": round(t2 - t1, 3),
        "sec_aff": round(t3 - t2, 3),
        "sec_demons": round(t4 - t3, 3),
        "sec_post": round(t5 - t4, 3),
        "yaw_deg": round(bf.yaw_deg, 2),
        "roll_deg": round(bf.roll_deg, 2),
        "pitch_deg": round(bf.pitch_deg, 2),
        "is_cta": bool(bf.is_cta),
        "vertex_cut": bool(bf.vertex_cut),
    })
    return out, bf, stats


def _sharpen_one_dev(args):
    """Register one dev NCCT *to* the template (warping patient -> template space!) for groupwise sharpening."""
    sub, ct_path, teacher_dir, tpl_ch, cfg_dict = args
    cfg = DemonsConfig(**cfg_dict)
    vol, aff, sp = G.load_ct_canonical(ct_path)
    bf = G.build_brain_frame(vol, aff, sp)
    pat_ch, pts_v = extract_canonical_channels(vol, aff, sp, bf)
    teachers = load_teacher_consensus(sub, teacher_dir, vol.shape, aff)

    labs = np.zeros((4,) + TPL_SHAPE, dtype=np.float32)
    for ci, k in enumerate(("m1_l", "m1_r", "s1_l", "s1_r")):
        labs[ci] = ndi.map_coordinates(
            teachers[k].astype(np.float32), [pts_v[..., 0], pts_v[..., 1], pts_v[..., 2]],
            order=1, mode="constant", cval=0.0,
        )

    # Register patient (moving) -> template (fixed)!
    M_aff, t_aff = fit_affine_3d(tpl_ch, pat_ch, weights=(1.6, 1.0, 1.4, 0.4),
                                 iters_coarse=cfg.affine_iters_coarse, iters_mid=cfg.affine_iters_mid)
    aff_coords = _affine_coords(TPL_SHAPE, M_aff, t_aff)
    pat_ch_aff = _warp_channels(pat_ch, aff_coords, order=1)
    disp = fit_demons_3d(tpl_ch, pat_ch_aff, cfg)

    nx, ny, nz = TPL_SHAPE
    gx, gy, gz = np.meshgrid(np.arange(nx, dtype=np.float32), np.arange(ny, dtype=np.float32), np.arange(nz, dtype=np.float32), indexing="ij")
    d_coords = [gx + disp[0], gy + disp[1], gz + disp[2]]
    tot_coords = np.stack([ndi.map_coordinates(aff_coords[a], d_coords, order=1, mode="nearest") for a in range(3)], axis=0)

    w_ch = _warp_channels(pat_ch, tot_coords, order=1)
    w_lb = _warp_channels(labs, tot_coords, order=1)
    # Bilaterally symmetrize
    w_ch = 0.5 * (w_ch + w_ch[:, ::-1, :, :])
    w_lb = 0.5 * (w_lb + w_lb[[1, 0, 3, 2], ::-1, :, :])
    return w_ch, w_lb


def _raw_one_dev(args):
    sub, base_dir, teacher_dir = args
    ncct = os.path.join(base_dir, f"isles24/train/raw_data/{sub}/ses-01/{sub}_ses-01_ncct.nii.gz")
    vol, aff, sp = G.load_ct_canonical(ncct)
    bf = G.build_brain_frame(vol, aff, sp)
    ch, pts_v = extract_canonical_channels(vol, aff, sp, bf)
    teachers = load_teacher_consensus(sub, teacher_dir, vol.shape, aff)
    labs = np.zeros((4,) + TPL_SHAPE, dtype=np.float32)
    for ci, k in enumerate(("m1_l", "m1_r", "s1_l", "s1_r")):
        labs[ci] = ndi.map_coordinates(
            teachers[k].astype(np.float32), [pts_v[..., 0], pts_v[..., 1], pts_v[..., 2]],
            order=1, mode="constant", cval=0.0,
        )
    ch = 0.5 * (ch + ch[:, ::-1, :, :])
    labs = 0.5 * (labs + labs[[1, 0, 3, 2], ::-1, :, :])
    return ch, labs


def build_sharp_dev_template(base_dir: str, out_raw_path: str, out_sharp_path: str, subs: list, workers: int = 8):
    """Build raw 3-axis average template + 1-iteration classical groupwise diffeomorphic sharpened template."""
    teacher_dir = os.path.join(base_dir, "m1_synthseg/isles24_mri")
    cfg_dict = asdict(DemonsConfig())

    t0 = time.time()
    print(f"Building raw + sharp canonical templates from {len(subs)} dev subjects on {workers} CPUs...", flush=True)
    raw_tasks = [(sub, base_dir, teacher_dir) for sub in subs]
    with ProcessPoolExecutor(max_workers=min(workers, len(raw_tasks))) as ex:
        raw_outs = list(ex.map(_raw_one_dev, raw_tasks))
    ch_raw = np.mean([o[0] for o in raw_outs], axis=0).astype(np.float32)
    lb_raw = np.mean([o[1] for o in raw_outs], axis=0).astype(np.float32)
    os.makedirs(os.path.dirname(out_raw_path), exist_ok=True)
    np.savez_compressed(out_raw_path, channels=ch_raw, labels=lb_raw, iso=np.float32(TPL_ISO), lo=TPL_LO.astype(np.float32), n_subjects=np.int32(len(raw_outs)))
    print(f"  Raw template saved in {time.time() - t0:.1f}s -> {out_raw_path}", flush=True)

    # Pass 1: 1-iteration groupwise diffeomorphic Demons sharpening (MNI152 Nonlinear style)
    t1 = time.time()
    tasks = []
    for sub in subs:
        ncct = os.path.join(base_dir, f"isles24/train/raw_data/{sub}/ses-01/{sub}_ses-01_ncct.nii.gz")
        if os.path.exists(ncct):
            tasks.append((sub, ncct, teacher_dir, ch_raw, cfg_dict))
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        outs = list(ex.map(_sharpen_one_dev, tasks))

    ch_avg = np.mean([o[0] for o in outs], axis=0).astype(np.float32)
    lb_avg = np.mean([o[1] for o in outs], axis=0).astype(np.float32)
    np.savez_compressed(
        out_sharp_path,
        channels=ch_avg,
        labels=lb_avg,
        iso=np.float32(TPL_ISO),
        lo=TPL_LO.astype(np.float32),
        n_subjects=np.int32(len(outs)),
    )
    print(f"  Sharp template saved in {time.time() - t1:.1f}s -> {out_sharp_path} ({os.path.getsize(out_sharp_path)/1e6:.2f} MB)", flush=True)


def _eval_one_demons(args):
    sub, mod, ct_path, teacher_dir, tpl_path, cfg_dict, save_qc_dir, save_seg_dir = args
    d = np.load(tpl_path)
    tpl_ch = d["channels"].astype(np.float32)
    tpl_lb = d["labels"].astype(np.float32)
    cfg = DemonsConfig(**cfg_dict)
    try:
        vol, aff, sp = G.load_ct_canonical(ct_path)
        seg, bf, stats = segment_m1_demons(vol, aff, sp, tpl_ch, tpl_lb, cfg, left_id=3, right_id=4)
        teachers = load_teacher_consensus(sub, teacher_dir, vol.shape, aff)
        if teachers is None:
            return {"sub": sub, "mod": mod, "status": "no_teacher"}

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

        if save_qc_dir:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            os.makedirs(save_qc_dir, exist_ok=True)
            zs = np.where((seg == 3) | (seg == 4))[2]
            z_picks = [int(np.percentile(zs, q)) for q in (25, 55, 82)] if zs.size > 0 else [vol.shape[2] // 2] * 3
            fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="black")
            for k, z in enumerate(z_picks):
                ax = axes[k]
                ax.imshow(np.rot90(vol[:, :, z]), cmap="gray", vmin=bf.hu_par - 35, vmax=bf.hu_par + 45)
                for m, col, ls in [
                    (seg[:, :, z] == 3, "#ff4060", "-"), (seg[:, :, z] == 4, "#40a0ff", "-"),
                    (teachers["m1_l"][:, :, z], "#ffffff", "--"), (teachers["m1_r"][:, :, z], "#ffffff", "--"),
                ]:
                    rm = np.rot90(m)
                    if rm.any():
                        ax.contour(rm, levels=[0.5], colors=[col], linewidths=1.3 if ls == "-" else 0.9, linestyles=ls)
                ax.set_title(f"{sub}_{mod} z={z} | D={0.5*(row['dice_L']+row['dice_R']):.3f}", color="w", fontsize=9)
                ax.axis("off")
            plt.tight_layout()
            fig.savefig(os.path.join(save_qc_dir, f"{sub}_{mod}.png"), dpi=105, facecolor="black")
            plt.close(fig)

        if save_seg_dir:
            os.makedirs(save_seg_dir, exist_ok=True)
            nib.save(nib.Nifti1Image(seg, aff), os.path.join(save_seg_dir, f"{sub}_{mod}_seg.nii.gz"))
        return row
    except Exception as e:
        return {"sub": sub, "mod": mod, "status": f"err: {e}"}


def main():
    ap = argparse.ArgumentParser(description="Pure non-ML Classical Diffeomorphic Demons M1 segmenter")
    ap.add_argument("--build-templates", choices=["dev10", "dev20"], default=None)
    ap.add_argument("--data-dir", default=os.environ.get("PIGMENT_DATA_DIR", "data"))
    ap.add_argument("--template", default="data/m1_classical/template_dev20_sharp.npz")
    ap.add_argument("--split", choices=["dev", "dev_b", "test", "all"], default="dev_b")
    ap.add_argument("--tag", default="demons_dev")
    ap.add_argument("--no-demons", action="store_true", help="12-DOF affine only ablation")
    ap.add_argument("--sulc-snap", action="store_true", help="Enable 3D geodesic sulcal-barrier snap")
    ap.add_argument("--prob-thr", type=float, default=0.34)
    ap.add_argument("--save-qc", action="store_true")
    ap.add_argument("--cross-mod", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    base = args.data_dir
    n_workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))

    if args.build_templates:
        subs_t = DEV_SUBJECTS[:10] if args.build_templates == "dev10" else DEV_SUBJECTS
        raw_p = os.path.join(base, f"m1_classical/template_{args.build_templates}_raw.npz")
        shp_p = os.path.join(base, f"m1_classical/template_{args.build_templates}_sharp.npz")
        build_sharp_dev_template(base, raw_p, shp_p, subs_t, workers=n_workers)
        return

    teacher_dir = os.path.join(base, "m1_synthseg/isles24_mri")
    out_dir = os.path.join(base, "m1_classical", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    qc_dir = os.path.join(out_dir, "qc") if args.save_qc else None
    seg_dir = os.path.join(out_dir, "segs") if args.cross_mod else None

    cfg = DemonsConfig(use_demons=not args.no_demons, use_sulc_snap=args.sulc_snap, prob_thr=args.prob_thr)
    cfg_dict = asdict(cfg)

    subs = DEV_SUBJECTS[10:] if args.split == "dev_b" else discover_subjects(base, args.split)
    qc_subs = set(subs[:8]) if args.save_qc else set()
    tasks = []
    for sub in subs:
        ncct = os.path.join(base, f"isles24/train/raw_data/{sub}/ses-01/{sub}_ses-01_ncct.nii.gz")
        cta = os.path.join(base, f"isles24/train/derivatives/{sub}/ses-01/{sub}_ses-01_space-ncct_cta.nii.gz")
        q = qc_dir if sub in qc_subs else None
        if os.path.exists(ncct):
            tasks.append((sub, "ncct", ncct, teacher_dir, args.template, cfg_dict, q, seg_dir))
        if os.path.exists(cta):
            tasks.append((sub, "cta", cta, teacher_dir, args.template, cfg_dict, q, seg_dir))

    t0 = time.time()
    print(f"[{args.tag}] Running Classical Demons M1 on {len(tasks)} scans (split={args.split}) using {n_workers} CPUs...", flush=True)
    with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
        rows = list(ex.map(_eval_one_demons, tasks))

    summary = summarize(rows)
    if seg_dir:
        summary["cross_mod"] = compute_cross_mod_dice(seg_dir, subs)
        for fn in os.listdir(seg_dir):
            os.remove(os.path.join(seg_dir, fn))
        os.rmdir(seg_dir)

    res = {"tag": args.tag, "split": args.split, "template": args.template, "cfg": cfg_dict, "summary": summary, "rows": rows}
    out_json = os.path.join(out_dir, "eval.json")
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
