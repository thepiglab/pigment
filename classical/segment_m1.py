#!/usr/bin/env python3
"""Pure non-ML Classical Motor Cortex (M1 / Precentral Gyrus) Segmenter for Head CT (NCCT & CTA).

Zero neural networks, zero learned weights, CPU-only:
  Stage 1: 3-axis anatomical alignment (skull cavity + midsagittal yaw/roll + fixed-pivot ventricular pitch).
  Stage 2: Atrophy-aware pial hull + multi-depth cortical dome unwrapping + dual NCCT/CTA sulcal field.
  Stage 3: Rectified Rolandic strip chart -> directional Hessian & SFS T-junction features ->
           coupled bilateral Viterbi DP tracking Central Sulcus (CS) & Precentral Sulcus (PreCS).
  Stage 4: Multi-source 3D geodesic cortical competition (C-speed SciPy Dijkstra with 3D CSF/vessel
           sulcal barriers + 3D CSF cortical ribbon carving) -> native-resolution M1 mask.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as G


@dataclass
class M1ClassicalConfig:
    # Dome sampling
    dome_n: int = 200
    # Rectified Rolandic strip grid (medial -> lateral in dome arc-mm)
    s_min_mm: float = 3.0
    s_max_mm: float = 104.0
    n_s: int = 52               # ~2.0 mm step along sulcus
    a_max_mm: float = 38.0
    n_a: int = 77               # 1.0 mm step across AP
    # Anatomical prior of Central Sulcus V-coordinate (mm on pitch-aligned dome):
    # v_cs_prior(s) = cs_v0 + cs_slope * s  (~27 deg oblique anterior sweep)
    cs_v0_mm: float = -28.0
    cs_slope: float = 0.515
    # Physiological projected M1 AP width range (mm in rectified dome chart)
    w_min_mm: int = 14
    w_max_mm: int = 34
    # Bilateral coupling & smoothness
    prior_sigma_mm: float = 9.5
    sym_weight_cs: float = 0.018
    sym_weight_w: float = 0.015
    smooth_cs_joint: float = 0.20
    smooth_cs_ind: float = 0.18
    smooth_w: float = 0.18
    # 3D cortical ribbon & geodesic competition
    iso_mm: float = 1.25        # isotropic 3D working grid spacing for Stage 4 (resolution-invariant!)
    z_down_max_mm: float = 68.0
    csf_cut_rel_hu: float = -11.0
    csf_ribbon_mm: float = 0.0  # 3D distance-to-CSF cortical ribbon thickness (<=0 = full solid gyrus)
    barrier_weight: float = 24.0
    use_geodesic_3d: bool = True
    use_3d_sheet_track: bool = True
    use_sulcal_dp: bool = True


@dataclass
class RolandicTrace:
    """Tracked 2D surface & 3D depth-varying Central & Precentral Sulcus curves per hemisphere."""
    s_mm: np.ndarray               # [N_s]
    a_mm: np.ndarray               # [N_a]
    med_r: float
    cs_prior_v: np.ndarray         # [N_s]
    cs_joint: np.ndarray
    cs_l: np.ndarray
    cs_r: np.ndarray
    pre_l: np.ndarray
    pre_r: np.ndarray
    cs_sheet_l: np.ndarray         # [D, N_s]
    cs_sheet_r: np.ndarray
    pre_sheet_l: np.ndarray
    pre_sheet_r: np.ndarray
    strip_l: Dict[str, np.ndarray]
    strip_r: Dict[str, np.ndarray]


def _viterbi_1d(score: np.ndarray, lam_smooth: float, max_step: int = 3) -> np.ndarray:
    """Exact globally optimal 1D DP curve a[s] maximizing sum_s score[s, a[s]] - lam * sum (da)^2."""
    n_s, n_a = score.shape
    dp = np.full((n_s, n_a), -1e18, dtype=np.float64)
    back = np.zeros((n_s, n_a), dtype=np.int32)
    dp[0] = score[0]
    shifts = np.arange(-max_step, max_step + 1)
    pens = lam_smooth * (shifts.astype(np.float64) ** 2)

    for s in range(1, n_s):
        prev = dp[s - 1]
        best_val = np.full(n_a, -1e18, dtype=np.float64)
        best_idx = np.zeros(n_a, dtype=np.int32)
        for sh, pen in zip(shifts, pens):
            if sh == 0:
                cand = prev - pen
                src = np.arange(n_a, dtype=np.int32)
                upd = cand > best_val
                best_val = np.where(upd, cand, best_val)
                best_idx = np.where(upd, src, best_idx)
            elif sh > 0:
                cand = prev[:-sh] - pen
                upd = cand > best_val[sh:]
                best_val[sh:] = np.where(upd, cand, best_val[sh:])
                best_idx[sh:] = np.where(upd, np.arange(n_a - sh, dtype=np.int32), best_idx[sh:])
            else:
                k = -sh
                cand = prev[k:] - pen
                upd = cand > best_val[:-k]
                best_val[:-k] = np.where(upd, cand, best_val[:-k])
                best_idx[:-k] = np.where(upd, np.arange(k, n_a, dtype=np.int32), best_idx[:-k])
        dp[s] = score[s] + best_val
        back[s] = best_idx

    path = np.zeros(n_s, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for s in range(n_s - 2, -1, -1):
        path[s] = back[s + 1, path[s + 1]]
    return path


def _sample_rolandic_strip(
    dome: G.CorticalDome,
    side: int,
    s_mm: np.ndarray,
    a_mm: np.ndarray,
    cs_prior_v: np.ndarray,
    med_r: float,
) -> Dict[str, np.ndarray]:
    """Resample dome fields onto rectified Rolandic strip [N_s, N_a] where CS/PreCS run horizontally."""
    n = dome.n
    max_rad = dome.max_rad
    S, A = np.meshgrid(s_mm, a_mm, indexing="ij")
    u_rad = (side * S) / med_r
    v_rad = (cs_prior_v[:, None] + A) / med_r

    col = (u_rad + max_rad) / (2.0 * max_rad) * (n - 1)
    row = (max_rad - v_rad) / (2.0 * max_rad) * (n - 1)
    coords = [row, col]

    valid = ndi.map_coordinates(dome.valid.astype(np.float32), coords, order=1, mode="constant", cval=0.0) > 0.7
    s_comb = ndi.map_coordinates(dome.sulc_comb, coords, order=1, mode="constant", cval=0.0) * valid
    s_deep = ndi.map_coordinates(dome.sulc_deep, coords, order=1, mode="constant", cval=0.0) * valid
    s_shal = ndi.map_coordinates(dome.sulc_shallow, coords, order=1, mode="constant", cval=0.0) * valid
    gyrus = ndi.map_coordinates(dome.gyrus_map, coords, order=1, mode="constant", cval=0.0) * valid

    n_d = dome.sulc_stack.shape[0]
    depth_sulc = np.zeros((n_d, len(s_mm), len(a_mm)), dtype=np.float32)
    for di in range(n_d):
        depth_sulc[di] = ndi.map_coordinates(dome.sulc_stack[di], coords, order=1, mode="constant", cval=0.0) * valid

    # Directional multi-scale Hessian ridges
    r_trans = np.zeros_like(s_comb)
    for sig_a in (1.5, 2.5):
        d2a = ndi.gaussian_filter(s_comb, sigma=(0.9, sig_a), order=(0, 2))
        r_trans = np.maximum(r_trans, np.clip(-(sig_a ** 2) * d2a, 0.0, None))
    rt_p95 = float(np.percentile(r_trans[valid], 95.0)) if valid.sum() > 50 else 1.0
    r_trans = np.clip(r_trans / max(rt_p95, 1e-4), 0.0, 1.5)

    r_long = np.zeros_like(s_comb)
    for sig_s in (1.0, 1.8):
        d2s = ndi.gaussian_filter(s_comb, sigma=(sig_s, 1.4), order=(2, 0))
        r_long = np.maximum(r_long, np.clip(-(sig_s ** 2) * d2s, 0.0, None))
    rl_p95 = float(np.percentile(r_long[valid], 95.0)) if valid.sum() > 50 else 1.0
    r_long = np.clip(r_long / max(rl_p95, 1e-4), 0.0, 1.5)

    # Superior Frontal Sulcus (SFS) T-junction detector across upper frontal convexity
    n_s, n_a = s_comb.shape
    t_sfs = np.zeros_like(s_comb)
    sfs_band = (s_mm >= 16.0) & (s_mm <= 62.0)
    rl_s = ndi.gaussian_filter1d(r_long, sigma=1.2, axis=0)
    cs_rl = np.pad(np.cumsum(rl_s, axis=1), ((0, 0), (1, 0)))
    for j in range(n_a):
        f0, f1 = min(n_a, j + 4), min(n_a, j + 20)
        b0, b1 = max(0, j - 14), max(0, j - 3)
        ahead = (cs_rl[:, f1] - cs_rl[:, f0]) / max(f1 - f0, 1) if f1 > f0 else 0.0
        behind = (cs_rl[:, b1] - cs_rl[:, b0]) / max(b1 - b0, 1) if b1 > b0 else 0.0
        t_sfs[:, j] = np.where(sfs_band, np.clip(ahead - 0.8 * behind, -0.5, 1.2), 0.0)

    return {
        "valid": valid,
        "s_comb": s_comb,
        "s_deep": s_deep,
        "s_shal": s_shal,
        "gyrus": gyrus,
        "r_trans": r_trans,
        "r_long": r_long,
        "t_sfs": t_sfs,
        "depth_sulc": depth_sulc,
    }


def _expected_m1_width_mm(s_mm: np.ndarray) -> np.ndarray:
    """Physiological projected AP width (mm on dome) of M1 from medial -> hand knob -> operculum.

    Matches human precentral gyrus anatomy: ~20 mm medially, widening to ~26-27 mm through the
    upper/mid convexity and hand knob (s=30-60 mm), tapering smoothly to ~20-21 mm at the operculum.
    """
    return 20.5 + 6.5 * np.exp(-0.5 * ((s_mm - 46.0) / 22.0) ** 2)


def _expected_depth_max_mm(s_mm: np.ndarray) -> np.ndarray:
    """Physiological cortical fundus depth below r_pial(s): shallow near falx (~11 mm), deepest mid-lat (~19.5 mm)."""
    # Smoothly rises from ~11 mm at midline (s=4) to ~19.5 mm at s=55-85, gently tapering to ~16.5 mm at s=104
    rise = 10.5 + 9.0 * (1.0 - np.exp(-np.maximum(s_mm - 2.0, 0.0) / 18.0))
    lat_taper = 3.0 * np.clip((s_mm - 82.0) / 24.0, 0.0, 1.0)
    return rise - lat_taper


def _build_cs_motif_score(
    st: Dict[str, np.ndarray],
    s_mm: np.ndarray,
    a_mm: np.ndarray,
    cfg: M1ClassicalConfig,
) -> np.ndarray:
    """Compute unary anatomical score E(s, a_CS) for placing the Central Sulcus at a_CS."""
    n_s, n_a = st["s_comb"].shape
    s_comb = st["s_comb"]
    s_deep = st["s_deep"]
    gyrus = st["gyrus"]
    r_trans = st["r_trans"]
    t_sfs = st["t_sfs"]
    valid = st["valid"]

    cs_g = np.pad(np.cumsum(gyrus, axis=1), ((0, 0), (1, 0)))
    cs_sd = np.pad(np.cumsum(s_deep, axis=1), ((0, 0), (1, 0)))
    cs_rt = np.pad(np.cumsum(r_trans, axis=1), ((0, 0), (1, 0)))

    # 1) Direct CS sulcal valley score (deep continuous oblique trench)
    cs_val = 1.15 * s_deep + 0.55 * s_comb + 0.70 * r_trans

    # 2) PreCS + M1 gyrus motif anterior to a_CS
    w0 = _expected_m1_width_mm(s_mm)
    m1_motif = np.full((n_s, n_a), -1e6, dtype=np.float64)
    for w in range(cfg.w_min_mm, cfg.w_max_mm + 1, 2):
        n_ok = n_a - w
        if n_ok <= 0:
            continue
        i0 = np.arange(n_ok) + 3
        i1 = np.arange(n_ok) + w - 3
        span = max(w - 6, 1)
        g_mean = (cs_g[:, i1] - cs_g[:, i0]) / span
        sd_int = (cs_sd[:, i1] - cs_sd[:, i0]) / span
        rt_int = (cs_rt[:, i1] - cs_rt[:, i0]) / span
        pre_val = 0.50 * s_comb[:, w:] + 0.30 * r_trans[:, w:] + 0.30 * t_sfs[:, w:]
        w_pen = 0.010 * ((w - w0[:, None]) ** 2)
        sc = 0.80 * g_mean - 0.85 * sd_int - 0.30 * rt_int + pre_val - w_pen
        m1_motif[:, :n_ok] = np.maximum(m1_motif[:, :n_ok], sc)
    m1_motif = np.where(m1_motif > -1e5, m1_motif, -1.0)

    # 3) Postcentral gyrus (S1) + PostCS confirmation behind a_CS
    s1_motif = np.zeros((n_s, n_a), dtype=np.float64)
    for ws in (10, 13, 16):
        n_ok = n_a - ws
        if n_ok <= 0:
            continue
        i0 = np.arange(n_ok) + 2
        i1 = np.arange(n_ok) + ws - 2
        span = max(ws - 4, 1)
        g_s1 = (cs_g[:, i1] - cs_g[:, i0]) / span
        post_val = 0.35 * s_comb[:, :n_ok] + 0.20 * r_trans[:, :n_ok]
        s1_motif[:, ws:] = np.maximum(s1_motif[:, ws:], 0.30 * g_s1 + post_val)

    # 4) Pitch-aligned anatomical prior (tighter because fixed-pivot pitch alignment removes ~75% of AP variance!)
    prior = -0.5 * ((a_mm[None, :] / cfg.prior_sigma_mm) ** 2)

    data_term = np.where(valid, cs_val + m1_motif + 0.45 * s1_motif, 0.0)
    return data_term + prior


def _track_precs_given_cs(
    st: Dict[str, np.ndarray],
    cs_idx: np.ndarray,
    s_mm: np.ndarray,
    a_mm: np.ndarray,
    cfg: M1ClassicalConfig,
    w_joint_ref: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Given tracked CS curve a_CS(s), find optimal Precentral Sulcus offset a_PreCS(s) via 1D DP."""
    n_s, n_a = st["s_comb"].shape
    ws = np.arange(cfg.w_min_mm, cfg.w_max_mm + 1, dtype=np.int32)
    n_w = len(ws)
    w0 = _expected_m1_width_mm(s_mm)

    s_comb = st["s_comb"]
    s_deep = st["s_deep"]
    gyrus = st["gyrus"]
    r_trans = st["r_trans"]
    t_sfs = st["t_sfs"]
    valid = st["valid"]

    score = np.full((n_s, n_w), -1e6, dtype=np.float64)
    for s in range(n_s):
        c0 = int(cs_idx[s])
        for wi, w in enumerate(ws):
            p = c0 + int(w)
            if p >= n_a:
                score[s, wi] = -10.0 - 0.5 * (w - w0[s]) ** 2
                continue
            i0 = min(n_a - 1, c0 + 3)
            i1 = max(i0 + 1, p - 3)
            if valid[s, p]:
                g_mean = float(gyrus[s, i0:i1].mean())
                sd_int = float(s_deep[s, i0:i1].mean())
                pre_v = float(0.80 * s_comb[s, p] + 0.50 * s_deep[s, p] + 0.55 * r_trans[s, p] + 0.40 * t_sfs[s, p])
                data = pre_v + 0.75 * g_mean - 0.85 * sd_int
            else:
                data = 0.0
            prior = -0.018 * ((w - w0[s]) ** 2)
            if w_joint_ref is not None:
                prior -= cfg.sym_weight_w * ((w - float(w_joint_ref[s])) ** 2)
            score[s, wi] = data + prior

    w_path_i = _viterbi_1d(score, lam_smooth=cfg.smooth_w, max_step=2)
    return a_mm[cs_idx] + ws[w_path_i].astype(np.float64)


def _track_sulcal_sheet_3d(
    depth_sulc: np.ndarray,
    surf_a_mm: np.ndarray,
    a_mm: np.ndarray,
    d_anchor: int = 5,
    max_drift_mm: float = 5.0,
) -> np.ndarray:
    """Extend a surface sulcus curve into a smooth 3D sulcal sheet a(d, s) across depth."""
    n_d, n_s, n_a = depth_sulc.shape
    sheet = np.zeros((n_d, n_s), dtype=np.float64)
    sheet[d_anchor] = surf_a_mm

    def step_layer(d_cur: int, prev_a: np.ndarray) -> np.ndarray:
        sl = depth_sulc[d_cur]
        diff_prev = a_mm[None, :] - prev_a[:, None]
        diff_surf = a_mm[None, :] - surf_a_mm[:, None]
        in_band = np.abs(diff_surf) <= max_drift_mm
        sc = np.where(
            in_band,
            0.85 * sl - 0.16 * (diff_prev ** 2) - 0.04 * (diff_surf ** 2),
            -1e4,
        )
        idx = _viterbi_1d(sc, lam_smooth=0.24, max_step=2)
        return a_mm[idx]

    for d in range(d_anchor + 1, n_d):
        sheet[d] = step_layer(d, sheet[d - 1])
    for d in range(d_anchor - 1, -1, -1):
        sheet[d] = step_layer(d, sheet[d + 1])

    return ndi.gaussian_filter(sheet, sigma=(1.0, 1.2))


def trace_rolandic_sulci(dome: G.CorticalDome, cfg: M1ClassicalConfig) -> RolandicTrace:
    """Stage 3: Coupled bilateral DP tracking of Central Sulcus and Precentral Sulcus (+ 3D sheets)."""
    med_r = float(np.nanmedian(dome.r_pial[dome.valid])) if dome.valid.any() else 82.0
    s_mm = np.linspace(cfg.s_min_mm, cfg.s_max_mm, cfg.n_s)
    a_mm = np.linspace(-cfg.a_max_mm, cfg.a_max_mm, cfg.n_a)
    cs_prior_v = cfg.cs_v0_mm + cfg.cs_slope * s_mm

    st_l = _sample_rolandic_strip(dome, -1, s_mm, a_mm, cs_prior_v, med_r)
    st_r = _sample_rolandic_strip(dome, +1, s_mm, a_mm, cs_prior_v, med_r)

    if not cfg.use_sulcal_dp:
        w0 = _expected_m1_width_mm(s_mm)
        cs_l = np.zeros_like(s_mm)
        cs_r = np.zeros_like(s_mm)
        cs_joint = np.zeros_like(s_mm)
        pre_l = w0.copy()
        pre_r = w0.copy()
        n_d = dome.sulc_stack.shape[0]
        return RolandicTrace(
            s_mm=s_mm, a_mm=a_mm, med_r=med_r, cs_prior_v=cs_prior_v,
            cs_joint=cs_joint, cs_l=cs_l, cs_r=cs_r, pre_l=pre_l, pre_r=pre_r,
            cs_sheet_l=np.repeat(cs_l[None, :], n_d, axis=0),
            cs_sheet_r=np.repeat(cs_r[None, :], n_d, axis=0),
            pre_sheet_l=np.repeat(pre_l[None, :], n_d, axis=0),
            pre_sheet_r=np.repeat(pre_r[None, :], n_d, axis=0),
            strip_l=st_l, strip_r=st_r,
        )

    E_l = _build_cs_motif_score(st_l, s_mm, a_mm, cfg)
    E_r = _build_cs_motif_score(st_r, s_mm, a_mm, cfg)

    # 3A: Mirror-symmetric bilateral consensus CS curve
    cs_joint_idx = _viterbi_1d(E_l + E_r, lam_smooth=cfg.smooth_cs_joint * 2.0, max_step=3)
    cs_joint = a_mm[cs_joint_idx]

    # 3B: Individual hemisphere CS curves softly coupled to bilateral consensus
    sym_pen = cfg.sym_weight_cs * ((a_mm[None, :] - cs_joint[:, None]) ** 2)
    cs_l_idx = _viterbi_1d(E_l - sym_pen, lam_smooth=cfg.smooth_cs_ind, max_step=3)
    cs_r_idx = _viterbi_1d(E_r - sym_pen, lam_smooth=cfg.smooth_cs_ind, max_step=3)
    cs_l = ndi.gaussian_filter1d(a_mm[cs_l_idx], sigma=1.1)
    cs_r = ndi.gaussian_filter1d(a_mm[cs_r_idx], sigma=1.1)
    cs_l_idx_sm = np.clip(np.round(cs_l - a_mm[0]).astype(np.int32), 0, len(a_mm) - 1)
    cs_r_idx_sm = np.clip(np.round(cs_r - a_mm[0]).astype(np.int32), 0, len(a_mm) - 1)

    # 3C: Paired PreCS tracking with light bilateral width coupling
    pre_l_0 = _track_precs_given_cs(st_l, cs_l_idx_sm, s_mm, a_mm, cfg)
    pre_r_0 = _track_precs_given_cs(st_r, cs_r_idx_sm, s_mm, a_mm, cfg)
    w_mean = 0.5 * ((pre_l_0 - cs_l) + (pre_r_0 - cs_r))
    pre_l = ndi.gaussian_filter1d(_track_precs_given_cs(st_l, cs_l_idx_sm, s_mm, a_mm, cfg, w_mean), sigma=1.3)
    pre_r = ndi.gaussian_filter1d(_track_precs_given_cs(st_r, cs_r_idx_sm, s_mm, a_mm, cfg, w_mean), sigma=1.3)
    pre_l = np.maximum(pre_l, cs_l + 12.0)
    pre_r = np.maximum(pre_r, cs_r + 12.0)

    # 3D: Track 3D sulcal sheets across depth (0..22 mm)
    n_d = dome.sulc_stack.shape[0]
    if cfg.use_3d_sheet_track:
        cs_sheet_l = _track_sulcal_sheet_3d(st_l["depth_sulc"], cs_l, a_mm)
        cs_sheet_r = _track_sulcal_sheet_3d(st_r["depth_sulc"], cs_r, a_mm)
        pre_sheet_l = _track_sulcal_sheet_3d(st_l["depth_sulc"], pre_l, a_mm)
        pre_sheet_r = _track_sulcal_sheet_3d(st_r["depth_sulc"], pre_r, a_mm)
        pre_sheet_l = np.maximum(pre_sheet_l, cs_sheet_l + 10.0)
        pre_sheet_r = np.maximum(pre_sheet_r, cs_sheet_r + 10.0)
    else:
        cs_sheet_l = np.repeat(cs_l[None, :], n_d, axis=0)
        cs_sheet_r = np.repeat(cs_r[None, :], n_d, axis=0)
        pre_sheet_l = np.repeat(pre_l[None, :], n_d, axis=0)
        pre_sheet_r = np.repeat(pre_r[None, :], n_d, axis=0)

    return RolandicTrace(
        s_mm=s_mm, a_mm=a_mm, med_r=med_r, cs_prior_v=cs_prior_v,
        cs_joint=cs_joint, cs_l=cs_l, cs_r=cs_r, pre_l=pre_l, pre_r=pre_r,
        cs_sheet_l=cs_sheet_l, cs_sheet_r=cs_sheet_r,
        pre_sheet_l=pre_sheet_l, pre_sheet_r=pre_sheet_r,
        strip_l=st_l, strip_r=st_r,
    )


def _solve_geodesic_3d_competition(
    active_mask: np.ndarray,   # [X, Y, Z] bool (brain region inside Rolandic corridor)
    node_cost: np.ndarray,     # [X, Y, Z] float32 (> 0; high on CSF/vessels, low in gray matter)
    seed_m1: np.ndarray,       # [X, Y, Z] bool
    seed_other: np.ndarray,    # [X, Y, Z] bool
) -> np.ndarray:
    """Multi-source 3D 18-connected weighted Dijkstra racing M1 seeds vs competing S1/Frontal/WM seeds.

    Returns float32 margin = dist_other - dist_m1 (> 0 means voxel belongs to M1).
    Uses C-compiled scipy.sparse.csgraph.dijkstra for < 0.25s runtime on ~120k voxels.
    """
    shape = active_mask.shape
    node_id = np.full(shape, -1, dtype=np.int32)
    active_flat = np.flatnonzero(active_mask)
    n_nodes = active_flat.size
    if n_nodes == 0:
        return np.full(shape, -1.0, dtype=np.float32)
    node_id.ravel()[active_flat] = np.arange(n_nodes, dtype=np.int32)

    s_m1 = node_id[active_mask & seed_m1]
    s_ot = node_id[active_mask & seed_other]
    if s_m1.size == 0 or s_ot.size == 0:
        out = np.full(shape, -1.0, dtype=np.float32)
        out[seed_m1] = 1.0
        return out

    # Build 18-connected (6 face + 12 edge) undirected sparse graph (fast & low-memory)
    rows_l, cols_l, wts_l = [], [], []
    offsets = [
        (1, 0, 0, 1.0), (0, 1, 0, 1.0), (0, 0, 1, 1.0),
        (1, 1, 0, 1.4142), (1, -1, 0, 1.4142),
        (1, 0, 1, 1.4142), (1, 0, -1, 1.4142),
        (0, 1, 1, 1.4142), (0, 1, -1, 1.4142),
    ]
    nx, ny, nz = shape
    for dx, dy, dz, geom in offsets:
        sx0 = slice(0, nx - dx) if dx >= 0 else slice(-dx, nx)
        sx1 = slice(dx, nx) if dx >= 0 else slice(0, nx + dx)
        sy0 = slice(0, ny - dy) if dy >= 0 else slice(-dy, ny)
        sy1 = slice(dy, ny) if dy >= 0 else slice(0, ny + dy)
        sz0 = slice(0, nz - dz) if dz >= 0 else slice(-dz, nz)
        sz1 = slice(dz, nz) if dz >= 0 else slice(0, nz + dz)

        u = node_id[sx0, sy0, sz0]
        v = node_id[sx1, sy1, sz1]
        ok = (u >= 0) & (v >= 0)
        if not ok.any():
            continue
        uu = u[ok]
        vv = v[ok]
        cu = node_cost[sx0, sy0, sz0][ok]
        cv = node_cost[sx1, sy1, sz1][ok]
        # Use max-weighted edge cost so thin 1-voxel sulcal CSF walls NEVER leak across!
        w = (0.65 * np.maximum(cu, cv) + 0.35 * 0.5 * (cu + cv)) * np.float32(geom)
        rows_l.append(uu)
        cols_l.append(vv)
        wts_l.append(w)

    r_all = np.concatenate(rows_l)
    c_all = np.concatenate(cols_l)
    w_all = np.concatenate(wts_l)
    # Symmetrize
    r_sym = np.concatenate([r_all, c_all])
    c_sym = np.concatenate([c_all, r_all])
    w_sym = np.concatenate([w_all, w_all])
    G_sp = csr_matrix((w_sym, (r_sym, c_sym)), shape=(n_nodes, n_nodes))

    d_m1 = dijkstra(G_sp, directed=False, indices=s_m1, min_only=True)
    d_ot = dijkstra(G_sp, directed=False, indices=s_ot, min_only=True)

    margin = np.full(shape, -10.0, dtype=np.float32)
    both_fin = np.isfinite(d_m1) & np.isfinite(d_ot)
    raw_diff = np.where(both_fin, d_ot - d_m1, np.where(np.isfinite(d_m1), 50.0, -50.0))
    diff = np.clip(raw_diff, -50.0, 50.0).astype(np.float32)
    margin.ravel()[active_flat] = diff
    return margin


def extract_m1_volume_3d(
    vol: np.ndarray,
    aff: np.ndarray,
    sp: np.ndarray,
    bf: G.BrainFrame,
    dome: G.CorticalDome,
    tr: RolandicTrace,
    cfg: M1ClassicalConfig,
    left_id: int = 3,
    right_id: int = 4,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Stage 4: Resolution-invariant isotropic 3D geodesic cortical competition + CSF ribbon -> native mask."""
    nx, ny, nz = vol.shape
    out = np.zeros((nx, ny, nz), dtype=np.uint8)
    Ainv = np.linalg.inv(aff)

    # 1. Build a clean isotropic brain-aligned 3D grid covering the entire upper Rolandic zone
    #    (resolution-invariant across 0.4 mm CTA and 2-5 mm NCCT; ~120x100x60 grid!)
    iso = cfg.iso_mm
    x_lo, x_hi = bf.lr_lo - 4.0, bf.lr_hi + 4.0
    y_lo, y_hi = max(bf.ap_lo, -62.0), min(bf.ap_hi, 72.0)
    z_lo, z_hi = -cfg.z_down_max_mm - 10.0, 4.0

    gx = np.arange(x_lo, x_hi + 0.1, iso, dtype=np.float64)
    gy = np.arange(y_lo, y_hi + 0.1, iso, dtype=np.float64)
    gz = np.arange(z_lo, z_hi + 0.1, iso, dtype=np.float64)
    nx_g, ny_g, nz_g = len(gx), len(gy), len(gz)

    # Sample CT volume & intracranial cavity onto the isotropic brain-aligned grid
    BX, BY, BZ = np.meshgrid(gx, gy, gz, indexing="ij")
    pts_b = np.stack([BX, BY, BZ], axis=-1)  # [nx_g, ny_g, nz_g, 3]
    pts_w = pts_b @ bf.R + bf.origin_w
    pts_v = pts_w @ Ainv[:3, :3].T + Ainv[:3, 3]
    hu_g = ndi.map_coordinates(
        vol, [pts_v[..., 0], pts_v[..., 1], pts_v[..., 2]],
        order=1, mode="constant", cval=-1000.0,
    ).astype(np.float32)

    Ainv_d = np.linalg.inv(bf.aff_d)
    pts_d = pts_w @ Ainv_d[:3, :3].T + Ainv_d[:3, 3]
    ic_g = ndi.map_coordinates(
        bf.ic_d.astype(np.float32), [pts_d[..., 0], pts_d[..., 1], pts_d[..., 2]],
        order=1, mode="constant", cval=0.0,
    ) > 0.35

    # 2. CTA-safe parenchyma smoothing & 3D CSF / outer-boundary distance transform
    rel_g = hu_g - bf.hu_par
    if bf.is_cta:
        ves_g = (rel_g > max(40.0, 4.5 * bf.hu_mad)) & (hu_g < 280.0) & ic_g
        cl_g = np.where(ves_g, 0.0, np.clip(rel_g, -45.0, 65.0)).astype(np.float32)
    else:
        ves_g = np.zeros_like(ic_g)
        cl_g = np.clip(rel_g, -45.0, 65.0).astype(np.float32)
    sm_g = ndi.gaussian_filter(cl_g, sigma=0.75)

    # Dark CSF OR outside intracranial cavity OR skull bone OR 3D local black-tophat sulcal valleys
    # (local black-tophat catches narrow deep sulcal fundi even when 2mm slice partial-volume keeps them at -6..-10 HU!)
    csf_g = ic_g & (sm_g < cfg.csf_cut_rel_hu)
    sm_cl_val = np.where(ic_g, np.clip(sm_g, -35.0, 12.0), 12.0).astype(np.float32)
    loc_crown = ndi.grey_closing(sm_cl_val, size=(5, 5, 3))
    deep_sulc_g = ic_g & ((loc_crown - sm_cl_val) > max(6.5, 1.3 * bf.hu_mad))
    outside_or_csf = (~ic_g) | csf_g | deep_sulc_g | (hu_g >= 150.0)
    dt_csf = ndi.distance_transform_edt(~outside_or_csf, sampling=iso).astype(np.float32)

    # Parenchyma mask (strictly inside brain, excluding CSF, bright CTA pial vessels, and skull/dura)
    paren_g = ic_g & (sm_g >= cfg.csf_cut_rel_hu) & (sm_g <= 38.0) & (hu_g < 140.0) & (~ves_g)

    # 3. Map every isotropic grid voxel to dome coordinates (s_v, a_v, depth_v)
    vx = BX - dome.ray_origin_b[0]
    vy = BY - dome.ray_origin_b[1]
    vz = BZ - dome.ray_origin_b[2]
    r_v = np.sqrt(vx * vx + vy * vy + vz * vz)
    uz_v = np.clip(vz / np.maximum(r_v, 1e-6), -1.0, 1.0)
    r_ang = np.arccos(uz_v)
    xy_norm = np.hypot(vx, vy)
    sc_ang = np.where(xy_norm > 1e-6, r_ang / np.maximum(xy_norm, 1e-6), 0.0)
    u_rad = vx * sc_ang
    v_rad = vy * sc_ang

    n_d_grid = dome.n
    col = (u_rad + dome.max_rad) / (2.0 * dome.max_rad) * (n_d_grid - 1)
    row = (dome.max_rad - v_rad) / (2.0 * dome.max_rad) * (n_d_grid - 1)
    rp_fill = np.where(dome.valid, dome.r_pial, tr.med_r)
    rp_g = ndi.map_coordinates(rp_fill, [row, col], order=1, mode="nearest")
    val_g = ndi.map_coordinates(dome.valid.astype(np.float32), [row, col], order=1, mode="constant", cval=0.0) > 0.5
    depth_g = (rp_g - r_v).astype(np.float32)

    s_g = np.abs(u_rad) * tr.med_r
    v_mm_g = v_rad * tr.med_r
    a_g = (v_mm_g - (cfg.cs_v0_mm + cfg.cs_slope * s_g)).astype(np.float32)

    # Evaluate 3D sulcal sheets at (depth_g, s_g)
    s_idx_f = (s_g - tr.s_mm[0]) / max(tr.s_mm[-1] - tr.s_mm[0], 1e-6) * (len(tr.s_mm) - 1)
    d_idx_f = np.clip(depth_g, 0.0, dome.depths_mm[-1])

    is_left = BX < 0.0
    a_cs_l = ndi.map_coordinates(tr.cs_sheet_l, [d_idx_f, s_idx_f], order=1, mode="nearest")
    a_cs_r = ndi.map_coordinates(tr.cs_sheet_r, [d_idx_f, s_idx_f], order=1, mode="nearest")
    a_pre_l = ndi.map_coordinates(tr.pre_sheet_l, [d_idx_f, s_idx_f], order=1, mode="nearest")
    a_pre_r = ndi.map_coordinates(tr.pre_sheet_r, [d_idx_f, s_idx_f], order=1, mode="nearest")

    a_cs = np.where(is_left, a_cs_l, a_cs_r)
    a_pre = np.where(is_left, a_pre_l, a_pre_r)
    d_cs = a_g - a_cs
    d_pre = a_pre - a_g
    d_max = _expected_depth_max_mm(s_g)

    # Combine real CSF/sulcal-valley distance with distance to tracked 3D CS & PreCS sheets so deep
    # banks (7-18 mm) are preserved cleanly even on thick-slice CT where deep CSF partial-volumes!
    dt_bank = np.minimum(np.abs(d_cs), np.abs(d_pre)).astype(np.float32)
    dt_cortex = np.minimum(dt_csf, np.where(depth_g <= d_max, dt_bank + 0.8, 99.0)).astype(np.float32)

    # 4. Either 3D Geodesic Cortical Competition OR direct 3D Sheet + Cortical Wall Ribbon
    if cfg.use_geodesic_3d:
        sulc_bar = np.maximum(
            np.clip((-sm_g - 6.0) / 14.0, 0.0, 1.5),
            0.9 * np.clip((loc_crown - sm_cl_val - 4.0) / 12.0, 0.0, 1.4),
        ).astype(np.float32)
        if bf.is_cta:
            sulc_bar = np.maximum(sulc_bar, 0.85 * ves_g.astype(np.float32))
        wm_pen = np.clip((dt_cortex - 5.5) / 3.5, 0.0, 2.5).astype(np.float32)
        node_cost = (1.0 + cfg.barrier_weight * (sulc_bar ** 1.5) + 1.8 * wm_pen).astype(np.float32)

        corridor = (
            ic_g & val_g
            & (d_cs >= -18.0) & (d_pre >= -18.0)
            & (depth_g >= -2.0) & (depth_g <= d_max + 9.0)
            & (BZ >= -cfg.z_down_max_mm - 8.0)
        )

        margin_g = np.full((nx_g, ny_g, nz_g), -10.0, dtype=np.float32)
        for hemi_mask in (is_left, ~is_left):
            act = corridor & hemi_mask
            s_m1 = (
                act & paren_g
                & (d_cs >= 2.5) & (d_pre >= 2.5)
                & (s_g <= cfg.s_max_mm - 2.0)
                & (BZ >= -cfg.z_down_max_mm + 2.0)
                & (depth_g >= 0.5) & (depth_g <= d_max - 1.5)
                & (dt_cortex <= 5.8)
            )
            s_s1 = act & paren_g & (d_cs <= -2.5) & (d_cs >= -16.0) & (depth_g <= d_max + 1.0)
            s_fr = act & paren_g & (d_pre <= -2.5) & (d_pre >= -16.0) & (depth_g <= d_max + 1.0)
            s_wm = act & ((dt_cortex >= 7.8) | (depth_g >= d_max + 3.0))
            s_inf = act & ((s_g >= cfg.s_max_mm + 4.0) | (BZ <= -cfg.z_down_max_mm - 3.0))
            s_other = (s_s1 | s_fr | s_wm | s_inf) & (~s_m1)

            mg = _solve_geodesic_3d_competition(act, node_cost, s_m1, s_other)
            margin_g = np.where(hemi_mask, mg, margin_g)

        m1_iso = (
            paren_g & val_g
            & (margin_g > 0.0)
            & (s_g <= cfg.s_max_mm + 2.0)
            & (BZ >= -cfg.z_down_max_mm)
            & (depth_g >= -1.0) & (depth_g <= d_max + 2.0)
        )
        if cfg.csf_ribbon_mm > 0.0:
            m1_iso &= (dt_cortex <= cfg.csf_ribbon_mm)
    else:
        m1_iso = (
            paren_g & val_g
            & (d_cs >= 0.0) & (d_pre >= 0.0)
            & (s_g <= cfg.s_max_mm)
            & (BZ >= -cfg.z_down_max_mm)
            & (depth_g >= -1.0) & (depth_g <= d_max)
        )
        if cfg.csf_ribbon_mm > 0.0:
            m1_iso &= (dt_cortex <= cfg.csf_ribbon_mm)

    # Clean tiny specks on the isotropic grid per hemisphere (keeping components >= 8% of largest)
    prob_l_g = np.zeros((nx_g, ny_g, nz_g), dtype=np.float32)
    prob_r_g = np.zeros((nx_g, ny_g, nz_g), dtype=np.float32)
    for hemi_mask, target in ((is_left, prob_l_g), (~is_left, prob_r_g)):
        m = m1_iso & hemi_mask
        if m.any():
            m = ndi.binary_closing(m, iterations=1) & paren_g & hemi_mask
            lab_cc, n_cc = ndi.label(m)
            if n_cc > 1:
                counts = np.bincount(lab_cc.ravel())
                counts[0] = 0
                mx = int(counts.max())
                keep_ids = np.flatnonzero(counts >= max(1, int(0.08 * mx)))
                m = np.isin(lab_cc, keep_ids)
            # Light 0.7-voxel smoothing before upsampling to native grid gives crisp smooth contours
            target[:] = ndi.gaussian_filter(m.astype(np.float32), sigma=0.7)

    # 5. Upsample back to tight native voxel bounding box & gate by native CTA-safe parenchyma
    corners_b = np.array([
        [x, y, z]
        for x in (x_lo, x_hi)
        for y in (y_lo, y_hi)
        for z in (z_lo, z_hi)
    ], dtype=np.float64)
    corners_v = bf.brain_to_world(corners_b) @ Ainv[:3, :3].T + Ainv[:3, 3]
    lo = np.clip(np.floor(corners_v.min(axis=0)).astype(int), 0, [nx - 1, ny - 1, nz - 1])
    hi = np.clip(np.ceil(corners_v.max(axis=0)).astype(int) + 1, lo + 1, [nx, ny, nz])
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
    nat_tissue = (sm_crop >= cfg.csf_cut_rel_hu) & (sm_crop <= 38.0) & (raw_crop < 140.0) & (~ves_c)

    # Map native crop voxels -> isotropic grid coordinates
    aff_crop = aff.copy()
    aff_crop[:3, 3] = aff[:3, 3] + aff[:3, 0] * lo[0] + aff[:3, 1] * lo[1] + aff[:3, 2] * lo[2]
    M_c2b = bf.R @ aff_crop[:3, :3]
    t_c2b = bf.R @ (aff_crop[:3, 3] - bf.origin_w)

    cand = np.flatnonzero(nat_tissue)
    vox_cm3 = float(sp[0] * sp[1] * sp[2]) / 1000.0
    if cand.size == 0:
        return out, {"left_cm3": 0.0, "right_cm3": 0.0}

    ci, cj, ck = np.unravel_index(cand, (cx, cy, cz))
    fx = (M_c2b[0, 0] * ci + M_c2b[0, 1] * cj + M_c2b[0, 2] * ck + t_c2b[0] - x_lo) / iso
    fy = (M_c2b[1, 0] * ci + M_c2b[1, 1] * cj + M_c2b[1, 2] * ck + t_c2b[1] - y_lo) / iso
    fz = (M_c2b[2, 0] * ci + M_c2b[2, 1] * cj + M_c2b[2, 2] * ck + t_c2b[2] - z_lo) / iso

    pl = ndi.map_coordinates(prob_l_g, [fx, fy, fz], order=1, mode="constant", cval=0.0)
    pr = ndi.map_coordinates(prob_r_g, [fx, fy, fz], order=1, mode="constant", cval=0.0)

    crop_lab = np.zeros(cx * cy * cz, dtype=np.uint8)
    l_hit = (pl >= 0.45) & (pl >= pr)
    r_hit = (pr >= 0.45) & (pr > pl)
    crop_lab[cand[l_hit]] = left_id
    crop_lab[cand[r_hit]] = right_id
    crop_lab = crop_lab.reshape((cx, cy, cz))

    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = crop_lab
    stats = {
        "left_cm3": round(float((crop_lab == left_id).sum()) * vox_cm3, 2),
        "right_cm3": round(float((crop_lab == right_id).sum()) * vox_cm3, 2),
    }
    return out, stats


def segment_m1_classical(
    vol: np.ndarray,
    aff: np.ndarray,
    sp: np.ndarray,
    cfg: Optional[M1ClassicalConfig] = None,
    left_id: int = 3,
    right_id: int = 4,
) -> Tuple[np.ndarray, G.BrainFrame, G.CorticalDome, RolandicTrace, Dict[str, float]]:
    """Run full pure non-ML 4-stage M1 segmentation on a canonical RAS+ CT volume."""
    cfg = cfg or M1ClassicalConfig()
    t0 = time.time()
    bf = G.build_brain_frame(vol, aff, sp)
    t1 = time.time()
    dome = G.unwrap_cortical_dome(vol, aff, bf, n=cfg.dome_n)
    t2 = time.time()
    tr = trace_rolandic_sulci(dome, cfg)
    t3 = time.time()
    seg, stats = extract_m1_volume_3d(vol, aff, sp, bf, dome, tr, cfg, left_id=left_id, right_id=right_id)
    t4 = time.time()
    stats.update({
        "sec_total": round(t4 - t0, 3),
        "sec_frame": round(t1 - t0, 3),
        "sec_dome": round(t2 - t1, 3),
        "sec_dp": round(t3 - t2, 3),
        "sec_3d": round(t4 - t3, 3),
        "yaw_deg": round(bf.yaw_deg, 2),
        "roll_deg": round(bf.roll_deg, 2),
        "pitch_deg": round(bf.pitch_deg, 2),
        "is_cta": bool(bf.is_cta),
        "vertex_cut": bool(bf.vertex_cut),
    })
    return seg, bf, dome, tr, stats


def render_qc_png(
    vol: np.ndarray,
    aff: np.ndarray,
    seg: np.ndarray,
    bf: G.BrainFrame,
    dome: G.CorticalDome,
    tr: RolandicTrace,
    out_png: str,
    title: str = "",
    teacher: Optional[Dict[str, np.ndarray]] = None,
):
    """Render top-down cortical dome trace + 3 axial slices showing classical M1 (and optional teacher)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 10), facecolor="black")

    surf = np.where(dome.valid, np.clip(dome.hu_stack[2:10], -35, 20).mean(axis=0), np.nan)
    vmin, vmax = np.nanpercentile(surf, [5, 92])
    axes[0, 0].imshow(surf, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0, 1].imshow(np.where(dome.valid, dome.sulc_comb, np.nan), cmap="magma", vmin=0, vmax=1.2)

    def curve_to_dome_px(side: int, a_curve: np.ndarray):
        u_rad = (side * tr.s_mm) / tr.med_r
        v_rad = (tr.cs_prior_v + a_curve) / tr.med_r
        col = (u_rad + dome.max_rad) / (2.0 * dome.max_rad) * (dome.n - 1)
        row = (dome.max_rad - v_rad) / (2.0 * dome.max_rad) * (dome.n - 1)
        return col, row

    for ax in (axes[0, 0], axes[0, 1]):
        ax.axvline(dome.n / 2, color="white", lw=0.5, ls=":", alpha=0.5)
        for side, cs_c, pre_c in ((-1, tr.cs_l, tr.pre_l), (+1, tr.cs_r, tr.pre_r)):
            c_cs, r_cs = curve_to_dome_px(side, cs_c)
            c_pr, r_pr = curve_to_dome_px(side, pre_c)
            ax.plot(c_cs, r_cs, color="#00f0ff", lw=1.8)
            ax.plot(c_pr, r_pr, color="#40ff60", lw=1.8)
        ax.axis("off")
    axes[0, 0].set_title(f"{title} | pial HU + CS(cyan) / PreCS(green)", color="w", fontsize=9)
    axes[0, 1].set_title(f"sulc_comb | yaw={bf.yaw_deg:+.1f} roll={bf.roll_deg:+.1f} pitch={bf.pitch_deg:+.1f}", color="w", fontsize=9)

    comb_strip = np.vstack([tr.strip_l["s_comb"].T[::-1], np.zeros((3, len(tr.s_mm))), tr.strip_r["s_comb"].T[::-1]])
    axes[0, 2].imshow(comb_strip, cmap="magma", vmin=0, vmax=1.2, aspect="auto")
    na = len(tr.a_mm)
    xs = np.arange(len(tr.s_mm))
    for off, cs_c, pre_c in ((0, tr.cs_l, tr.pre_l), (na + 3, tr.cs_r, tr.pre_r)):
        axes[0, 2].plot(xs, off + (na - 1) - (cs_c - tr.a_mm[0]), color="#00f0ff", lw=1.5)
        axes[0, 2].plot(xs, off + (na - 1) - (pre_c - tr.a_mm[0]), color="#40ff60", lw=1.5)
    axes[0, 2].set_title("Rectified Rolandic strips (L top, R bot)", color="w", fontsize=9)
    axes[0, 2].axis("off")

    zs_m1 = np.where((seg == 3) | (seg == 4))[2]
    z_picks = [int(np.percentile(zs_m1, q)) for q in (25, 55, 82)] if zs_m1.size > 0 else [vol.shape[2] // 2] * 3

    for k, z in enumerate(z_picks):
        ax = axes[1, k]
        sl = np.rot90(vol[:, :, z])
        ax.imshow(sl, cmap="gray", vmin=bf.hu_par - 35, vmax=bf.hu_par + 45)
        ml = np.rot90(seg[:, :, z] == 3)
        mr = np.rot90(seg[:, :, z] == 4)
        if ml.any():
            ax.contour(ml, levels=[0.5], colors=["#ff4060"], linewidths=1.5)
        if mr.any():
            ax.contour(mr, levels=[0.5], colors=["#40a0ff"], linewidths=1.5)
        if teacher is not None:
            tl = np.rot90(teacher["m1_l"][:, :, z])
            tr_m = np.rot90(teacher["m1_r"][:, :, z])
            if tl.any():
                ax.contour(tl, levels=[0.5], colors=["#ffffff"], linewidths=1.0, linestyles="dashed")
            if tr_m.any():
                ax.contour(tr_m, levels=[0.5], colors=["#ffffff"], linewidths=1.0, linestyles="dashed")
        ax.set_title(f"Axial z={z} (red=L, blue=R" + (", white=teacher)" if teacher else ")"), color="w", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(out_png, dpi=105, facecolor="black")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Pure non-ML classical M1 motor cortex segmenter")
    ap.add_argument("scan", help="Input CT NIfTI (.nii.gz)")
    ap.add_argument("--out-seg", help="Optional output NIfTI label path (3=L, 4=R)")
    ap.add_argument("--out-png", help="Optional output QC PNG path")
    ap.add_argument("--no-dp", action="store_true", help="Disable sulcal DP (pure 3-axis landmark baseline)")
    ap.add_argument("--no-geodesic", action="store_true", help="Disable 3D geodesic cortical competition")
    args = ap.parse_args()

    vol, aff, sp = G.load_ct_canonical(args.scan)
    cfg = M1ClassicalConfig(use_sulcal_dp=not args.no_dp, use_geodesic_3d=not args.no_geodesic)
    seg, bf, dome, tr, stats = segment_m1_classical(vol, aff, sp, cfg)
    print(json.dumps(stats, indent=2))
    if args.out_seg:
        nib.save(nib.Nifti1Image(seg, aff), args.out_seg)
    if args.out_png:
        render_qc_png(vol, aff, seg, bf, dome, tr, args.out_png, title=os.path.basename(args.scan))


if __name__ == "__main__":
    main()
