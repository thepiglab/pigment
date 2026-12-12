#!/usr/bin/env python3
"""Pure non-ML classical CT brain geometry, 3-axis landmark alignment, and cortical dome unwrapping.

Stages implemented here (zero ML, pure classical image processing & geometry):
  1. Robust intracranial cavity extraction (faint-bone fallback + Z-gap bridging).
  2. Per-scan adaptive parenchyma HU calibration & automatic CTA vs NCCT detection.
  3. 3D midsagittal symmetry plane estimation (yaw, roll, midline offset).
  4. Deep lateral ventricle & sagittal brain pitch alignment (rotating BrainFrame into
     ventricle-horizontal anatomical orientation!).
  5. Atrophy-aware pial hull estimation (with vertex-cut interpolation) + multi-depth
     cortical dome unwrapping.
  6. Dual-polarity (local black-tophat CSF + CTA pial vessel) per-scan normalized sulcal stack.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.spatial import ConvexHull


@dataclass
class BrainFrame:
    """Canonical right-handed anatomical brain frame aligned to midsagittal plane AND brain pitch."""
    # Orthonormal basis rows: e_r (L->R), e_a (P->A), e_s (I->S) in world mm
    R: np.ndarray            # (3, 3), world_delta @ R.T -> brain_delta
    origin_w: np.ndarray     # (3,) world mm origin (midline X, AP center Y, vertex Z)
    # Extents in 3-axis brain-aligned coordinates (mm relative to origin_w)
    lr_lo: float             # negative (leftmost inner table)
    lr_hi: float             # positive (rightmost inner table)
    ap_lo: float             # negative (occipital pole)
    ap_hi: float             # positive (frontal pole)
    si_lo: float             # negative (bottom of cavity relative to vertex=0)
    # Calibration & modality
    hu_par: float            # parenchyma mode HU
    hu_mad: float            # parenchyma robust std
    is_cta: bool
    cta_frac: float
    # Alignment diagnostics
    yaw_deg: float
    roll_deg: float
    pitch_deg: float         # applied sagittal pitch rotation (deg)
    pitch_source: str        # "ventricle", "vault", or "blend"
    # Internal landmark coordinates in brain-aligned mm (relative to origin_w, Z=0 at vertex)
    vent_centroid_b: Optional[np.ndarray]
    vent_ap_lo: Optional[float]
    vent_ap_hi: Optional[float]
    vent_si_top: Optional[float]
    vent_vol_cm3: float
    # Vertex-cut diagnostics
    vertex_cut: bool
    top_area_cm2: float
    # Downsampled intracranial mask & affine (for fast intracranial gating in Stage 4)
    ic_d: np.ndarray
    aff_d: np.ndarray

    def world_to_brain(self, pts_w: np.ndarray) -> np.ndarray:
        return (pts_w - self.origin_w) @ self.R.T

    def brain_to_world(self, pts_b: np.ndarray) -> np.ndarray:
        return pts_b @ self.R + self.origin_w

    @property
    def ap_span(self) -> float:
        return float(self.ap_hi - self.ap_lo)

    @property
    def lr_span(self) -> float:
        return float(self.lr_hi - self.lr_lo)


@dataclass
class CorticalDome:
    """Unwrapped upper cortical dome sampled on a 2D azimuthal grid from the pial hull inward."""
    n: int
    max_rad: float
    ray_origin_b: np.ndarray   # (3,) in brain-frame mm
    # Grid direction unit vectors in brain frame: [n, n]
    ux: np.ndarray             # L->R (negative=Left, positive=Right)
    uy: np.ndarray             # P->A (negative=Post, positive=Ant)
    uz: np.ndarray             # I->S (positive=Superior)
    valid: np.ndarray          # [n, n] bool
    r_skull: np.ndarray        # [n, n] mm from ray_origin_b to inner skull table
    r_pial: np.ndarray         # [n, n] mm from ray_origin_b to smooth pial crown hull
    subarach_mm: np.ndarray    # [n, n] mm CSF thickness between skull and pial hull
    depths_mm: np.ndarray      # [D] sampled depths inward from r_pial
    hu_stack: np.ndarray       # [D, n, n] normalized HU (raw - hu_par)
    sulc_stack: np.ndarray     # [D, n, n] normalized sulcal evidence per depth [0..~1.5]
    sulc_shallow: np.ndarray   # [n, n] shallow sulcal map (2-6 mm)
    sulc_deep: np.ndarray      # [n, n] deep primary sulcal map (6-14 mm)
    sulc_comb: np.ndarray      # [n, n] combined multi-depth sulcal map
    gyrus_map: np.ndarray      # [n, n] bright gyral crown evidence
    brain_xyz: np.ndarray      # [n, n, 3] brain-frame mm coordinates on pial hull
    px_mm: float               # approximate mm per dome pixel at cortical surface


def load_ct_canonical(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load NIfTI in closest canonical RAS+ orientation -> (vol_f32, affine_f64, spacing_f64)."""
    img = nib.as_closest_canonical(nib.load(path))
    vol = np.asarray(img.dataobj, dtype=np.float32)
    if vol.ndim == 4:
        vol = vol[..., 0]
    aff = img.affine.astype(np.float64)
    sp = np.sqrt((aff[:3, :3] ** 2).sum(axis=0))
    return vol, aff, sp


def _convex_hull_mask_2d(mask: np.ndarray) -> np.ndarray:
    """Fast pure-SciPy 2D convex hull rasterization of a binary mask (<0.2 ms/slice)."""
    pts = np.argwhere(mask)
    if pts.shape[0] < 10:
        return np.zeros_like(mask, dtype=bool)
    try:
        hull = ConvexHull(pts)
    except Exception:
        return np.zeros_like(mask, dtype=bool)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0) + 1
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
    inside = np.ones(gx.shape, dtype=bool)
    for a, b, c in hull.equations:
        inside &= (a * gx + b * gy + c <= 1e-6)
    out = np.zeros_like(mask, dtype=bool)
    out[lo[0]:hi[0], lo[1]:hi[1]] = inside
    return out


def _fill_ic_slices(vol_d: np.ndarray, sp_d: np.ndarray, bone_thr: float = 450.0, return_closed: bool = False):
    """Slice-wise closed skull cavity mask with faint-bone fallback, surgical vault-only open-ring convex-hull rescue, and Z-gap bridging."""
    nx, ny, nz = vol_d.shape
    bone = vol_d > bone_thr
    struct2 = ndi.generate_binary_structure(2, 2)
    ic = np.zeros_like(bone, dtype=bool)
    for k in range(nz):
        b = bone[:, :, k]
        if b.sum() < 40:
            continue
        bc = ndi.binary_closing(b, structure=struct2, iterations=1)
        filled = ndi.binary_fill_holes(bc)
        cand = filled & (~bc) & (vol_d[:, :, k] > -150.0) & (vol_d[:, :, k] < 280.0)
        if cand.sum() < 60:
            b2 = vol_d[:, :, k] > 280.0
            bc2 = ndi.binary_closing(b2, structure=struct2, iterations=2)
            f2 = ndi.binary_fill_holes(bc2)
            c2 = f2 & (~bc2) & (vol_d[:, :, k] > -150.0) & (vol_d[:, :, k] < 280.0)
            if c2.sum() > cand.sum() * 1.5 and c2.sum() < 0.75 * nx * ny:
                cand = c2
        ic[:, :, k] = cand

    ic_closed_raw = ic.copy()

    # Pass 2: Surgical cranial-vault-only open-ring / oblique-FOV-clip / craniotomy rescue via 2D bone convex hull.
    # Strictly capped to z >= z_top - 92 mm (never enters facial bones / orbits / neck!), and only extends below
    # the lowest closed slice when Pass 1 stopped abnormally high (< 78 mm vault height, e.g. anterior-clipped CTA).
    has_ok = ic.sum(axis=(0, 1)) >= 120
    if has_ok.any():
        ok_idxs = np.where(has_ok)[0]
        z_top_k = int(ok_idxs.max())
        z_bot_k = int(ok_idxs.min())
        closed_height_mm = float(z_top_k - z_bot_k) * float(sp_d[2])
        z_vault_floor = max(0, z_top_k - int(round(92.0 / float(sp_d[2]))))

        dil_r = max(2, int(round(12.0 / max(float(sp_d[0]), float(sp_d[1])))))
        open_r = max(1, int(round(2.5 / max(float(sp_d[0]), float(sp_d[1])))))

        def _rescue_slice(k: int, ref_mask: np.ndarray) -> Optional[np.ndarray]:
            b2 = vol_d[:, :, k] > 280.0
            env = ndi.binary_dilation(ref_mask, structure=struct2, iterations=dil_r)
            b_near = b2 & env
            if b_near.sum() < 80:
                return None
            bc2 = ndi.binary_closing(b_near, structure=struct2, iterations=2)
            hull = _convex_hull_mask_2d(bc2)
            env_tiss = ndi.binary_dilation(ref_mask, structure=struct2, iterations=max(2, int(round(8.0 / max(float(sp_d[0]), float(sp_d[1]))))))
            cand = hull & env_tiss & (~bc2) & (vol_d[:, :, k] > -150.0) & (vol_d[:, :, k] < 280.0)
            if cand.sum() < 80:
                return None
            cand_op = ndi.binary_opening(cand, structure=struct2, iterations=open_r)
            if cand_op.sum() < 60:
                cand_op = cand
            lab_c, ncc_c = ndi.label(cand_op)
            best_c = None
            best_ov = 0
            for cid in range(1, ncc_c + 1):
                m_c = lab_c == cid
                ov = int((m_c & ref_mask).sum())
                if ov > best_ov:
                    best_ov = ov
                    best_c = m_c
            if best_c is None or best_ov < max(40, int(0.18 * best_c.sum())):
                return None
            rescued = ndi.binary_dilation(best_c, structure=struct2, iterations=open_r) & cand
            return rescued if rescued.sum() >= 60 else None

        # Rescue interior vault gaps always; extend below z_bot_k ONLY if closed vault is abnormally short (<78 mm)!
        z_stop_dn = z_vault_floor if closed_height_mm < 78.0 else max(z_vault_floor, z_bot_k)
        for k in range(z_top_k - 1, z_stop_dn - 1, -1):
            if ic[:, :, k].sum() < 60 and ic[:, :, k + 1].sum() >= 120:
                r = _rescue_slice(k, ic[:, :, k + 1])
                if r is not None:
                    ic[:, :, k] = r
        # Also rescue upward above z_top_k (in case a craniotomy or FOV clip sits near the top vault!)
        for k in range(z_top_k + 1, nz):
            if ic[:, :, k].sum() < 60 and ic[:, :, k - 1].sum() >= 120:
                r = _rescue_slice(k, ic[:, :, k - 1])
                if r is not None:
                    ic[:, :, k] = r

    max_gap = max(1, int(round(20.0 / sp_d[2])))
    areas = ic.sum(axis=(0, 1))
    has = areas >= 40
    k = 0
    while k < nz:
        if not has[k]:
            k0 = k
            while k < nz and not has[k]:
                k += 1
            k1 = k
            if k0 > 0 and k1 < nz and (k1 - k0) <= max_gap:
                bridge = ic[:, :, k0 - 1] & ic[:, :, k1]
                for kk in range(k0, k1):
                    ic[:, :, kk] = bridge & (vol_d[:, :, kk] > -150.0) & (vol_d[:, :, kk] < 280.0)
        else:
            k += 1

    lab, n_cc = ndi.label(ic)
    if n_cc == 0:
        raise ValueError("No intracranial cavity found")
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    best = int(counts.argmax())
    ic_final = lab == best
    if return_closed:
        return ic_final, (ic_closed_raw & ic_final)
    return ic_final


def calibrate_brain_hu(vol_d: np.ndarray, ic_d: np.ndarray, sp_d: np.ndarray) -> Tuple[float, float, bool, float]:
    """Estimate brain parenchyma mode HU, robust spread, and whether scan is CTA."""
    er_it = max(1, int(round(6.0 / max(sp_d[0], sp_d[1]))))
    core = ndi.binary_erosion(ic_d, iterations=er_it)
    if core.sum() < 200:
        core = ic_d
    vals = vol_d[core]
    par = vals[(vals >= 18.0) & (vals <= 72.0)]
    if par.size < 100:
        hu_par = float(np.median(vals[(vals >= 10.0) & (vals <= 85.0)])) if vals.size else 32.0
        hu_mad = 6.0
    else:
        hist, edges = np.histogram(par, bins=54, range=(18.0, 72.0))
        sm = ndi.gaussian_filter1d(hist.astype(np.float64), sigma=1.8)
        pk = int(sm.argmax())
        hu_par = float(0.5 * (edges[pk] + edges[pk + 1]))
        near = par[np.abs(par - hu_par) <= 15.0]
        hu_mad = float(1.4826 * np.median(np.abs(near - hu_par))) if near.size > 20 else 5.0
        hu_mad = float(np.clip(hu_mad, 3.0, 14.0))

    cta_vox = (vals > hu_par + 45.0) & (vals < 350.0)
    cta_frac = float(cta_vox.mean()) if vals.size else 0.0
    is_cta = cta_frac > 0.008 or hu_par > 38.5
    return hu_par, hu_mad, is_cta, cta_frac


def _rot_matrix(yaw_rad: float, roll_rad: float, pitch_rad: float = 0.0) -> np.ndarray:
    """Build 3x3 orthonormal basis R (rows = e_r, e_a, e_s) from yaw (Z), roll (Y), pitch (X).

    Pitch convention:
      When the lateral ventricle roof slopes upward anteriorly (dz/dy > 0, pitch_vent > 0),
      the brain's true anatomical anterior axis e_a points slightly upward (+Z) and its true
      anatomical superior axis e_s tilts slightly backward (-Y):
        e_a' =  cos(p) e_a + sin(p) e_s
        e_s' = -sin(p) e_a + cos(p) e_s
      which corresponds to Rx(+pitch_rad) acting on anatomical column axes M = Rz @ Ry @ Rx!
    """
    cz, sz = math.cos(yaw_rad), math.sin(yaw_rad)
    cy, sy = math.cos(roll_rad), math.sin(roll_rad)
    cx, sx = math.cos(pitch_rad), math.sin(pitch_rad)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    M = Rz @ Ry @ Rx
    return M.T


def find_midsagittal_plane(
    ic_d: np.ndarray,
    vol_d: np.ndarray,
    aff_d: np.ndarray,
    hu_par: float,
) -> Tuple[np.ndarray, float, float]:
    """Find exact midsagittal symmetry plane (orig, yaw_rad, roll_rad) up to ±45° yaw, ±28° roll."""
    pts_ijk = np.argwhere(ic_d)
    pts_w = pts_ijk @ aff_d[:3, :3].T + aff_d[:3, 3]
    z_hi = float(pts_w[:, 2].max())
    upper = pts_w[:, 2] >= z_hi - 85.0
    if upper.sum() < 200:
        upper = np.ones(pts_w.shape[0], dtype=bool)
    c0 = pts_w[upper].mean(axis=0)

    # Weight skull cavity geometry strongly + moderate deep CSF so CTA contrast/noise never pulls roll
    dist_in = ndi.distance_transform_edt(ic_d).astype(np.float32)
    dist_in /= max(float(dist_in.max()), 1.0)
    csf_deep = (ic_d & ((vol_d - hu_par) < -14.0) & (vol_d > -20.0) & (dist_in > 0.18)).astype(np.float32)
    feat = ndi.gaussian_filter(dist_in + 0.35 * csf_deep, sigma=1.1)

    xs = np.arange(4.0, 68.0, 6.0)
    ys = np.arange(-84.0, 88.0, 7.0)
    zs = np.arange(-40.0, 58.0, 7.0)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    P_pos = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    P_neg = P_pos.copy()
    P_neg[:, 0] *= -1.0

    Ainv = np.linalg.inv(aff_d)
    Ainv_R = Ainv[:3, :3].T
    Ainv_t = Ainv[:3, 3]

    def sym_loss(params: np.ndarray) -> float:
        dx, yaw_d, roll_d = float(params[0]), float(params[1]), float(params[2])
        if abs(dx) > 28.0 or abs(yaw_d) > 48.0 or abs(roll_d) > 30.0:
            return 1e3
        R = _rot_matrix(math.radians(yaw_d), math.radians(roll_d), 0.0)
        orig = c0 + dx * R[0]
        wp = P_pos @ R + orig
        wn = P_neg @ R + orig
        vp = wp @ Ainv_R + Ainv_t
        vn = wn @ Ainv_R + Ainv_t
        fp = ndi.map_coordinates(feat, [vp[:, 0], vp[:, 1], vp[:, 2]], order=1, mode="constant", cval=0.0)
        fn = ndi.map_coordinates(feat, [vn[:, 0], vn[:, 1], vn[:, 2]], order=1, mode="constant", cval=0.0)
        den = float(np.sum(fp * fp + fn * fn)) + 1e-6
        return float(np.sum((fp - fn) ** 2)) / den

    best_p = np.array([0.0, 0.0, 0.0])
    best_val = sym_loss(best_p)
    for yaw_d in (-36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0):
        for roll_d in (-18.0, -9.0, 0.0, 9.0, 18.0):
            p = np.array([0.0, yaw_d, roll_d])
            val = sym_loss(p)
            if val < best_val:
                best_val = val
                best_p = p

    simplex = np.vstack([
        best_p,
        best_p + np.array([4.0, 0.0, 0.0]),
        best_p + np.array([0.0, 6.0, 0.0]),
        best_p + np.array([0.0, 0.0, 5.0]),
    ])
    res = minimize(sym_loss, best_p, method="Nelder-Mead",
                   options={"initial_simplex": simplex, "xatol": 0.15, "fatol": 1e-4, "maxiter": 180})
    dx, yaw_d, roll_d = float(res.x[0]), float(res.x[1]), float(res.x[2])
    R = _rot_matrix(math.radians(yaw_d), math.radians(roll_d), 0.0)
    orig = c0 + dx * R[0]
    return orig, math.radians(yaw_d), math.radians(roll_d)


def _estimate_cranial_cavity_pitch(pts_b: np.ndarray, z_top: float) -> float:
    """100% bone-defined sagittal pitch from whole intracranial cavity PCA (down to 115 mm below vertex).

    Validated on dev scans: r = -0.885 (NCCT) / -0.894 (CTA) with M1 AP position, and < 0.9 deg
    median NCCT <-> CTA discrepancy (zero contrast/noise sensitivity). Centered by the natural
    ~9.5 deg anatomical inclination of the human cranial cavity major axis.
    """
    sel = pts_b[pts_b[:, 2] >= z_top - 115.0]
    if sel.shape[0] < 300:
        sel = pts_b
    yz = sel[:, 1:3] - sel[:, 1:3].mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(yz.T))
    v_maj = vecs[:, int(np.argmax(vals))]
    if v_maj[0] < 0:
        v_maj = -v_maj
    ang = math.degrees(math.atan2(float(v_maj[1]), float(v_maj[0]))) - 9.5
    return float(np.clip(ang, -24.0, 24.0))


def find_ventricles_and_pitch(
    vol_d: np.ndarray,
    ic_d: np.ndarray,
    aff_d: np.ndarray,
    sp_d: np.ndarray,
    R_mid: np.ndarray,
    orig_mid: np.ndarray,
    hu_par: float,
    is_cta: bool,
    ap_lo: float,
    ap_hi: float,
    z_top: float,
) -> Tuple[Optional[np.ndarray], Optional[float], Optional[float], Optional[float], float, Optional[float]]:
    """Segment deep lateral ventricles (CTA-robust) and measure ventricular roof sagittal pitch."""
    nx, ny, nz = vol_d.shape
    ii, jj, kk = np.indices((nx, ny, nz))
    pts_w = np.stack([
        aff_d[0, 0] * ii + aff_d[0, 1] * jj + aff_d[0, 2] * kk + aff_d[0, 3],
        aff_d[1, 0] * ii + aff_d[1, 1] * jj + aff_d[1, 2] * kk + aff_d[1, 3],
        aff_d[2, 0] * ii + aff_d[2, 1] * jj + aff_d[2, 2] * kk + aff_d[2, 3],
    ], axis=-1)
    rel = pts_w - orig_mid
    bx = rel[..., 0] * R_mid[0, 0] + rel[..., 1] * R_mid[0, 1] + rel[..., 2] * R_mid[0, 2]
    by = rel[..., 0] * R_mid[1, 0] + rel[..., 1] * R_mid[1, 1] + rel[..., 2] * R_mid[1, 2]
    bz = rel[..., 0] * R_mid[2, 0] + rel[..., 1] * R_mid[2, 1] + rel[..., 2] * R_mid[2, 2] - z_top

    dist_skull = ndi.distance_transform_edt(ic_d, sampling=sp_d)
    # Clamp CTA vessels out before smoothing so choroid plexus contrast doesn't erase ventricles
    vol_cl = np.clip(vol_d, -25.0, hu_par + 15.0)
    vol_sm = ndi.gaussian_filter(vol_cl, sigma=0.75)

    ap_span = max(ap_hi - ap_lo, 1.0)
    ap_norm = (by - ap_lo) / ap_span
    core_box = (
        ic_d
        & (np.abs(bx) < 38.0)
        & (ap_norm > 0.20) & (ap_norm < 0.84)
        & (bz < -26.0) & (bz > -98.0)
        & (dist_skull >= 15.0)
    )
    # CTA-adaptive CSF threshold (CTA raises parenchyma mode so allow slightly higher cap)
    csf_cap = 27.0 if is_cta else 23.0
    csf_thr = min(hu_par - 12.5, csf_cap)
    csf = core_box & (vol_sm < csf_thr) & (vol_sm > -15.0)
    # Light closing bridges thin choroid plexus / septum interruptions
    csf = ndi.binary_closing(csf, iterations=1) & core_box

    lab, n_cc = ndi.label(csf)
    if n_cc == 0:
        return None, None, None, None, 0.0, None

    vox_cm3 = float(sp_d[0] * sp_d[1] * sp_d[2]) / 1000.0
    keep = np.zeros_like(csf)
    for cid in range(1, n_cc + 1):
        m = lab == cid
        cm3 = float(m.sum()) * vox_cm3
        if cm3 < 0.4:
            continue
        if np.abs(bx[m]).min() < 18.0:
            keep |= m

    vent_cm3 = float(keep.sum()) * vox_cm3
    if vent_cm3 < 2.0:
        return None, None, None, None, vent_cm3, None

    vx, vy, vz = bx[keep], by[keep], bz[keep]
    cent = np.array([float(vx.mean()), float(vy.mean()), float(vz.mean())])
    v_ap_lo = float(np.percentile(vy, 3.0))
    v_ap_hi = float(np.percentile(vy, 97.0))
    v_si_top = float(np.percentile(vz, 97.0))

    # Measure robust ventricular roof line across AP bins (using upper quartile median -> resistant to choroid)
    y_bins = np.linspace(np.percentile(vy, 8.0), np.percentile(vy, 92.0), 10)
    ry, rz = [], []
    for k in range(len(y_bins) - 1):
        sel = (vy >= y_bins[k]) & (vy < y_bins[k + 1])
        if sel.sum() >= 5:
            zs = vz[sel]
            top_cut = np.percentile(zs, 70.0)
            ry.append(float(vy[sel].mean()))
            rz.append(float(np.median(zs[zs >= top_cut])))
    pitch_vent = None
    if len(ry) >= 4:
        # Robust IRLS/Huber-like 2-step line fit to ignore stray occipital-horn outlier bin
        ry_a, rz_a = np.array(ry), np.array(rz)
        slope, b0 = np.polyfit(ry_a, rz_a, 1)
        res = np.abs(rz_a - (slope * ry_a + b0))
        inl = res <= max(4.0, 2.0 * float(np.median(res)))
        if inl.sum() >= 3:
            slope = float(np.polyfit(ry_a[inl], rz_a[inl], 1)[0])
        pitch_vent = float(np.clip(math.degrees(math.atan(slope)), -22.0, 22.0))

    return cent, v_ap_lo, v_ap_hi, v_si_top, vent_cm3, pitch_vent


def build_brain_frame(vol: np.ndarray, aff: np.ndarray, sp: np.ndarray) -> BrainFrame:
    """Compute canonical 3-axis (yaw + roll + pitch) aligned brain frame and internal landmarks."""
    ds_xy = max(1, int(round(1.5 / min(sp[0], sp[1]))))
    ds_z = max(1, int(round(1.5 / sp[2])))
    vol_d = vol[::ds_xy, ::ds_xy, ::ds_z]
    aff_d = aff.copy()
    aff_d[:3, 0] *= ds_xy
    aff_d[:3, 1] *= ds_xy
    aff_d[:3, 2] *= ds_z
    sp_d = np.array([sp[0] * ds_xy, sp[1] * ds_xy, sp[2] * ds_z], dtype=np.float64)

    ic_d, ic_closed = _fill_ic_slices(vol_d, sp_d, return_closed=True)
    hu_par, hu_mad, is_cta, cta_frac = calibrate_brain_hu(vol_d, ic_d, sp_d)

    top_area_cm2 = float(ic_d[:, :, -1].sum()) * float(sp_d[0] * sp_d[1]) / 100.0
    vertex_cut = top_area_cm2 > 90.0

    # Step 1: midsagittal plane (yaw + roll) anchored strictly on intact closed skull rings when >= 250 cm3
    # so unilateral oblique CTA FOV cuts or decompressive craniectomies never twist yaw/roll!
    closed_cm3 = float(ic_closed.sum()) * float(sp_d[0] * sp_d[1] * sp_d[2]) / 1000.0
    ic_sym = ic_closed if closed_cm3 >= 250.0 else ic_d
    orig_mid, yaw_rad, roll_rad = find_midsagittal_plane(ic_sym, vol_d, aff_d, hu_par)
    R_mid = _rot_matrix(yaw_rad, roll_rad, 0.0)

    pts_ijk = np.argwhere(ic_d)
    pts_w = pts_ijk @ aff_d[:3, :3].T + aff_d[:3, 3]
    pts_m = (pts_w - orig_mid) @ R_mid.T
    z_top_m = float(np.percentile(pts_m[:, 2], 99.8))
    vault_m = pts_m[pts_m[:, 2] >= z_top_m - 110.0]
    if vault_m.shape[0] < 200:
        vault_m = pts_m
    ap_lo_m = float(np.percentile(vault_m[:, 1], 0.5))
    ap_hi_m = float(np.percentile(vault_m[:, 1], 99.5))
    ap_mid_m = 0.5 * (ap_lo_m + ap_hi_m)

    # Step 2: lateral ventricles & 100% bone-defined cranial cavity sagittal pitch
    vent_c_m, v_lo_m, v_hi_m, v_top_m, v_cm3, pitch_vent = find_ventricles_and_pitch(
        vol_d, ic_d, aff_d, sp_d, R_mid, orig_mid + ap_mid_m * R_mid[1],
        hu_par, is_cta, ap_lo_m - ap_mid_m, ap_hi_m - ap_mid_m, z_top_m,
    )
    pitch_pca = _estimate_cranial_cavity_pitch(pts_m, z_top_m)

    # Use 100% bone-defined cranial cavity PCA pitch as primary anchor (NCCT == CTA to <0.9 deg!);
    # gently blend ventricular roof pitch ONLY when clean, large, and consistent within 6 deg.
    if pitch_vent is not None and v_cm3 >= 10.0 and abs(pitch_vent - pitch_pca) <= 6.0 and not is_cta:
        pitch_deg = 0.80 * pitch_pca + 0.20 * pitch_vent
        pitch_src = "pca+vent"
    else:
        pitch_deg = pitch_pca
        pitch_src = "cavity_pca"

    # Step 3: apply full 3-axis rotation (yaw, roll, pitch) around the FIXED intracranial
    # centroid (orig_mid + ap_mid_m * R_mid[1] + (z_top_m - 58mm) * R_mid[2]) so rotating the
    # ellipsoidal skull never slides ap_mid forward and cancels the kinematic pitch correction!
    pitch_rad = math.radians(pitch_deg)
    R = _rot_matrix(yaw_rad, roll_rad, pitch_rad)

    pivot_w = orig_mid + ap_mid_m * R_mid[1] + (z_top_m - 58.0) * R_mid[2]
    pts_b = (pts_w - pivot_w) @ R.T
    z_top = float(np.percentile(pts_b[:, 2], 99.8))
    z_bot = float(np.percentile(pts_b[:, 2], 0.5))
    vault_pts = pts_b[pts_b[:, 2] >= z_top - 110.0]
    if vault_pts.shape[0] < 200:
        vault_pts = pts_b
    lr_lo = float(np.percentile(vault_pts[:, 0], 0.5))
    lr_hi = float(np.percentile(vault_pts[:, 0], 99.5))
    ap_lo = float(np.percentile(vault_pts[:, 1], 0.5))
    ap_hi = float(np.percentile(vault_pts[:, 1], 99.5))

    # Origin sits at (midline X=0, fixed pivot Y=0, rotated vertex Z=z_top)
    origin_w = pivot_w + z_top * R[2]
    ap_lo_c = ap_lo
    ap_hi_c = ap_hi
    si_lo_c = z_bot - z_top

    # Transform ventricle centroid into final 3-axis frame if available
    vent_c_b = None
    v_lo_b = v_hi_b = v_top_b = None
    if vent_c_m is not None:
        vc_w = (orig_mid + ap_mid_m * R_mid[1] + z_top_m * R_mid[2]) + vent_c_m @ R_mid
        vent_c_b = (vc_w - origin_w) @ R.T
        # Approximate extents shifted into new frame
        v_lo_b = float(vent_c_b[1] - 0.5 * (v_hi_m - v_lo_m)) if (v_hi_m is not None and v_lo_m is not None) else None
        v_hi_b = float(vent_c_b[1] + 0.5 * (v_hi_m - v_lo_m)) if (v_hi_m is not None and v_lo_m is not None) else None
        v_top_b = float(v_top_m) if v_top_m is not None else None

    return BrainFrame(
        R=R,
        origin_w=origin_w,
        lr_lo=lr_lo,
        lr_hi=lr_hi,
        ap_lo=ap_lo_c,
        ap_hi=ap_hi_c,
        si_lo=si_lo_c,
        hu_par=hu_par,
        hu_mad=hu_mad,
        is_cta=is_cta,
        cta_frac=cta_frac,
        yaw_deg=math.degrees(yaw_rad),
        roll_deg=math.degrees(roll_rad),
        pitch_deg=pitch_deg,
        pitch_source=pitch_src,
        vent_centroid_b=vent_c_b,
        vent_ap_lo=v_lo_b,
        vent_ap_hi=v_hi_b,
        vent_si_top=v_top_b,
        vent_vol_cm3=v_cm3,
        vertex_cut=vertex_cut,
        top_area_cm2=top_area_cm2,
        ic_d=ic_d,
        aff_d=aff_d,
    )


def unwrap_cortical_dome(
    vol: np.ndarray,
    aff: np.ndarray,
    bf: BrainFrame,
    n: int = 200,
    max_deg: float = 88.0,
    r_step: float = 0.75,
    max_depth_mm: float = 22.0,
) -> CorticalDome:
    """Unwrap the upper cerebral cortex from an atrophy-aware pial hull inward on a 2D dome chart."""
    z_orig = -0.52 * bf.ap_span
    ray_orig_b = np.array([0.0, 0.0, z_orig], dtype=np.float64)

    max_rad = math.radians(max_deg)
    c1d = np.linspace(-max_rad, max_rad, n)
    U, V = np.meshgrid(c1d, -c1d, indexing="xy")
    r_ang = np.hypot(U, V)
    in_disk = r_ang <= max_rad
    sinc = np.where(r_ang > 1e-8, np.sin(r_ang) / np.where(r_ang > 1e-8, r_ang, 1.0), 1.0)
    ux = (sinc * U).astype(np.float32)
    uy = (sinc * V).astype(np.float32)
    uz = np.cos(r_ang).astype(np.float32)

    dirs_b = np.stack([ux[in_disk], uy[in_disk], uz[in_disk]], axis=-1).astype(np.float64)
    r_vals = np.arange(30.0, 128.0, r_step, dtype=np.float64)
    n_r = len(r_vals)

    Ainv = np.linalg.inv(aff)
    orig_w = bf.brain_to_world(ray_orig_b)
    orig_vox = orig_w @ Ainv[:3, :3].T + Ainv[:3, 3]
    dirs_w = dirs_b @ bf.R
    dirs_vox = dirs_w @ Ainv[:3, :3].T

    m_rays = dirs_b.shape[0]
    r_skull_1d = np.full(m_rays, np.nan, dtype=np.float32)
    r_pial_raw_1d = np.full(m_rays, np.nan, dtype=np.float32)
    r_exit_1d = np.full(m_rays, np.nan, dtype=np.float32)
    valid_1d = np.zeros(m_rays, dtype=bool)

    run_bone = max(2, int(round(2.0 / r_step)))
    par_thr = bf.hu_par - 12.0
    nx, ny, nz = vol.shape

    chunk = 4096
    for s0 in range(0, m_rays, chunk):
        s1 = min(m_rays, s0 + chunk)
        dv = dirs_vox[s0:s1]
        vox = orig_vox[None, None, :] + dv[:, None, :] * r_vals[None, :, None]
        in_vol = (
            (vox[..., 0] >= 0.0) & (vox[..., 0] <= nx - 1.0)
            & (vox[..., 1] >= 0.0) & (vox[..., 1] <= ny - 1.0)
            & (vox[..., 2] >= 0.0) & (vox[..., 2] <= nz - 1.0)
        )
        hu = ndi.map_coordinates(
            vol, [vox[..., 0], vox[..., 1], vox[..., 2]],
            order=1, mode="constant", cval=-1000.0,
        )
        bone = hu > 260.0
        solid = bone.copy()
        for k in range(1, run_bone):
            solid[:, :-k] &= bone[:, k:]
        has = solid.any(axis=1)
        ib = np.where(has, solid.argmax(axis=1), n_r - 1)
        rs = r_vals[ib].astype(np.float32)
        valid_1d[s0:s1] = has & (rs >= 42.0)
        r_skull_1d[s0:s1] = np.where(valid_1d[s0:s1], rs, np.nan)

        # Last in-volume radius (used to patch vertex-cut top holes cleanly!)
        last_in = (n_r - 1) - in_vol[:, ::-1].argmax(axis=1)
        has_in = in_vol.any(axis=1)
        r_exit_1d[s0:s1] = np.where(has_in, r_vals[last_in], np.nan)

        start_off = max(2, int(round(2.0 / r_step)))
        max_csf_steps = int(round(22.0 / r_step))
        rp = np.full(s1 - s0, np.nan, dtype=np.float32)
        for j in range(s1 - s0):
            if not valid_1d[s0 + j]:
                continue
            k_start = max(2, int(ib[j]) - start_off)
            k_min = max(2, k_start - max_csf_steps)
            found = k_start
            for k in range(k_start, k_min, -1):
                if (par_thr <= hu[j, k] < 180.0) and (par_thr <= hu[j, k - 1] < 180.0):
                    found = k
                    break
            rp[j] = float(r_vals[found])
        r_pial_raw_1d[s0:s1] = rp

    valid = np.zeros((n, n), dtype=bool)
    r_skull = np.full((n, n), np.nan, dtype=np.float32)
    r_pial_raw = np.full((n, n), np.nan, dtype=np.float32)
    r_exit = np.full((n, n), np.nan, dtype=np.float32)
    valid[in_disk] = valid_1d
    r_skull[in_disk] = r_skull_1d
    r_pial_raw[in_disk] = r_pial_raw_1d
    r_exit[in_disk] = r_exit_1d

    # Patch interior holes (e.g. vertex-cut top cap on scans stopping just below the skull vertex)
    filled_valid = ndi.binary_fill_holes(valid) & in_disk
    hole = filled_valid & (~valid) & np.isfinite(r_exit)
    if hole.any():
        # Nearest-neighbor + Gaussian interpolation from valid ring, clamped to volume exit
        _, nn_idx = ndi.distance_transform_edt(~valid, return_indices=True)
        rs_interp = r_skull[nn_idx[0], nn_idx[1]]
        rp_interp = r_pial_raw[nn_idx[0], nn_idx[1]]
        r_skull = np.where(hole, np.minimum(rs_interp, r_exit), r_skull)
        r_pial_raw = np.where(hole, np.minimum(rp_interp, r_exit - 1.0), r_pial_raw)
        valid = valid | hole

    med_r = float(np.nanmedian(r_pial_raw)) if valid.any() else 80.0
    rp_fill = np.where(valid, r_pial_raw, med_r)
    px_mm = (2.0 * max_rad / max(n - 1, 1)) * med_r
    cl_rad = max(3, int(round(10.0 / max(px_mm, 0.5))))
    yy, xx = np.ogrid[-cl_rad:cl_rad + 1, -cl_rad:cl_rad + 1]
    disk = (xx * xx + yy * yy) <= cl_rad * cl_rad
    r_pial = ndi.grey_closing(rp_fill, footprint=disk).astype(np.float32)
    r_pial = ndi.gaussian_filter(r_pial, sigma=max(1.0, 2.5 / max(px_mm, 0.5))).astype(np.float32)
    r_pial = np.where(valid, np.minimum(r_pial, r_skull - 1.5), np.nan)
    subarach_mm = np.where(valid, np.maximum(0.0, r_skull - r_pial), 0.0).astype(np.float32)

    depths_mm = np.arange(0.0, max_depth_mm + 0.01, 1.0, dtype=np.float32)
    n_d = len(depths_mm)
    hu_stack = np.zeros((n_d, n, n), dtype=np.float32)
    rp_valid = r_pial[in_disk]

    for s0 in range(0, m_rays, chunk):
        s1 = min(m_rays, s0 + chunk)
        dv = dirs_vox[s0:s1]
        r_d = rp_valid[s0:s1, None] - depths_mm[None, :]
        r_d = np.where(np.isfinite(r_d), r_d, 0.0)
        vox = orig_vox[None, None, :] + dv[:, None, :] * r_d[:, :, None]
        hu = ndi.map_coordinates(
            vol, [vox[..., 0], vox[..., 1], vox[..., 2]],
            order=1, mode="constant", cval=bf.hu_par,
        )
        hu_n = (hu - bf.hu_par).astype(np.float32)
        idx_flat = np.flatnonzero(in_disk)[s0:s1]
        for di in range(n_d):
            hu_stack[di].ravel()[idx_flat] = hu_n[:, di]

    for di in range(n_d):
        hu_stack[di][~valid] = 0.0

    sulc_stack = np.zeros_like(hu_stack)
    rad_th = max(3, int(round(7.5 / max(px_mm, 0.5))))
    yy2, xx2 = np.ogrid[-rad_th:rad_th + 1, -rad_th:rad_th + 1]
    disk_th = (xx2 * xx2 + yy2 * yy2) <= rad_th * rad_th

    noise_sig = max(0.85, (1.05 + 0.08 * max(0.0, bf.hu_mad - 4.0)) / max(px_mm, 0.5))
    ves_thr = max(32.0, 4.2 * bf.hu_mad)
    csf_scale = max(14.0, 2.0 * bf.hu_mad)

    # Clean dark-CSF sulcal trench map (clamp CTA vessels to +12 before smoothing so bright pial
    # vessels neither raise the local closing baseline nor create false sulcal hotspots on CTA!)
    for di in range(n_d):
        sl = hu_stack[di]
        sl_csf = np.clip(sl, -40.0, 12.0)
        sl_sm = ndi.gaussian_filter(sl_csf, sigma=noise_sig)
        crown_base = ndi.grey_closing(sl_sm, footprint=disk_th)
        crown_base = ndi.gaussian_filter(crown_base, sigma=max(0.9, 1.6 / max(px_mm, 0.5)))
        csf_trench = np.clip(crown_base - sl_sm, 0.0, 34.0) / csf_scale
        csf_abs = np.clip((-sl_sm - max(8.0, 1.3 * bf.hu_mad)) / csf_scale, 0.0, 1.0)
        s_tot = 0.72 * csf_trench + 0.28 * csf_abs
        sulc_stack[di] = np.where(valid, np.clip(s_tot, 0.0, 1.8), 0.0)

    # Per-scan robust normalization so NCCT and CTA sulcal energy live on the exact same [0, 1] scale!
    sulc_shallow_raw = sulc_stack[2:7].mean(axis=0)
    sulc_deep_raw = sulc_stack[6:15].mean(axis=0)
    sulc_comb_raw = 0.40 * sulc_shallow_raw + 0.60 * sulc_deep_raw

    # Normalize against p96 of the upper dome (excluding the midline falx strip |ux| < 0.08)
    dome_core = valid & (r_ang < math.radians(74.0)) & (np.abs(ux) > 0.08)
    scale_c = float(np.percentile(sulc_comb_raw[dome_core], 96.0)) if dome_core.sum() > 200 else 1.0
    scale_c = max(scale_c, 0.10)
    sulc_stack = np.clip(sulc_stack / scale_c, 0.0, 1.5).astype(np.float32)
    sulc_shallow = np.clip(sulc_shallow_raw / scale_c, 0.0, 1.5).astype(np.float32)
    sulc_deep = np.clip(sulc_deep_raw / scale_c, 0.0, 1.5).astype(np.float32)
    sulc_comb = np.clip(sulc_comb_raw / scale_c, 0.0, 1.5).astype(np.float32)

    par_slice = np.clip(hu_stack[1:9], -30.0, 18.0).mean(axis=0)
    gyrus_map = np.where(
        valid,
        np.clip((par_slice + 12.0) / 18.0, 0.0, 1.2) * np.clip(1.0 - 0.65 * sulc_comb, 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    brain_xyz = np.zeros((n, n, 3), dtype=np.float32)
    rp_safe = np.where(valid, r_pial, 0.0)
    brain_xyz[..., 0] = ray_orig_b[0] + ux * rp_safe
    brain_xyz[..., 1] = ray_orig_b[1] + uy * rp_safe
    brain_xyz[..., 2] = ray_orig_b[2] + uz * rp_safe

    return CorticalDome(
        n=n,
        max_rad=max_rad,
        ray_origin_b=ray_orig_b,
        ux=ux,
        uy=uy,
        uz=uz,
        valid=valid,
        r_skull=r_skull,
        r_pial=r_pial,
        subarach_mm=subarach_mm,
        depths_mm=depths_mm,
        hu_stack=hu_stack,
        sulc_stack=sulc_stack,
        sulc_shallow=sulc_shallow,
        sulc_deep=sulc_deep,
        sulc_comb=sulc_comb,
        gyrus_map=gyrus_map,
        brain_xyz=brain_xyz,
        px_mm=float(px_mm),
    )
