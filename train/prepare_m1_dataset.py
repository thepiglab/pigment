#!/usr/bin/env python3
"""Prepare canonical skull-box CT/CTA training volumes + MRI SynthSeg consensus M1 targets.

Mirrors the Rust/WASM `m1` module (tools/mma/src/m1.rs) step for step:
  - Downsampled (~1.2 mm) bone (>450 HU) -> 3D closing (2 iters) -> slice-wise 2D hole fill
    -> intracranial cavity (-120 < HU < 280) -> largest 3D 6-connected component.
  - Canonical box in world RAS+ mm, anchored at the VERTEX: left-right and front-back extent
    of the cavity within 80 mm of its top (+ 6 mm pad), top = cavity top + 6 mm, height =
    0.62 x the front-back extent. The lower end of the cavity mask is unreliable (thin
    temporal bone opens the per-slice contours) and the motor cortex lives in the upper
    part of the head, so nothing below that is used. Removes gantry tilt, neck FOV and
    slice-thickness differences.
  - "Master" grid of 128x160x96 voxels over the box (~1.15 mm). Every master voxel is the
    MEAN of kx*ky*kz trilinear sub-samples of the native scan (k = ceil(master voxel size /
    native spacing), at most 4 per axis), so thin-slice scans are area-averaged instead of
    point-sampled. Two channels: brain window 0..80 HU and wide window -50..250 HU.
  - The brain window is shifted by the scan's own parenchyma level (`brain_hu_shift`):
    contrast-enhanced scans can sit 20-40 HU above a plain CT, which would saturate it.
  - Target: consensus of the paired DWI + ADC SynthSeg-robust 2.0 precentral gyrus
    (label 1024 / 2024 cortex + the gyral white-matter crown within <= 5 mm that is closer
    to precentral cortex than to any other cortical parcel), sampled on the master grid,
    weighted by the SynthSeg QC scores (a teacher below QC 0.62 is left out).
    More teacher folders can be averaged in (`--teacher-dir`, `--teacher-weight`), e.g.
    SynthSeg run on the NCCT and CTA themselves. That was tried and is not the default:
    labels derived from the CT image carry errors the network can learn from the same
    image, and its agreement with the MRI teachers dropped (README, "Finding the motor
    cortex"). The CT teachers are kept as an independent check instead.

  - The postcentral gyrus (1022 / 2022) is built the same way and stored as an auxiliary
    target, so the network has to tell the two gyri apart explicitly.

Training volumes are stored with a margin around the box (16 master voxels on every side,
40 below: 160x192x152), so that train-time rotations / shifts sample real anatomy.

Output per scan: <sub>_<ncct|cta>.npz with
  m    uint8 [2, 160, 192, 152]  master channels incl. margin (0..255)
  y    uint8 [4, 160, 192, 152]  soft targets: M1 left, M1 right, S1 left, S1 right (0..255)
  lo_w, hi_w  float32 [3]        world corners of the box itself (mm, RAS+)
  hu_shift    float32            HU subtracted before the brain window
"""
import argparse
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

MASTER_SHAPE = (128, 160, 96)  # (nx = L->R, ny = P->A, nz = I->S)
PAD_MM = 6.0
TOP_SLAB_MM = 80.0  # cavity voxels this close to the vertex define the in-plane extent
Z_FRAC = 0.62  # box height as a fraction of its front-back extent
BRAIN_REF_HU = 27.0  # typical median of a plain CT measured by `brain_hu_shift`
MARGIN_LO = (16, 16, 40)  # extra master voxels stored around the box (left/back/below ...
MARGIN_HI = (16, 16, 16)  # ... and right/front/above) for train-time augmentation
MAX_SUB = 4
BRIDGE_MAX_GAP_MM = 20.0  # unfilled slices between two filled parts of the cavity are closed up to this height
BRIDGE_MIN_RISE_MM = 6.0  # ... and the closed cavity is used if its top is this much higher (or its lower end this much lower)
TOP_CAP_MM = 4.0
SKULL_TOP_K = 50  # the k-th highest bone voxel (downsampled grid) marks the top of the skull
PIECE_MIN_FRAC = 0.2  # the box hangs from the highest piece of the cavity that is at least this share of the largest
BONE_HU = 450.0  # the skull ring of each slice is looked for at this threshold ...
FAINT_BONE_HU = (350.0, 250.0)  # ... and at these in slices where it leaks (faint bone)
SKULL_GAP_OK_MM = 15.0  # cavity top further than this under the top of the bone: look for leaks
SKULL_GAP_MAX_MM = 30.0  # a whole skull: the cavity begins at most this far under the top of the bone ...
SLAB_MIN_CM3 = 150.0  # ... and holds at least this much within TOP_SLAB_MM of its top
VERTEX_CUT_TOP_AREA_CM2 = 90.0  # cavity cross-section at its top above this: the scan stops below the vertex
MIN_TEACHER_QC = 0.62


def _top_piece(mask, zw):
    """Of the connected pieces of `mask` that hold at least PIECE_MIN_FRAC of the largest
    one's voxels, the one that reaches highest (`zw` = world z of every voxel)."""
    lab, n = ndi.label(mask)
    if n == 0:
        return None
    ids = np.arange(1, n + 1)
    sz = ndi.sum(mask, lab, ids)
    big = ids[sz >= PIECE_MIN_FRAC * sz.max()]
    tops = ndi.maximum(zw, lab, big)
    best = 0
    for i in range(1, len(big)):  # ties: the larger piece, then the first one
        if (tops[i], sz[big[i] - 1]) > (tops[best], sz[big[best] - 1]):
            best = i
    return lab == big[best]


def bridge_slice_gaps(cav, ok, max_gap):
    """Voxels of `ok` that sit, along z, between two cavity voxels with at most `max_gap`
    non-cavity voxels between them."""
    nz = cav.shape[2]
    idx = np.arange(nz)
    below = np.maximum.accumulate(np.where(cav, idx, -1), axis=2)
    above = np.minimum.accumulate(np.where(cav, idx, 2 * nz + max_gap)[:, :, ::-1], axis=2)[:, :, ::-1]
    return ok & ~cav & (below >= 0) & (above < nz) & (above - below - 1 <= max_gap)


def _ring_cavity(bone, in_hu):
    """Soft tissue inside the closed bone ring of every slice -> (cavity, soft tissue)."""
    bone_cl = ndi.binary_closing(bone, iterations=2)
    filled = np.zeros_like(bone_cl)
    for z in range(bone_cl.shape[2]):
        filled[:, :, z] = ndi.binary_fill_holes(bone_cl[:, :, z])
    soft = ~bone_cl & in_hu
    return filled & soft, soft


def find_ic_box(v, A, sp, info=None, debug=None):
    """Same steps as Rust `find_ic_box`: returns the world box corners (lo_w, hi_w).
    With a dict as `info`, also reports `top_area_cm2`, `vertex_cut`, `bridged`, `faint_bone`,
    `skull_gap_mm`, `slab_cm3`, `piece_mm` and `below_mm`; a dict as `debug` receives the masks
    for pictures."""
    # Every count and comparison below is kept off the values a regular slice spacing lands on
    # (0.501 instead of 0.5, 1e-3 slices, a quarter slice `q`): two programs that decode the
    # same header with slightly different rounding must still take the same decisions.
    ds_xy = max(1, int(np.floor(1.2 / min(sp[0], sp[1]) + 0.501)))
    ds_z = max(1, int(np.floor(1.2 / sp[2] + 0.501)))
    vd = v[::ds_xy, ::ds_xy, ::ds_z]
    bone = vd > BONE_HU
    if bone.sum() < 500:
        raise ValueError(f"Insufficient skull bone: {int(bone.sum())}")
    in_hu = (vd > -120.0) & (vd < 280.0)
    dz = float(sp[2]) * ds_z
    q = 0.25 * dz
    max_gap = max(1, int(np.floor(BRIDGE_MAX_GAP_MM / dz + 1e-3)))
    n_slab = max(1, int(np.ceil(TOP_SLAB_MM / dz - 1e-3)))

    def world_pts(mask):
        ijk_d = np.argwhere(mask).astype(np.float64)
        ijk = np.column_stack([ijk_d[:, 0] * ds_xy, ijk_d[:, 1] * ds_xy, ijk_d[:, 2] * ds_z])
        return (A @ np.c_[ijk, np.ones(len(ijk))].T)[:3].T

    gi, gj, gk = np.ogrid[:vd.shape[0], :vd.shape[1], :vd.shape[2]]
    zw = A[2, 0] * (gi * ds_xy) + A[2, 1] * (gj * ds_xy) + A[2, 2] * (gk * ds_z) + A[2, 3]

    def hang(cav, soft):
        """The piece of the cavity the box hangs from -> (mask, world points, top z, bridged)."""
        ic = _top_piece(cav, zw)
        if ic is None:
            return None
        pts_w = world_pts(ic)
        z_top, z_bot = pts_w[:, 2].max(), pts_w[:, 2].min()
        # A slice whose skull ring leaks is not filled at all, which cuts the cavity into slabs.
        # Close such gaps along z, and take the result if it reaches clearly higher, or if the
        # piece ended inside the slab the box is measured on and now goes on below.
        extra = bridge_slice_gaps(cav, soft, max_gap)
        bridged = False
        if extra.any():
            ic2 = _top_piece(cav | extra, zw)
            pts2 = world_pts(ic2)
            top2, bot2 = pts2[:, 2].max(), pts2[:, 2].min()
            if top2 > z_top + BRIDGE_MIN_RISE_MM - q or (
                    top2 > z_top - q and z_top - z_bot < TOP_SLAB_MM - q and bot2 < z_bot - BRIDGE_MIN_RISE_MM + q):
                ic, pts_w, z_top, bridged = ic2, pts2, top2, True
        return ic, pts_w, z_top, bridged

    zb = world_pts(bone)[:, 2]
    k = min(SKULL_TOP_K, zb.size)
    skull_top = float(np.partition(zb, zb.size - k)[zb.size - k])

    def leaky(cav, got):
        """Does the cavity end well under the top of the bone, or does a slice within
        TOP_SLAB_MM of its top hold less than half of what the slice above it holds?"""
        ic, _pts, z_top, _bridged = got
        if skull_top - z_top > SKULL_GAP_OK_MM + q:
            return True
        area = cav.sum(axis=(0, 1))
        k_top = int(np.nonzero(ic.any(axis=(0, 1)))[0].max())
        a = area[max(0, k_top - n_slab + 1):k_top + 1]
        return bool((2 * a[:-1] < a[1:]).any())

    cav, soft = _ring_cavity(bone, in_hu)
    got = hang(cav, soft)
    # Faint bone (old age, thick slices, soft kernels): where the ring leaks at 450 HU it is
    # often closed at a lower threshold. Only looked at when the cavity shows a leak, and a
    # slice is only replaced when the lower threshold fills more than twice as much of it.
    faint = False
    slice_hu = np.full(vd.shape[2], BONE_HU)
    if debug is not None:
        debug.update(first=got and got[0].copy(), cav450=cav.copy())
    if got is None or leaky(cav, got):
        for thr in FAINT_BONE_HU:
            cav_t, soft_t = _ring_cavity(vd > thr, in_hu)
            use = cav_t.sum(axis=(0, 1)) > 2 * cav.sum(axis=(0, 1))
            if use.any():
                cav[:, :, use], soft[:, :, use] = cav_t[:, :, use], soft_t[:, :, use]
                slice_hu[use] = thr
                faint = True
        if faint:
            got = hang(cav, soft)
    if got is None:
        raise ValueError("No intracranial component found")
    ic, pts_w, z_top, bridged = got
    if debug is not None:
        debug.update(ic=ic, cav=cav, vd=vd, ds=(ds_xy, ds_z), slice_hu=slice_hu, skull_top=skull_top, z_top=float(z_top))
    if ic.sum() < 200:
        raise ValueError(f"IC too small: {int(ic.sum())}")

    slab = pts_w[pts_w[:, 2] >= z_top - TOP_SLAB_MM - q]
    # Is this the inside of a whole skull? It must begin right under the top of the bone and
    # fill the slab below its top; a large bone defect (craniectomy) breaks one or the other.
    skull_gap = skull_top - float(z_top)
    slab_cm3 = len(slab) * float(sp[0] * ds_xy * sp[1] * ds_xy * dz) / 1000.0
    piece_mm = float(z_top - pts_w[:, 2].min())  # height of the piece, and how far the scan goes on under it
    below_mm = float(pts_w[:, 2].min() - zw.min())
    if info is not None:
        info.update(skull_gap_mm=skull_gap, slab_cm3=slab_cm3, faint_bone=faint, piece_mm=piece_mm, below_mm=below_mm)
    if skull_gap > SKULL_GAP_MAX_MM + q or slab_cm3 < SLAB_MIN_CM3:
        raise ValueError(f"the inside of the skull was not found: the closed space begins {skull_gap:.0f} mm under the top "
                         f"of the bone and holds {slab_cm3:.0f} cm3 (large bone defect, or not a head CT?)")
    lo_w = np.array([slab[:, 0].min() - PAD_MM, slab[:, 1].min() - PAD_MM, 0.0])
    hi_w = np.array([slab[:, 0].max() + PAD_MM, slab[:, 1].max() + PAD_MM, z_top + PAD_MM])
    lo_w[2] = hi_w[2] - Z_FRAC * (hi_w[1] - lo_w[1])
    if info is not None:
        # how wide the cavity still is where it ends: near 0 under a vertex, most of a brain
        # section when the scan stops lower
        prof = ic.sum(axis=(0, 1))
        k_top = int(np.nonzero(prof)[0].max())
        n_cap = max(1, int(np.ceil(TOP_CAP_MM / dz - 1e-3)))
        area = float(prof[max(0, k_top - n_cap + 1):k_top + 1].max()) * float(sp[0] * ds_xy * sp[1] * ds_xy) / 100.0
        info.update(top_area_cm2=area, vertex_cut=bool(area > VERTEX_CUT_TOP_AREA_CM2), bridged=bridged)
    return lo_w, hi_w


def brain_hu_shift(v, A, lo_w, hi_w):
    """Median HU of the brain in the middle of the box, minus `BRAIN_REF_HU` (same as Rust `brain_hu_shift`)."""
    n = (32, 40, 24)
    frac = ((0.2, 0.8), (0.2, 0.8), (0.25, 0.85))
    axes = [
        lo_w[a] + (frac[a][0] + (np.arange(n[a]) + 0.5) / n[a] * (frac[a][1] - frac[a][0])) * (hi_w[a] - lo_w[a])
        for a in range(3)
    ]
    vx, vy, vz = np.broadcast_arrays(*world_to_vox(np.linalg.inv(A), *axes))
    hu = ndi.map_coordinates(v, [vx, vy, vz], order=1, mode="constant", cval=-1000.0)
    sel = hu[(hu > 0.0) & (hu < 120.0)]
    if sel.size < 500:
        return 0.0
    return float(np.clip(np.median(sel) - BRAIN_REF_HU, -15.0, 70.0))


def sub_counts(sp, lo_w, hi_w, shape=MASTER_SHAPE):
    """Sub-samples per master voxel and axis (same rule as Rust `master_sub_counts`)."""
    ks = []
    for a in range(3):
        mv = (hi_w[a] - lo_w[a]) / shape[a]
        ks.append(int(min(MAX_SUB, max(1, np.ceil(mv / sp[a] - 1e-6)))))
    return ks


def world_axes(lo_w, hi_w, shape, k=(1, 1, 1), j=(0, 0, 0)):
    """World coordinates of sub-sample j (of k per axis) of every voxel along each axis."""
    out = []
    for a in range(3):
        u = (np.arange(shape[a], dtype=np.float64) + (j[a] + 0.5) / k[a]) / shape[a]
        out.append(lo_w[a] + u * (hi_w[a] - lo_w[a]))
    return out


def world_to_vox(Ainv, wx, wy, wz):
    WX, WY, WZ = np.meshgrid(wx, wy, wz, indexing="ij", sparse=True)
    return [Ainv[r, 0] * WX + Ainv[r, 1] * WY + Ainv[r, 2] * WZ + Ainv[r, 3] for r in range(3)]


def sample_master(v, A, sp, lo_w, hi_w, shape=MASTER_SHAPE, hu_shift=0.0):
    """Area-averaged 2-channel master grid, float32 [2, *shape] in 0..1."""
    Ainv = np.linalg.inv(A)
    ks = sub_counts(sp, lo_w, hi_w, shape)
    acc = np.zeros((2,) + tuple(shape), dtype=np.float32)
    for jx in range(ks[0]):
        for jy in range(ks[1]):
            for jz in range(ks[2]):
                wx, wy, wz = world_axes(lo_w, hi_w, shape, ks, (jx, jy, jz))
                vx, vy, vz = world_to_vox(Ainv, wx, wy, wz)
                vx, vy, vz = np.broadcast_arrays(vx, vy, vz)
                hu = ndi.map_coordinates(v, [vx, vy, vz], order=1, mode="constant", cval=-1000.0)
                acc[0] += np.clip(hu - hu_shift, 0.0, 80.0) / 80.0
                acc[1] += (np.clip(hu, -50.0, 250.0) + 50.0) / 300.0
    acc /= float(ks[0] * ks[1] * ks[2])
    return acc, ks


GYRI = (  # name, cortex label, white-matter label, cortex label range of that hemisphere
    ("M1_L", 1024, 2, 1000, 2000),
    ("M1_R", 2024, 41, 2000, 3000),
    ("S1_L", 1022, 2, 1000, 2000),
    ("S1_R", 2022, 41, 2000, 3000),
)


def build_solid_gyri_1mm(seg_img):
    """Solid gyrus masks (cortex + <= 5 mm gyral white-matter crown) for the four `GYRI`."""
    can = nib.as_closest_canonical(seg_img)
    s = np.asarray(can.dataobj, dtype=np.int32)
    sp = np.sqrt((can.affine[:3, :3] ** 2).sum(0))
    masks = []
    for name, ctx_id, wm_id, lo_ctx, hi_ctx in GYRI:
        ctx = s == ctx_id
        if ctx.sum() < 1500:
            if name.startswith("M1"):
                return None, None
            masks.append(None)
            continue
        other_ctx = (s >= lo_ctx) & (s < hi_ctx) & (s != ctx_id)
        wm = s == wm_id
        ijk = np.argwhere(ctx)
        pad = np.ceil(8.0 / sp).astype(int)
        lo = np.maximum(ijk.min(0) - pad, 0)
        hi = np.minimum(ijk.max(0) + pad + 1, s.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        d_own = ndi.distance_transform_edt(~ctx[sl], sampling=sp)
        d_oth = ndi.distance_transform_edt(~other_ctx[sl], sampling=sp)
        crown_wm = wm[sl] & (d_own <= 5.0) & (d_own < d_oth)
        # keep the crop only: (offset, float32 block)
        masks.append((lo, (ctx[sl] | crown_wm).astype(np.float32)))
    return masks, can.affine.astype(np.float64)


def sample_mask_world(mask, A_seg, wx, wy, wz):
    """Trilinear sample of a cropped mask `(offset, block)` at world grid points."""
    if mask is None:
        return np.zeros((len(wx), len(wy), len(wz)), dtype=np.float32)
    lo, block = mask
    vx, vy, vz = world_to_vox(np.linalg.inv(A_seg), wx, wy, wz)
    vx, vy, vz = np.broadcast_arrays(vx - lo[0], vy - lo[1], vz - lo[2])
    return ndi.map_coordinates(block, [vx, vy, vz], order=1, mode="constant", cval=0.0).astype(np.float32)


TEACHER_MODS = ("dwi", "adc", "ncct", "cta")  # SynthSeg ran on: the follow-up MRI (two maps), the CT scans themselves


def _dirs(teacher_dirs):
    return [teacher_dirs] if isinstance(teacher_dirs, str) else list(teacher_dirs)


def load_qc_map(teacher_dirs):
    qc = {}
    for teacher_dir in _dirs(teacher_dirs):
        for p in sorted(glob.glob(os.path.join(teacher_dir, "qc_shard_*.csv"))):
            with open(p) as fp:
                fp.readline()
                for line in fp:
                    parts = line.strip().split(",")
                    if len(parts) >= 9:
                        try:
                            qc[parts[0]] = float(np.mean([float(x) for x in parts[1:9]]))
                        except ValueError:
                            pass
    return qc


def load_teachers(sub, teacher_dirs, qc_map, mod_weight=None):
    """Every usable teacher of a subject: (name, weight = QC score x `mod_weight[name]`, masks, affine)."""
    out = []
    for teacher_dir in _dirs(teacher_dirs):
        for mod in TEACHER_MODS:
            seg_path = os.path.join(teacher_dir, "segs", f"{sub}_{mod}_synthseg.nii.gz")
            if not os.path.exists(seg_path):
                continue
            qscore = qc_map.get(f"{sub}_{mod}", 0.75)
            w = qscore * (mod_weight or {}).get(mod, 1.0)
            if qscore < MIN_TEACHER_QC or w <= 0.0:
                continue
            masks, A_seg = build_solid_gyri_1mm(nib.load(seg_path))
            if masks is not None:
                out.append((mod, w, masks, A_seg))
    return out


def consensus_target(teachers, wx, wy, wz):
    """Weighted mean of the teachers' solid masks on a world grid -> (y [4, ...], DWI-ADC agreement on M1)."""
    shape = (len(wx), len(wy), len(wz))
    num = np.zeros((len(GYRI),) + shape, dtype=np.float32)
    per = {}
    w_tot = 0.0
    for mod, w, masks, A_seg in teachers:
        ms = [sample_mask_world(mk, A_seg, wx, wy, wz) for mk in masks]
        per[mod] = (ms[0] >= 0.5, ms[1] >= 0.5)
        for c, mc in enumerate(ms):
            num[c] += w * mc
        w_tot += w
    y = np.clip(num / w_tot, 0.0, 1.0)
    s = y.sum(0)
    over = s > 1.0
    if over.any():
        y[:, over] /= s[over]
    agree = None
    if "dwi" in per and "adc" in per:
        agree = []
        for c in range(2):
            a, b = per["dwi"][c], per["adc"][c]
            agree.append(float(2.0 * (a & b).sum() / max(1, a.sum() + b.sum())))
    return y, agree


def with_margin(lo_w, hi_w, shape=MASTER_SHAPE):
    """World corners and shape of the box grown by the storage margins."""
    mv = (hi_w - lo_w) / np.array(shape, dtype=np.float64)
    lo_p = lo_w - np.array(MARGIN_LO) * mv
    hi_p = hi_w + np.array(MARGIN_HI) * mv
    return lo_p, hi_p, tuple(n + a + b for n, a, b in zip(shape, MARGIN_LO, MARGIN_HI))


def box_slices(shape=MASTER_SHAPE):
    """Index of the box itself inside a stored (margin-padded) volume."""
    return tuple(slice(a, a + n) for n, a in zip(shape, MARGIN_LO))


def ct_candidates(isles_root, sub):
    return [
        ("ncct", os.path.join(isles_root, "raw_data", sub, "ses-01", f"{sub}_ses-01_ncct.nii.gz")),
        ("cta", os.path.join(isles_root, "derivatives", sub, "ses-01", f"{sub}_ses-01_space-ncct_cta.nii.gz")),
    ]


def load_ct(path):
    img = nib.as_closest_canonical(nib.load(path))
    v = np.asarray(img.dataobj, dtype=np.float32)
    if v.ndim == 4:
        v = v[..., 0]
    A = img.affine.astype(np.float64)
    sp = np.sqrt((A[:3, :3] ** 2).sum(0))
    return v, A, sp


def process_subject(args_tuple):
    sub, isles_root, teacher_dir, out_dir, qc_map, mod_weight = args_tuple
    teachers = load_teachers(sub, teacher_dir, qc_map, mod_weight)
    if not teachers:
        return {"sub": sub, "status": "skip_no_teacher"}

    w_tot = sum(q for _m, q, _k, _a in teachers)
    teacher_cm3 = [sum(q * float(mk[c][1].sum()) for _m, q, mk, _a in teachers) / w_tot / 1000.0 for c in range(2)]
    scans = {}
    for mod_ct, ct_path in ct_candidates(isles_root, sub):
        if not os.path.exists(ct_path):
            continue
        try:
            v, A, sp = load_ct(ct_path)
            box_info = {}
            lo_w, hi_w = find_ic_box(v, A, sp, box_info)
            shift = brain_hu_shift(v, A, lo_w, hi_w)
            lo_p, hi_p, shape_p = with_margin(lo_w, hi_w)
            m, ks = sample_master(v, A, sp, lo_p, hi_p, shape_p, shift)
            wx, wy, wz = world_axes(lo_p, hi_p, shape_p)
            y, agree = consensus_target(teachers, wx, wy, wz)
            mvox = float(np.prod((hi_w - lo_w) / np.array(MASTER_SHAPE))) / 1000.0
            np.savez_compressed(
                os.path.join(out_dir, f"{sub}_{mod_ct}.npz"),
                m=np.round(m * 255.0).astype(np.uint8),
                y=np.round(y * 255.0).astype(np.uint8),
                lo_w=lo_w.astype(np.float32),
                hi_w=hi_w.astype(np.float32),
                hu_shift=np.float32(shift),
            )
            in_box = [float((y[(c,) + box_slices()] >= 0.5).sum() * mvox) for c in range(2)]
            scans[mod_ct] = {
                "shape": list(v.shape),
                "spacing": [round(float(x), 3) for x in sp],
                "sub": ks,
                "box_mm": [round(float(x), 1) for x in (hi_w - lo_w)],
                "target_cm3": [round(float((y[c] >= 0.5).sum() * mvox), 2) for c in range(len(GYRI))],
                "teacher_agree": agree and [round(a, 3) for a in agree],
                "hu_shift": round(shift, 1),
                "top_area_cm2": round(box_info["top_area_cm2"], 1),
                "vertex_cut": box_info["vertex_cut"],
                "bridged": box_info["bridged"],
                "faint_bone": box_info["faint_bone"],
                "piece_mm": round(box_info["piece_mm"], 1),
                "skull_gap_mm": round(box_info["skull_gap_mm"], 1),
                "slab_cm3": round(box_info["slab_cm3"]),
                # share of the teacher's whole M1 that lies inside the box (low = vertex outside the scan)
                "m1_in_box": [round(in_box[c] / max(1e-6, teacher_cm3[c]), 3) for c in range(2)],
            }
        except Exception as e:  # noqa: BLE001 - one bad scan must not stop the run
            scans[mod_ct] = {"error": str(e)}
    return {
        "sub": sub,
        "status": "ok",
        "teachers": [(m, round(q, 3)) for m, q, _, _ in teachers],
        "scans": scans,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isles-root", default="")
    ap.add_argument("--teacher-dir", nargs="+", default=[], help="one or more teacher folders (segs/ + qc_shard_*.csv)")
    ap.add_argument("--teacher-weight", default="", help="weight of a teacher in the consensus, e.g. cta=0.5 (not named: 1; 0 leaves it out)")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--subjects", nargs="*", help="only these subject ids (e.g. sub-stroke0188)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    qc_map = load_qc_map(args.teacher_dir)
    subs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.isles_root, "derivatives", "sub-stroke*")))
    if args.subjects:
        subs = [s for s in subs if s in set(args.subjects)]
    print(f"Preparing M1 master-grid dataset for {len(subs)} subjects (qc entries={len(qc_map)}, workers={args.workers})", flush=True)

    t0 = time.time()
    mod_weight = {k: float(v) for k, v in (kv.split("=") for kv in args.teacher_weight.split(",") if kv)}
    tasks = [(s, args.isles_root, args.teacher_dir, args.out_dir, qc_map, mod_weight) for s in subs]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(process_subject, tasks):
            results.append(res)
            if len(results) % 20 == 0 or len(results) == len(subs):
                ok = sum(1 for r in results if r["status"] == "ok")
                print(f"  [{len(results)}/{len(subs)}] ok={ok} ({time.time()-t0:.1f}s)", flush=True)

    with open(os.path.join(args.out_dir, "manifest.json"), "w") as fp:
        json.dump(results, fp, indent=1)
    n_npz = len(glob.glob(os.path.join(args.out_dir, "*.npz")))
    print(f"Done in {time.time()-t0:.1f}s: {n_npz} .npz volumes -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
