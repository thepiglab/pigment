#!/usr/bin/env python3
"""Score and draw the native-resolution M1 masks written by the Rust `m1-seg` tool.

For every scan it compares `<stem>_m1_seg.nii.gz` (3 = left, 4 = right, the scan's own grid)
with the SynthSeg teacher consensus resampled onto that grid (the MRI teachers unless
`--teacher-dir` / `--teacher-weight` say otherwise), and optionally draws a picture sheet
(prediction filled, teacher M1 outlined in white, teacher S1 in yellow).

  m1-seg --weights W --out-dir OUT scan1.nii.gz ...
  python3 tools/m1/eval_m1_native.py --seg-dir OUT --out OUT/eval.json --sheets OUT/sheets \\
      --isles-root data/isles24/train --teacher-dir data/m1_synthseg/isles24_mri sub-stroke0188 ...

Scans without a teacher (e.g. any other head CT) can still be drawn: pass `--scan FILE`.
"""
import argparse
import json
import os

import matplotlib
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import prepare_m1_dataset as P  # noqa: E402


def teacher_on_grid(teachers, A, shape):
    """QC-weighted consensus of the teachers' solid masks on a native grid -> bool [4, *shape]."""
    num = np.zeros((4,) + tuple(shape), dtype=np.float32)
    w_tot = 0.0
    Ainv = np.linalg.inv(A)
    for _m, q, masks, A_seg in teachers:
        w_tot += q
        for c, mk in enumerate(masks):
            if mk is None:
                continue
            lo, block = mk
            # native-voxel bounding box of this mask's crop
            corners = np.array([[lo[0] + i * block.shape[0], lo[1] + j * block.shape[1], lo[2] + k * block.shape[2], 1.0]
                                for i in (0, 1) for j in (0, 1) for k in (0, 1)])
            nat = (Ainv @ A_seg @ corners.T)[:3].T
            b0 = np.clip(np.floor(nat.min(0)).astype(int) - 1, 0, shape)
            b1 = np.clip(np.ceil(nat.max(0)).astype(int) + 2, 0, shape)
            if np.any(b1 <= b0):
                continue
            ii = [np.arange(b0[a], b1[a], dtype=np.float64) for a in range(3)]
            T = np.linalg.inv(A_seg) @ A
            I, J, K = np.meshgrid(*ii, indexing="ij", sparse=True)
            v = [T[r, 0] * I + T[r, 1] * J + T[r, 2] * K + T[r, 3] - lo[r] for r in range(3)]
            v = np.broadcast_arrays(*v)
            num[c, b0[0]:b1[0], b0[1]:b1[1], b0[2]:b1[2]] += q * ndi.map_coordinates(block, v, order=1, mode="constant", cval=0.0)
    return (num / max(w_tot, 1e-6)) >= 0.5


def dice(a, b):
    return float(2.0 * (a & b).sum() / max(1, int(a.sum()) + int(b.sum())))


def surface_dists(a, b, sp):
    """(mean symmetric surface distance, 95th percentile surface distance) in mm between two
    masks on one grid, or None if either is empty."""
    if not (a.any() and b.any()):
        return None
    idx = np.argwhere(a | b)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = np.minimum(idx.max(0) + 3, a.shape)
    a = a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    b = b[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    sa = a & ~ndi.binary_erosion(a)
    sb = b & ~ndi.binary_erosion(b)
    da = ndi.distance_transform_edt(~sa, sampling=sp)  # distance to a's surface
    db = ndi.distance_transform_edt(~sb, sampling=sp)
    d = np.concatenate([db[sa], da[sb]])
    return float(d.mean()), float(np.percentile(d, 95))


def cross_scan_dice(seg_a, A_a, seg_b, A_b):
    """Dice (left, right) between two scans' masks of one patient, compared in world space on
    scan a's grid. Both scans share the patient frame (the CTA is registered to the NCCT)."""
    if not ((seg_a > 0).any() and (seg_b > 0).any()):
        return None
    T = np.linalg.inv(A_b) @ A_a  # a voxels -> b voxels
    ib = np.argwhere(seg_b > 0)
    cb = np.array([[x, y, z, 1.0] for x in (ib[:, 0].min(), ib[:, 0].max()) for y in (ib[:, 1].min(), ib[:, 1].max())
                   for z in (ib[:, 2].min(), ib[:, 2].max())])
    in_a = (np.linalg.inv(T) @ cb.T)[:3].T
    ia = np.argwhere(seg_a > 0)
    lo = np.floor(np.minimum(ia.min(0), in_a.min(0))).astype(int) - 2
    hi = np.ceil(np.maximum(ia.max(0), in_a.max(0))).astype(int) + 3
    lo = np.clip(lo, 0, seg_a.shape)
    hi = np.clip(hi, 0, seg_a.shape)
    I, J, K = np.meshgrid(*[np.arange(lo[a], hi[a], dtype=np.float64) for a in range(3)], indexing="ij", sparse=True)
    co = np.broadcast_arrays(*[T[r, 0] * I + T[r, 1] * J + T[r, 2] * K + T[r, 3] for r in range(3)])
    b_on_a = ndi.map_coordinates(seg_b, co, order=0, mode="constant", cval=0)
    a_crop = seg_a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    return [round(dice(a_crop == lab, b_on_a == lab), 4) for lab in (3, 4)]


def sheet(path, title, v, sp, seg, teacher, hu_shift=0.0):
    """Four axial, one coronal and two sagittal native slices through the predicted strip."""
    pl, pr = seg == 3, seg == 4
    any_m = pl | pr
    ref = any_m if any_m.any() else (teacher[0] | teacher[1] if teacher is not None else None)
    nx, ny, nz = v.shape
    if ref is not None and ref.any():
        idx = np.nonzero(ref)
        z0, z1 = int(idx[2].min()), int(idx[2].max())
        cy = int(np.median(idx[1]))
    else:
        z0, z1, cy = nz // 2, nz - 2, ny // 2

    def cx(mask, default):
        return int(np.median(np.nonzero(mask)[0])) if mask is not None and mask.any() else default

    cxl = cx(pl if pl.any() else (teacher[0] if teacher is not None else None), nx // 3)
    cxr = cx(pr if pr.any() else (teacher[1] if teacher is not None else None), 2 * nx // 3)
    zs = [int(round(z0 + f * (z1 - z0))) for f in (0.15, 0.4, 0.65, 0.9)]
    lo, hi = 8.0 + hu_shift, 62.0 + hu_shift

    fig, axes = plt.subplots(1, 7, figsize=(26, 4.4), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.15, 1.15, 1.15]})

    def draw(ax, img, masks, t_masks, aspect, name):
        ax.imshow(img.T, origin="lower", cmap="gray", vmin=lo, vmax=hi, aspect=aspect, interpolation="bilinear")
        ov = np.zeros(img.T.shape + (4,), dtype=np.float32)
        ov[masks[0].T] = (1.0, 0.2, 0.3, 0.42)
        ov[masks[1].T] = (0.3, 0.5, 1.0, 0.42)
        ax.imshow(ov, origin="lower", aspect=aspect, interpolation="nearest")
        if t_masks is not None:
            for c, col in ((0, "white"), (1, "white"), (2, "#ffd000"), (3, "#ffd000")):
                if t_masks[c].any():
                    ax.contour(t_masks[c].T.astype(np.float32), levels=[0.5], colors=[col], linewidths=0.7)
        ax.set_title(name, fontsize=8, color="w", pad=2)
        ax.axis("off")

    for i, z in enumerate(zs):
        t = None if teacher is None else teacher[:, :, :, z]
        draw(axes[i], v[:, :, z], (pl[:, :, z], pr[:, :, z]), t, sp[1] / sp[0], f"axial z={z} (patient left on the left, front up)")
    t = None if teacher is None else teacher[:, :, cy, :]
    draw(axes[4], v[:, cy, :], (pl[:, cy, :], pr[:, cy, :]), t, sp[2] / sp[0], f"coronal y={cy}")
    for j, (x, nm) in enumerate(((cxl, "LEFT"), (cxr, "RIGHT"))):
        t = None if teacher is None else teacher[:, x, :, :]
        draw(axes[5 + j], v[x, :, :], (pl[x, :, :], pr[x, :, :]), t, sp[2] / sp[1], f"sagittal {nm} x={x} (front on the right)")
    fig.suptitle(title, color="w", fontsize=10, y=0.995)
    plt.subplots_adjust(left=0.002, right=0.998, top=0.92, bottom=0.002, wspace=0.01)
    fig.savefig(path, dpi=80, facecolor="black")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg-dir", required=True)
    ap.add_argument("--isles-root", default="data/isles24/train")
    ap.add_argument("--teacher-dir", nargs="+", default=["data/m1_synthseg/isles24_mri"], help="one or more teacher folders (then put -- before the subjects)")
    ap.add_argument("--teacher-weight", default="", help="as in prepare_m1_dataset.py, e.g. cta=0 scores against the other teachers only")
    ap.add_argument("--out", help="metrics JSON")
    ap.add_argument("--sheets", help="directory for picture sheets")
    ap.add_argument("--scan", action="append", default=[], help="extra scan file without a teacher (drawn only)")
    ap.add_argument("subjects", nargs="*")
    args = ap.parse_args()

    if args.sheets:
        os.makedirs(args.sheets, exist_ok=True)
    qc = P.load_qc_map(args.teacher_dir)
    mod_weight = {k: float(v) for k, v in (kv.split("=") for kv in args.teacher_weight.split(",") if kv)}
    rows = []
    jobs = []
    for sub in args.subjects:
        for mod, path in P.ct_candidates(args.isles_root, sub):
            if os.path.exists(path):
                jobs.append((sub, mod, path))
    for path in args.scan:
        jobs.append((None, None, path))

    teachers_cache = {}
    prev = None  # the previous scan of the same subject, for the NCCT <-> CTA agreement
    pairs = []
    for sub, mod, path in jobs:
        stem = os.path.basename(path).replace(".nii.gz", "")
        seg_path = os.path.join(args.seg_dir, f"{stem}_m1_seg.nii.gz")
        if not os.path.exists(seg_path):
            rows.append({"scan": stem, "status": "no_seg"})
            continue
        v, A, sp = P.load_ct(path)
        seg = np.asarray(nib.as_closest_canonical(nib.load(seg_path)).dataobj).astype(np.uint8)
        teacher = None
        row = {"scan": stem, "status": "ok", "sub": sub, "mod": mod}
        vox_cm3 = float(np.prod(sp)) / 1000.0
        for key, lab in (("L", 3), ("R", 4)):
            row[f"cm3_{key}"] = round(float((seg == lab).sum()) * vox_cm3, 2)
        if sub is not None:
            if sub not in teachers_cache:
                teachers_cache = {sub: P.load_teachers(sub, args.teacher_dir, qc, mod_weight)}
            if teachers_cache[sub]:
                teacher = teacher_on_grid(teachers_cache[sub], A, v.shape)
                for c, (key, lab) in enumerate((("L", 3), ("R", 4))):
                    pm = seg == lab
                    row[f"dice_{key}"] = round(dice(pm, teacher[c]), 4)
                    row[f"in_s1_{key}"] = round(float((pm & teacher[c + 2]).sum() / max(1, int(pm.sum()))), 4)
                    row[f"teacher_cm3_{key}"] = round(float(teacher[c].sum()) * vox_cm3, 2)
                    if pm.any() and teacher[c].any():
                        d = (np.argwhere(pm).mean(0) - np.argwhere(teacher[c]).mean(0)) * sp
                        row[f"centroid_mm_{key}"] = round(float(np.linalg.norm(d)), 2)
                        sd = surface_dists(pm, teacher[c], sp)
                        row[f"assd_mm_{key}"], row[f"hd95_mm_{key}"] = round(sd[0], 2), round(sd[1], 2)
        if sub is not None and prev is not None and prev[0] == sub:
            xd = cross_scan_dice(prev[1], prev[2], seg, A)
            if xd is not None:
                row["cross_mod_dice_L"], row["cross_mod_dice_R"] = xd
                pairs.append(xd)
        prev = (sub, seg, A)
        shift = 0.0
        box = os.path.join(args.seg_dir, f"{stem}_m1_box.json")
        if os.path.exists(box):
            bj = json.load(open(box))
            shift = float(bj.get("hu_shift", 0.0))
            if "top_area_cm2" in bj:  # the runtime's "scan stops below the vertex" test
                row["top_area_cm2"], row["vertex_cut"], row["bridged"] = round(bj["top_area_cm2"], 1), bj["vertex_cut"], bj["bridged"]
        rows.append(row)
        if args.sheets:
            ttl = stem + "".join(f"  {k}={row[k]}" for k in ("dice_L", "dice_R", "cm3_L", "cm3_R", "in_s1_L", "in_s1_R") if k in row)
            sheet(os.path.join(args.sheets, f"{stem}.png"), ttl, v, sp, seg, teacher, shift)
        print(json.dumps(row), flush=True)

    ok = [r for r in rows if "dice_L" in r]
    if ok:
        d = np.array([[r["dice_L"], r["dice_R"]] for r in ok])
        summ = {"n_scans": len(ok), "dice_mean": float(d.mean()), "dice_median": float(np.median(d)),
                "dice_p10": float(np.percentile(d, 10)), "dice_min": float(d.min()),
                "in_s1": float(np.mean([[r["in_s1_L"], r["in_s1_R"]] for r in ok]))}
        for mod in ("ncct", "cta"):
            sel = [r for r in ok if r["mod"] == mod]
            if sel:
                summ[f"dice_{mod}"] = float(np.mean([[r["dice_L"], r["dice_R"]] for r in sel]))
        for k in ("assd_mm", "hd95_mm", "centroid_mm"):
            vals = [r[f"{k}_{side}"] for r in ok for side in "LR" if f"{k}_{side}" in r]
            if vals:
                summ[k] = float(np.mean(vals))
                summ[k + "_p90"] = float(np.percentile(vals, 90))
        cut = [r for r in ok if r.get("vertex_cut")]
        if any("vertex_cut" in r for r in ok):
            full = [r for r in ok if not r.get("vertex_cut")]
            summ["n_vertex_cut"] = len(cut)
            if full:
                summ["dice_mean_full_scans"] = float(np.mean([[r["dice_L"], r["dice_R"]] for r in full]))
                summ["dice_min_full_scans"] = float(np.min([[r["dice_L"], r["dice_R"]] for r in full]))
        if pairs:
            summ["cross_mod_dice_mean"] = float(np.mean(pairs))
            summ["cross_mod_dice_p10"] = float(np.percentile(pairs, 10))
            summ["cross_mod_pairs"] = len(pairs)
        print("SUMMARY", json.dumps(summ))
    else:
        summ = {}
    if args.out:
        with open(args.out, "w") as fp:
            json.dump({"summary": summ, "rows": rows}, fp, indent=1)


if __name__ == "__main__":
    main()
