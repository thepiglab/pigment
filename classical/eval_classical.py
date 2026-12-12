#!/usr/bin/env python3
"""Parallel CPU evaluator for the pure non-ML classical M1 motor cortex segmenter.

Supports strictly separated splits:
  --split dev  : 20 frozen dev subjects (40 scans) used for design & ablation
  --split test : 129 strictly held-out blind subjects (258 scans)
  --split all  : all 149 ISLES'24 subjects (298 scans)

Computes exact native-resolution Dice, ASSD, HD95, centroid error, in_s1 bleed,
predicted vs teacher volume (cm3), and same-subject NCCT <-> CTA Dice agreement.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as G
import segment_m1 as S
from dev_anatomy_audit import DEV_SUBJECTS, load_teacher_consensus


def surface_metrics(pred: np.ndarray, gt: np.ndarray, sp: np.ndarray):
    """Compute (assd_mm, hd95_mm, centroid_mm) on tight bounding box of pred | gt."""
    if not pred.any() or not gt.any():
        return 99.0, 99.0, 99.0
    union = pred | gt
    coords = np.argwhere(union)
    lo = np.maximum(coords.min(axis=0) - 2, 0)
    hi = np.minimum(coords.max(axis=0) + 3, pred.shape)
    p = pred[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    g = gt[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]

    # Surface voxels via 6-connected erosion
    st = ndi.generate_binary_structure(3, 1)
    sp_p = p & (~ndi.binary_erosion(p, structure=st))
    sp_g = g & (~ndi.binary_erosion(g, structure=st))
    if not sp_p.any():
        sp_p = p
    if not sp_g.any():
        sp_g = g

    dt_g = ndi.distance_transform_edt(~sp_g, sampling=sp)
    dt_p = ndi.distance_transform_edt(~sp_p, sampling=sp)
    d_p2g = dt_g[sp_p]
    d_g2p = dt_p[sp_g]
    all_d = np.concatenate([d_p2g, d_g2p])
    assd = float(0.5 * (d_p2g.mean() + d_g2p.mean()))
    hd95 = float(np.percentile(all_d, 95.0))

    cp = np.argwhere(p).mean(axis=0) * sp
    cg = np.argwhere(g).mean(axis=0) * sp
    cent = float(np.linalg.norm(cp - cg))
    return assd, hd95, cent


def eval_one(args):
    sub, mod, ct_path, teacher_dir, cfg_dict, save_qc_dir, save_seg_dir = args
    cfg = S.M1ClassicalConfig(**cfg_dict)
    try:
        vol, aff, sp = G.load_ct_canonical(ct_path)
        seg, bf, dome, tr, stats = S.segment_m1_classical(vol, aff, sp, cfg, left_id=3, right_id=4)
        teachers = load_teacher_consensus(sub, teacher_dir, vol.shape, aff)
        if teachers is None:
            return {"sub": sub, "mod": mod, "status": "no_teacher"}

        vox_cm3 = float(sp[0] * sp[1] * sp[2]) / 1000.0
        row = {
            "sub": sub,
            "mod": mod,
            "status": "ok",
            **stats,
        }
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
            os.makedirs(save_qc_dir, exist_ok=True)
            title = f"{sub}_{mod} | D={0.5*(row['dice_L']+row['dice_R']):.3f} (L={row['dice_L']:.2f} R={row['dice_R']:.2f}) S1={0.5*(row['in_s1_L']+row['in_s1_R'])*100:.1f}%"
            S.render_qc_png(vol, aff, seg, bf, dome, tr, os.path.join(save_qc_dir, f"{sub}_{mod}.png"),
                            title=title, teacher=teachers)
        if save_seg_dir:
            os.makedirs(save_seg_dir, exist_ok=True)
            # Save lightweight compressed uint8 mask for cross-modality NCCT<->CTA comparison
            nib.save(nib.Nifti1Image(seg, aff), os.path.join(save_seg_dir, f"{sub}_{mod}_seg.nii.gz"))
        return row
    except Exception as e:
        return {"sub": sub, "mod": mod, "status": f"err: {e}"}


def compute_cross_mod_dice(seg_dir: str, subs: list, return_vals: bool = False):
    """Compute exact native-space NCCT <-> CTA Dice on same-subject pairs."""
    vals = []
    for sub in subs:
        p_n = os.path.join(seg_dir, f"{sub}_ncct_seg.nii.gz")
        p_c = os.path.join(seg_dir, f"{sub}_cta_seg.nii.gz")
        if not (os.path.exists(p_n) and os.path.exists(p_c)):
            continue
        an = np.asarray(nib.as_closest_canonical(nib.load(p_n)).dataobj, dtype=np.uint8)
        ac = np.asarray(nib.as_closest_canonical(nib.load(p_c)).dataobj, dtype=np.uint8)
        if an.shape != ac.shape:
            continue
        for sid in (3, 4):
            mn = an == sid
            mc = ac == sid
            den = int(mn.sum()) + int(mc.sum())
            if den > 0:
                vals.append(float(2.0 * (mn & mc).sum() / den))
    if not vals:
        return ({}, []) if return_vals else {}
    arr = np.array(vals)
    stats = {
        "n_sides": len(vals),
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "min": round(float(arr.min()), 4),
    }
    return (stats, [round(float(v), 5) for v in vals]) if return_vals else stats


def summarize(rows):
    ok = [r for r in rows if r.get("status") == "ok"]
    out = {}
    for name, sub_rows in [("all", ok), ("ncct", [r for r in ok if r["mod"] == "ncct"]), ("cta", [r for r in ok if r["mod"] == "cta"])]:
        if not sub_rows:
            continue
        dices = [r[f"dice_{k}"] for r in sub_rows for k in ("L", "R")]
        s1s = [r[f"in_s1_{k}"] for r in sub_rows for k in ("L", "R")]
        assds = [r[f"assd_{k}"] for r in sub_rows for k in ("L", "R")]
        hd95s = [r[f"hd95_{k}"] for r in sub_rows for k in ("L", "R")]
        cents = [r[f"cent_{k}"] for r in sub_rows for k in ("L", "R")]
        cm3s = [r[f"cm3_{k}"] for r in sub_rows for k in ("L", "R")]
        tcm3s = [r[f"t_cm3_{k}"] for r in sub_rows for k in ("L", "R")]
        secs = [r["sec_total"] for r in sub_rows]
        out[name] = {
            "n_scans": len(sub_rows),
            "dice_mean": round(float(np.mean(dices)), 4),
            "dice_median": round(float(np.median(dices)), 4),
            "dice_p10": round(float(np.percentile(dices, 10)), 4),
            "dice_min": round(float(np.min(dices)), 4),
            "frac_below_0.6": round(float(np.mean(np.array(dices) < 0.60)), 4),
            "in_s1": round(float(np.mean(s1s)), 4),
            "assd_mm": round(float(np.mean(assds)), 2),
            "hd95_mm": round(float(np.mean(hd95s)), 2),
            "cent_mm": round(float(np.mean(cents)), 2),
            "cm3": round(float(np.mean(cm3s)), 2),
            "t_cm3": round(float(np.mean(tcm3s)), 2),
            "sec_med": round(float(np.median(secs)), 2),
        }
    return out


def discover_subjects(base_dir: str, split: str):
    raw_dir = os.path.join(base_dir, "isles24/train/raw_data")
    all_subs = sorted(d for d in os.listdir(raw_dir) if d.startswith("sub-stroke"))
    dev_set = set(DEV_SUBJECTS)
    if split == "dev":
        return [s for s in all_subs if s in dev_set]
    elif split == "test":
        return [s for s in all_subs if s not in dev_set]
    else:
        return all_subs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--no-dp", action="store_true")
    ap.add_argument("--no-geodesic", action="store_true")
    ap.add_argument("--no-sheet3d", action="store_true")
    ap.add_argument("--csf-ribbon", type=float, default=0.0)
    ap.add_argument("--barrier", type=float, default=24.0)
    ap.add_argument("--cs-v0", type=float, default=-28.0)
    ap.add_argument("--cs-slope", type=float, default=0.515)
    ap.add_argument("--csf-cut", type=float, default=-11.0)
    ap.add_argument("--save-qc", action="store_true")
    ap.add_argument("--cross-mod", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    base = os.environ.get("PIGMENT_DATA_DIR", "data")
    teacher_dir = os.path.join(base, "m1_synthseg/isles24_mri")
    out_dir = os.path.join(base, "m1_classical", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    qc_dir = os.path.join(out_dir, "qc") if args.save_qc else None
    seg_dir = os.path.join(out_dir, "segs") if args.cross_mod else None

    cfg = S.M1ClassicalConfig(
        use_sulcal_dp=not args.no_dp,
        use_geodesic_3d=not args.no_geodesic,
        use_3d_sheet_track=not args.no_sheet3d,
        csf_ribbon_mm=args.csf_ribbon,
        barrier_weight=args.barrier,
        cs_v0_mm=args.cs_v0,
        cs_slope=args.cs_slope,
        csf_cut_rel_hu=args.csf_cut,
    )
    cfg_dict = asdict(cfg)

    subs = discover_subjects(base, args.split)
    tasks = []
    qc_subs = set(subs[:8]) if args.save_qc else set()
    for sub in subs:
        ncct = os.path.join(base, f"isles24/train/raw_data/{sub}/ses-01/{sub}_ses-01_ncct.nii.gz")
        cta = os.path.join(base, f"isles24/train/derivatives/{sub}/ses-01/{sub}_ses-01_space-ncct_cta.nii.gz")
        q = qc_dir if sub in qc_subs else None
        if os.path.exists(ncct):
            tasks.append((sub, "ncct", ncct, teacher_dir, cfg_dict, q, seg_dir))
        if os.path.exists(cta):
            tasks.append((sub, "cta", cta, teacher_dir, cfg_dict, q, seg_dir))

    n_workers = args.workers or min(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")), len(tasks))
    t0 = time.time()
    print(f"[{args.tag}] Evaluating {len(tasks)} scans ({len(subs)} subjects, split={args.split}) on {n_workers} CPUs...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows = list(ex.map(eval_one, tasks))

    summary = summarize(rows)
    if seg_dir:
        summary["cross_mod"] = compute_cross_mod_dice(seg_dir, subs)
        # Clean up temporary NIfTI masks to keep disk lean
        for fn in os.listdir(seg_dir):
            os.remove(os.path.join(seg_dir, fn))
        os.rmdir(seg_dir)

    res = {"tag": args.tag, "split": args.split, "cfg": cfg_dict, "summary": summary, "rows": rows}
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
              f"yaw={r['yaw_deg']:+.1f} roll={r['roll_deg']:+.1f} pitch={r['pitch_deg']:+.1f} cut={r['vertex_cut']}")


if __name__ == "__main__":
    main()
