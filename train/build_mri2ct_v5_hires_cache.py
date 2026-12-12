#!/usr/bin/env python3
"""Build Native Sub-Millimeter (224x256x160, ~0.67mm isotropic) 16-bit T1w + Full-HU CT Cache for MRI2CT v5.

Includes:
  - All 473 manifest_v2 paired scans (Sun Yat-sen 0.5mm Brain/Bone, SynthRAD2023 1.0mm, SynthRAD2025 full-vault)
    preserving EXACT train (310) / val (72) / locked_test (91) zero-leakage splits!
  - +100 EXTRA SynthRAD2025 Task1/HN real paired CT+MRI scans strictly as `train_extra`
    (verified 0 subject-ID overlap with any val/locked_test patient!).
  - Exact 16-bit T1w MRI (`t1_u16`), exact raw native Full-HU CT (`hu_i16`, -1024..+2048 HU),
    AND frozen `v4-FullHU` global prior (`prior_hu_i16`, computed cleanly on GPU from standalone T1w ONLY!).
"""
import glob
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath("tools/m1"))
sys.path.insert(0, os.path.abspath("scripts_v2"))
import prepare_m1_dataset as P
import prepare_v9_multiclass as V9
import train_mri2ct_v4 as M4

HI_RES = (224, 256, 160)   # ~0.67 mm sub-millimeter isotropic on exact [lo_w, hi_w] world box!
COARSE = (128, 160, 96)    # Exact v4-FullHU global resolution on the exact same [lo_w, hi_w] box!

MANIFEST = "data/v2_splits/manifest_v2.json"
V4_CACHE = "data/v2_cache/mri2ct_fullhu"
SR25_PAIRED_DIR = "data/datasets_v2/synthrad2025/paired_nifti"
V4_CKPT = "out/mri2ct_v4/fullhu/mri2ct_v4_best.pt"
OUT_DIR = "data/v2_cache/mri2ct_v5_hires"


def find_raw_t1_path(e):
    ds = e["dataset"]
    ct_p = e["path"]
    d = os.path.dirname(ct_p)
    if ds == "sunyatsen":
        cands = sorted(f for f in os.listdir(d) if "T1" in f.upper() and f.endswith(".nii.gz"))
        if cands:
            return os.path.join(d, cands[0])
    elif ds == "synthrad2023":
        p = os.path.join(d, "mr.nii.gz")
        if os.path.exists(p):
            return p
    elif ds == "synthrad2025":
        p = ct_p.replace("_ct.nii.gz", "_mr.nii.gz")
        if os.path.exists(p):
            return p
    return None


def style_for_entry(e):
    ds = e["dataset"]
    if ds == "synthrad2025":
        return 3
    if ds == "synthrad2023":
        return 2
    if ds == "sunyatsen":
        mod = (e.get("modality") or "").lower()
        return 1 if ("bone" in mod or "bone" in e["scan_id"].lower()) else 0
    return 2


def normalize_t1_u16(t1_vol):
    """Standalone label-free 16-bit T1w normalization (256x finer contrast than v4 uint8!)."""
    arr = np.nan_to_num(t1_vol.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    bg_thr = float(np.percentile(arr, 25.0))
    fg = arr > bg_thr
    if fg.sum() > 500:
        lo, hi = np.percentile(arr[fg], [1.0, 99.5])
    else:
        lo, hi = float(arr.min()), float(arr.max())
    x = np.clip((arr - lo) / max(float(hi - lo), 1e-4), 0.0, 1.0)
    return np.round(x * 65535.0).astype(np.uint16)


def find_hn_head_box(v_ct, A_ct, sp):
    """Robust cranial/upper-HN world bounding box for extra SynthRAD2025 train-only scans."""
    try:
        lo_w, hi_w = P.find_ic_box(v_ct, A_ct, sp)
        if np.all((hi_w - lo_w) > 80.0) and np.all((hi_w - lo_w) < 260.0):
            return lo_w.astype(np.float64), hi_w.astype(np.float64)
    except Exception:
        pass
    # Fallback: top-cranial foreground head bbox anchored at superior vertex
    fg = v_ct > -300.0
    ijk = np.argwhere(fg)
    pts_w = (A_ct[:3, :3] @ ijk.T).T + A_ct[:3, 3]
    z_top = float(np.percentile(pts_w[:, 2], 99.8))
    slab = pts_w[pts_w[:, 2] >= z_top - 120.0]
    if len(slab) < 1000:
        slab = pts_w
    cx = float(np.median(slab[:, 0]))
    cy = float(np.median(slab[:, 1]))
    wx = max(144.0, min(176.0, float(np.percentile(slab[:, 0], 99.0) - np.percentile(slab[:, 0], 1.0)) + 8.0))
    wy = max(172.0, min(204.0, float(np.percentile(slab[:, 1], 99.0) - np.percentile(slab[:, 1], 1.0)) + 8.0))
    wz = 112.0
    lo_w = np.array([cx - 0.5 * wx, cy - 0.5 * wy, z_top + 6.0 - wz], dtype=np.float64)
    hi_w = np.array([cx + 0.5 * wx, cy + 0.5 * wy, z_top + 6.0], dtype=np.float64)
    return lo_w, hi_w


def process_one_cpu(job):
    key, ds, split, split_era, style_id, ct_path, t1_path, v4_npz_path = job
    out_p = os.path.join(OUT_DIR, f"{key}.npz")
    if os.path.exists(out_p) and os.path.getsize(out_p) > 200000:
        return ("skip", ds, split, key)
    try:
        v_ct, A_ct, sp_ct = P.load_ct(ct_path)
        v_t1, A_t1, _ = P.load_ct(t1_path)

        ham101_128 = None
        if v4_npz_path and os.path.exists(v4_npz_path):
            z4 = np.load(v4_npz_path)
            lo_w = z4["lo_w"].astype(np.float64)
            hi_w = z4["hi_w"].astype(np.float64)
            ox, oy, oz = M4.MARGIN_LO
            sx, sy, sz = COARSE
            ham101_128 = z4["ham101"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.uint8)
        else:
            lo_w, hi_w = find_hn_head_box(v_ct, A_ct, sp_ct)

        hu_hi = V9.sample_linear_3d(v_ct, A_ct, lo_w, hi_w, HI_RES, cval=-1024.0)
        hu_i16 = np.clip(np.rint(hu_hi), -1024.0, 2048.0).astype(np.int16)

        t1_hi = V9.sample_linear_3d(v_t1, A_t1, lo_w, hi_w, HI_RES, cval=0.0)
        t1_u16 = normalize_t1_u16(t1_hi)

        # Save raw high-res arrays first; GPU pass fills exact v4-FullHU prior_hu_i16 cleanly!
        tmp = f"{out_p}.{os.getpid()}.tmp.npz"
        save_dict = {
            "hu_i16": hu_i16,
            "t1_u16": t1_u16,
            "lo_w": lo_w.astype(np.float32),
            "hi_w": hi_w.astype(np.float32),
            "style_id": np.int32(style_id),
            "dataset": np.array(ds),
            "split": np.array(split),
            "split_era": np.array(split_era),
        }
        if ham101_128 is not None:
            save_dict["ham101_128"] = ham101_128
        np.savez_compressed(tmp, **save_dict)
        os.replace(tmp, out_p)
        return ("ok", ds, split, key)
    except Exception as ex:
        return ("err", ds, split, f"{key}: {ex}")


@torch.no_grad()
def attach_v4_priors_gpu(all_keys):
    """Run frozen standalone v4-FullHU on coarse 128x160x96 T1w -> store prior_hu_128_i16 (int16) in each .npz!
    Storing prior_hu at 128x160x96 (only ~0.5MB compressed!) avoids 4.7x storage bloat and trilinearly
    upsamples on GPU in <0.1ms during training/inference identically!
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(V4_CKPT, map_location=dev, weights_only=False)
    net = M4.MRI2CTv4Net3D(
        c=tuple(ck["channels"]),
        use_tissue=False,
        n_styles=int(ck.get("n_styles", 4)),
    ).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    print(f"Loaded frozen v4-FullHU prior ({sum(p.numel() for p in net.parameters())/1e6:.2f}M) on {dev}", flush=True)

    done = 0
    t0 = time.time()
    for i, key in enumerate(all_keys, 1):
        p = os.path.join(OUT_DIR, f"{key}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=False)
        if "prior_hu_128_i16" in z:
            done += 1
            continue
        data = {k: z[k] for k in z.files}
        t1_hi = torch.from_numpy(data["t1_u16"].astype(np.float32) / 65535.0)[None, None].to(dev)
        t1_128 = F.interpolate(t1_hi, size=COARSE, mode="trilinear", align_corners=False)
        st_t = torch.tensor([int(data["style_id"])], device=dev, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pr_hun, pr_m = net(t1_128, st_t, None)
            pr_hu = M4.blend_full_hu(pr_hun.float(), pr_m.float())[0, 0].cpu().numpy()
        data["prior_hu_128_i16"] = np.clip(np.rint(pr_hu), -1024.0, 2048.0).astype(np.int16)
        tmp = f"{p}.prior.tmp.npz"
        np.savez_compressed(tmp, **data)
        os.replace(tmp, p)
        done += 1
        if i % 100 == 0 or i == len(all_keys):
            print(f"  [prior {i}/{len(all_keys)}] done={done} elapsed={time.time()-t0:.1f}s", flush=True)


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(MANIFEST) as f:
        man = json.load(f)

    jobs = []
    seen_sr25_subs = set()
    holdout_sr25_subs = set()

    for e in man["entries"]:
        if e.get("task_group") != "m1_paired_real" or not e.get("is_ct"):
            continue
        ds = e["dataset"]
        if ds not in ("sunyatsen", "synthrad2023", "synthrad2025"):
            continue
        if ds == "synthrad2025":
            seen_sr25_subs.add(e["subject_raw"])
            if e["split"] in ("val", "locked_test"):
                holdout_sr25_subs.add(e["subject_raw"])
        key = e["scan_id"].replace("::", "__").replace("/", "_")
        v4_npz = os.path.join(V4_CACHE, f"{key}.npz")
        if not os.path.exists(v4_npz):
            continue
        t1_p = find_raw_t1_path(e)
        if not (t1_p and os.path.exists(t1_p) and os.path.exists(e["path"])):
            continue
        jobs.append((key, ds, e["split"], e.get("split_era", "v1_old"), style_for_entry(e), e["path"], t1_p, v4_npz))

    # Add +100 EXTRA SynthRAD2025 Task1/HN real paired scans strictly as `train_extra` (0 holdout overlap!)
    extra_added = 0
    for ct_p in sorted(glob.glob(os.path.join(SR25_PAIRED_DIR, "*_ct.nii.gz"))):
        sub = os.path.basename(ct_p).replace("_ct.nii.gz", "")
        if sub in seen_sr25_subs or sub in holdout_sr25_subs:
            continue
        mr_p = ct_p.replace("_ct.nii.gz", "_mr.nii.gz")
        if not os.path.exists(mr_p):
            continue
        key = f"synthrad2025_extra__{sub}_ncct"
        jobs.append((key, "synthrad2025", "train_extra", "v2_new", 3, ct_p, mr_p, None))
        extra_added += 1

    print(f"Building MRI2CT-v5 Sub-Millimeter {HI_RES} Cache: {len(jobs)} total scans ({extra_added} extra SynthRAD2025 HN train_only)...", flush=True)
    counts = Counter()
    errs = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for st, ds, sp, msg in ex.map(process_one_cpu, jobs):
            counts[(ds, sp, st)] += 1
            if st == "err":
                errs.append(msg)
    for k, v in sorted(counts.items()):
        print(f"  {k[0]:14s} {k[1]:12s} {k[2]:6s}: {v}", flush=True)
    if errs:
        print("ERRORS:", errs[:10], flush=True)

    # Save index JSON for instant zero-scan loading by all v5 trainers!
    index = []
    all_keys = []
    for key, ds, sp, era, style_id, _, _, _ in jobs:
        if os.path.exists(os.path.join(OUT_DIR, f"{key}.npz")):
            all_keys.append(key)
            index.append({
                "key": key,
                "dataset": ds,
                "split": sp,
                "split_era": era,
                "style_id": style_id,
            })

    attach_v4_priors_gpu(all_keys)

    with open(os.path.join(OUT_DIR, "index.json"), "w") as f:
        json.dump({"hi_res": list(HI_RES), "coarse": list(COARSE), "n_scans": len(index), "entries": index}, f, indent=2)
    print(f"DONE MRI2CT-v5 Sub-Millimeter Cache ({len(index)} scans) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
