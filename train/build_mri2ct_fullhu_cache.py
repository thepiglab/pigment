#!/usr/bin/env python3
"""Build Full-HU (-1024..+2048 HU) paired T1w MRI + CT + HAM101 cache across ALL v1_old + v2_new cohorts.

Cohorts included (strictly preserving manifest_v2.json train/val/locked_test splits):
  - Sun Yat-sen (style 0=ct_brain, style 1=ct_bone)
  - SynthRAD2023 Brain RT (style 2)
  - SynthRAD2025 Head & Neck RT full-vault deduplicated (style 3)
"""
import json, os, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.abspath("tools/m1"))
import prepare_m1_dataset as P
import prepare_v9_multiclass as V9

MANIFEST = "data/v2_splits/manifest_v2.json"
REAL_DIR = "data/v2_cache/real_paired"
LBL_DIR = "data/v2_cache/pigment101_real_paired"
OUT_DIR = "data/v2_cache/mri2ct_fullhu"


def style_for_entry(e, old_style):
    ds = e["dataset"]
    if ds == "synthrad2025":
        return 3
    if ds == "synthrad2023":
        return 2
    if ds == "sunyatsen":
        mod = (e.get("modality") or "").lower()
        if "bone" in mod or "bone" in e["scan_id"].lower():
            return 1
        return 0 if old_style not in (0, 1) else int(old_style)
    return int(old_style)


def process_one(e):
    key = e["scan_id"].replace("::", "__").replace("/", "_")
    out_p = os.path.join(OUT_DIR, f"{key}.npz")
    if os.path.exists(out_p) and os.path.getsize(out_p) > 50000:
        return ("skip", e["dataset"], e["split"], key)
    p_real = os.path.join(REAL_DIR, f"{key}.npz")
    p_lbl = os.path.join(LBL_DIR, f"{key}.npz")
    ct_path = e.get("path", "")
    if not (os.path.exists(p_real) and os.path.exists(p_lbl) and os.path.exists(ct_path)):
        return ("missing", e["dataset"], e["split"], key)
    try:
        z = np.load(p_real)
        if "t1" not in z:
            return ("no_t1", e["dataset"], e["split"], key)
        lo_w = z["lo_w"].astype(np.float64)
        hi_w = z["hi_w"].astype(np.float64)
        lo_m, hi_m, sh_m = V9.margin_box(lo_w, hi_w)

        v_ct, A_ct, _ = P.load_ct(ct_path)
        hu_f = V9.sample_linear_3d(v_ct, A_ct, lo_m, hi_m, sh_m, cval=-1024.0)
        hu_i16 = np.clip(np.rint(hu_f), -1024.0, 2048.0).astype(np.int16)

        zl = np.load(p_lbl)
        ham101 = zl["ham101"] if "ham101" in zl else zl["pigment101"]
        st = style_for_entry(e, int(z["style_id"]))

        tmp = f"{out_p}.{os.getpid()}.tmp.npz"
        np.savez_compressed(
            tmp,
            hu=hu_i16,
            t1=z["t1"],
            m=z["m"],
            cls33=z["cls33"],
            ham101=ham101.astype(np.uint8),
            lo_w=z["lo_w"],
            hi_w=z["hi_w"],
            hu_shift=z["hu_shift"],
            style_id=np.int32(st),
        )
        os.replace(tmp, out_p)
        return ("ok", e["dataset"], e["split"], key)
    except Exception as ex:
        return ("err", e["dataset"], e["split"], f"{key}: {ex}")


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(MANIFEST) as f:
        man = json.load(f)
    ents = [e for e in man["entries"] if e.get("task_group") == "m1_paired_real" and e["dataset"] in ("sunyatsen", "synthrad2023", "synthrad2025")]
    print(f"Building Full-HU MRI2CT-v4 cache for {len(ents)} paired T1w+CT scans...", flush=True)
    counts = Counter()
    errs = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for st, ds, sp, msg in ex.map(process_one, ents):
            counts[(ds, sp, st)] += 1
            if st == "err":
                errs.append(msg)
    for k, v in sorted(counts.items()):
        print(f"  {k[0]:14s} {k[1]:12s} {k[2]:8s}: {v}", flush=True)
    if errs:
        print("Errors:", errs[:10], flush=True)
    print(f"DONE Full-HU MRI2CT-v4 cache in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
