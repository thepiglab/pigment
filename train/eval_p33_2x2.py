#!/usr/bin/env python3
"""Official Zero-Leakage 2x2 Locked-Test Evaluation for PIGMENT-33 (v1 vs v2 WASM + 220M)."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath("tools/m1"))
import numpy as np
import torch
import leakage_guard as LG
import train_v9_wholebrain as W9
import train_v10_frontier as F10


def eval_one(name, ckpt_path, splits, dev, flip_gpu):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    is_wasm = ("ops" in ck and "family" not in ck)
    if is_wasm:
        net = W9.M1NetV9(ck["ops"], taps=None, n_cls=33, use_ds=False, use_walls=False).to(dev)
        net.core.load_state_dict(ck["state"])
        net.eval()
        n_par = round(sum(p.numel() for p in net.core.parameters()) / 1e6, 2)
    else:
        phys = bool(ck.get("physics_ch", True))
        in_ch = int(ck.get("in_ch", 5 if phys else 3))
        res = tuple(ck["res"])
        net = F10.FrontierUNet3D(
            family=ck["family"], in_ch=in_ch, n_cls=33, width_mult=float(ck["width"]),
            use_mup=bool(ck.get("mup", True)), drop=0.0, qk_norm=bool(ck.get("qk_norm", False)),
        ).to(dev)
        net.load_state_dict(ck["state"], strict=False)
        net.eval()
        n_par = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)

    out = {"params_m": n_par, "is_wasm": is_wasm, "splits": {}}
    print(f"\n=== Evaluating {name} ({n_par}M) ===", flush=True)
    for sp_name, items in splits.items():
        if is_wasm:
            m = W9.evaluate_val(net, items, dev, flip_gpu)
        else:
            m = F10.evaluate_v10_val(net, items, res, dev, flip_gpu, use_tta=True, physics_ch=phys)
        out["splits"][sp_name] = m
        cohs = {k: round(v, 4) for k, v in m.get("by_cohort", {}).items() if "_" not in k}
        print(
            f"  {sp_name:20s} (n={len(items):3d}) | M1_bal={m['m1_cohort_balanced']:.4f} M1_full={m['m1_full']:.4f} "
            f"BA4={m.get('ba4_post',0):.4f} Mac32={m.get('macro32',0):.4f} p10={m.get('m1_p10',0):.4f} | {cohs}",
            flush=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/v2_splits/manifest_v2.json")
    ap.add_argument("--real-npz-dir", default="data/v2_cache/real_paired")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flip_gpu = torch.tensor(W9.FLIP_IDX, dtype=torch.long, device=dev)

    v1_ds = ("isles24", "sunyatsen", "synthrad2023")
    v2_ds = ("synthrad2025",)
    splits = {
        "v1_old_val": W9.load_cohort_items(LG.load_split(args.manifest, datasets=v1_ds, splits=("val",), caller="eval_p33"), args.real_npz_dir),
        "v2_new_val": W9.load_cohort_items(LG.load_split(args.manifest, datasets=v2_ds, splits=("val",), caller="eval_p33"), args.real_npz_dir),
        "v1_old_locked_test": W9.load_cohort_items(LG.load_split(args.manifest, datasets=v1_ds, splits=("locked_test",), caller="eval_p33", allow_locked_test=True), args.real_npz_dir),
        "v2_new_locked_test": W9.load_cohort_items(LG.load_split(args.manifest, datasets=v2_ds, splits=("locked_test",), caller="eval_p33", allow_locked_test=True), args.real_npz_dir),
    }

    res = {"models": {}}
    for spec in args.models:
        nm, cp = spec.split("=", 1)
        res["models"][nm] = eval_one(nm, cp, splits, dev, flip_gpu)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
