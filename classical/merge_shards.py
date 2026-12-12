#!/usr/bin/env python3
"""Merge sharded evaluation JSON files from parallel CAI CPU array jobs into a unified report."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_classical import summarize


def merge_cross_mod(shard_dicts):
    """Pool per-shard cross-modality summary stats if present, or raw per-side cross-mod lists."""
    vals = []
    for d in shard_dicts:
        cm_raw = d.get("cross_mod_vals")
        if cm_raw:
            vals.extend(cm_raw)
    if vals:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "n_sides": int(arr.size),
            "mean": round(float(arr.mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "p10": round(float(np.percentile(arr, 10)), 4),
            "min": round(float(arr.min()), 4),
        }
    # Weighted mean fallback from shard summaries
    tot_n = 0
    w_mean = 0.0
    meds = []
    p10s = []
    mins = []
    for d in shard_dicts:
        cm = d.get("summary", {}).get("cross_mod")
        if cm and cm.get("n_sides", 0) > 0:
            n = int(cm["n_sides"])
            tot_n += n
            w_mean += n * float(cm["mean"])
            meds.append(float(cm["median"]))
            p10s.append(float(cm["p10"]))
            mins.append(float(cm["min"]))
    if tot_n == 0:
        return None
    return {
        "n_sides": tot_n,
        "mean": round(w_mean / tot_n, 4),
        "median_of_shards": round(float(np.median(meds)), 4),
        "p10_of_shards": round(float(np.median(p10s)), 4),
        "min": round(float(min(mins)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir", help="Directory containing eval_shard_*.json files")
    ap.add_argument("--out", default="", help="Output merged JSON path (default: <eval_dir>/eval_merged.json)")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.eval_dir, "eval_shard_*.json")))
    if not paths:
        raise SystemExit(f"No eval_shard_*.json files found in {args.eval_dir}")

    shards = []
    rows = []
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        shards.append(d)
        rows.extend(d.get("rows", []))

    # Deduplicate by (sub, mod) just in case
    seen = {}
    for r in rows:
        seen[(r["sub"], r["mod"])] = r
    rows = [seen[k] for k in sorted(seen.keys())]

    summary = summarize(rows)
    cm = merge_cross_mod(shards)
    if cm is not None:
        summary["cross_mod"] = cm

    out_path = args.out or os.path.join(args.eval_dir, "eval_merged.json")
    merged = {
        "tag": shards[0].get("tag", os.path.basename(args.eval_dir)),
        "split": shards[0].get("split", "test"),
        "n_shards": len(shards),
        "cfg": shards[0].get("cfg", {}),
        "summary": summary,
        "rows": rows,
    }
    with open(out_path, "w") as f:
        json.dump(merged, f, indent=2)

    print(f"Merged {len(shards)} shards ({len(rows)} scans) -> {out_path}")
    for k, v in summary.items():
        print(f"  {k:10s}: {v}")

    ok = [r for r in rows if r.get("status") == "ok"]
    errs = [r for r in rows if r.get("status") != "ok"]
    if errs:
        print(f"  NON-OK SCANS ({len(errs)}): {errs[:10]}")

    ok_sorted = sorted(ok, key=lambda r: 0.5 * (r["dice_L"] + r["dice_R"]))
    print("\n  WORST 10 SCANS:")
    for r in ok_sorted[:10]:
        print(f"    {r['sub']} {r['mod']:4s} | D_L={r['dice_L']:.3f} D_R={r['dice_R']:.3f} | S1={r['in_s1_L']:.2f}/{r['in_s1_R']:.2f} | "
              f"ASSD={0.5*(r['assd_L']+r['assd_R']):.2f}mm | cm3={r['cm3_L']:.1f}/{r['cm3_R']:.1f} (t={r['t_cm3_L']:.1f}/{r['t_cm3_R']:.1f}) | cut={r.get('vertex_cut')}")

    print("\n  BEST 5 SCANS:")
    for r in ok_sorted[-5:][::-1]:
        print(f"    {r['sub']} {r['mod']:4s} | D_L={r['dice_L']:.3f} D_R={r['dice_R']:.3f} | S1={r['in_s1_L']:.2f}/{r['in_s1_R']:.2f} | "
              f"ASSD={0.5*(r['assd_L']+r['assd_R']):.2f}mm | cm3={r['cm3_L']:.1f}/{r['cm3_R']:.1f} (t={r['t_cm3_L']:.1f}/{r['t_cm3_R']:.1f})")


if __name__ == "__main__":
    main()
