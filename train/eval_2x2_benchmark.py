#!/usr/bin/env python3
"""Exact 2x2 Head-to-Head Benchmark: Old (v1) vs New (v2) on BOTH v1_old and v2_new splits.

Evaluates one or more PIGMENT-101 checkpoints on:
  - v1_old_val         (ISLES24 + Sun Yat-sen + SynthRAD2023 val)
  - v2_new_val         (SynthRAD2025 val)
  - v1_old_locked_test (ISLES24 + Sun Yat-sen + SynthRAD2023 locked test)
  - v2_new_locked_test (SynthRAD2025 locked test)

Computes bit-exact Macro-100, M1, BA4, S1, Brainstem, Thalamus, Hippocampus, Ventricles,
Broca, Wernicke, p10 worst-decile, per-cohort breakdowns, AND paired statistical tests
(10,000-resample bootstrap 95% CI + Wilcoxon signed-rank p-value) for every pair vs baseline!
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, os.path.abspath("tools/m1"))
import prepare_ham101_dataset as P101
import train_v9_wholebrain as W9
import train_v10_frontier as F10
import train_pigment101_frontier as TP101

N_CLS = P101.NUM_CLS_HAM101
CLASS_NAMES = P101.CLASS_NAMES_HAM101
FLIP_IDX = torch.tensor(P101.FLIP_HAM101, dtype=torch.long)


class _WasmWrapper(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
    def forward(self, x, return_extra=False):
        return self.core(x)


def load_ckpt_model(ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    if "ops" in ck and "family" not in ck:
        m = W9.M1NetV9(ck["ops"], taps=None, n_cls=N_CLS, use_ds=False, use_walls=False).to(dev)
        m.core.load_state_dict(ck["state"])
        net = _WasmWrapper(m.core).to(dev).eval()
        n_params = sum(p.numel() for p in net.parameters())
        return net, tuple(W9.MASTER), False, n_params, ck
    physics_ch = bool(ck.get("physics_ch", True))
    in_ch = int(ck.get("in_ch", 5 if physics_ch else 3))
    out_shape = tuple(ck["res"])
    net = F10.FrontierUNet3D(
        family=ck["family"],
        in_ch=in_ch,
        n_cls=N_CLS,
        width_mult=float(ck["width"]),
        use_mup=bool(ck.get("mup", True)),
        drop=0.0,
        qk_norm=bool(ck.get("qk_norm", True)),
    ).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    n_params = sum(p.numel() for p in net.parameters())
    return net, out_shape, physics_ch, n_params, ck


@torch.no_grad()
def eval_split_detailed(net, items, out_shape, dev, flip_idx_gpu, use_tta=True, physics_ch=True):
    net.eval()
    ox, oy, oz = W9.MARGIN_LO
    sx, sy, sz = W9.MASTER
    need_resample = (tuple(out_shape) != tuple(W9.MASTER))

    per_cls = defaultdict(list)
    per_scan_mac100 = {}
    per_scan_m1 = {}
    cohort_mac100 = defaultdict(list)
    cohort_m1 = defaultdict(list)
    m1_list = []

    for it in items:
        m_master = torch.from_numpy(it["m"][:, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32) / 255.0)[None].to(dev)
        gt = torch.from_numpy(it["lbl101"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.int64)).to(dev)
        m_in = F.interpolate(m_master, size=out_shape, mode="trilinear", align_corners=False) if need_resample else m_master
        x = F10.build_input_channels(m_in, physics_ch=physics_ch)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            p1 = F.softmax(net(x, return_extra=False).float(), dim=1)
            if use_tta:
                pf = F.softmax(net(torch.flip(x, dims=[2]), return_extra=False).float(), dim=1)
                pf = torch.flip(pf, dims=[2])[:, flip_idx_gpu]
                probs = 0.5 * (p1 + pf)
            else:
                probs = p1
        if need_resample:
            probs = F.interpolate(probs, size=W9.MASTER, mode="trilinear", align_corners=False)
        probs = probs[0]
        pred = probs.argmax(dim=0)

        scan_m1s = []
        for c1, c2 in ((1, 3), (2, 4)):
            pm = (probs[c1] + probs[c2]) >= 0.5
            gm = (gt == c1) | (gt == c2)
            d = float((2.0 * (pm & gm).sum() + 1e-6) / (pm.sum() + gm.sum() + 1e-6))
            m1_list.append(d)
            scan_m1s.append(d)
            cohort_m1[it["dataset"]].append(d)
        per_scan_m1[it["scan_id"]] = float(np.mean(scan_m1s))

        pred_f = pred.reshape(-1)
        gt_f = gt.reshape(-1)
        gt_cnt = torch.bincount(gt_f, minlength=N_CLS).float()
        pr_cnt = torch.bincount(pred_f, minlength=N_CLS).float()
        match_cnt = torch.bincount(gt_f[pred_f == gt_f], minlength=N_CLS).float()
        dice_vec = (2.0 * match_cnt + 1e-6) / (pr_cnt + gt_cnt + 1e-6)

        gt_np = gt_cnt.cpu().numpy()
        d_np = dice_vec.cpu().numpy()
        scan_ds = []
        for cid in range(1, N_CLS):
            if gt_np[cid] > 10:
                val_d = float(d_np[cid])
                per_cls[cid].append(val_d)
                scan_ds.append(val_d)
        if scan_ds:
            smac = float(np.mean(scan_ds))
            per_scan_mac100[it["scan_id"]] = smac
            cohort_mac100[it["dataset"]].append(smac)

    per_class_named = {CLASS_NAMES[cid]: round(float(np.mean(vals)), 5) for cid, vals in sorted(per_cls.items()) if vals}
    groups = {}
    for gname, cids in P101.HAM_GROUPS.items():
        if gname == "M1_full":
            groups[gname] = round(float(np.mean(m1_list)), 5) if m1_list else 0.0
        else:
            gvals = [v for cid in cids for v in per_cls.get(cid, [])]
            groups[gname] = round(float(np.mean(gvals)), 5) if gvals else 0.0

    by_cohort_m1 = {k: round(float(np.mean(v)), 5) for k, v in sorted(cohort_m1.items())}
    by_cohort_mac100 = {k: round(float(np.mean(v)), 5) for k, v in sorted(cohort_mac100.items())}
    vals_mac = list(per_scan_mac100.values())
    return {
        "n_scans": len(vals_mac),
        "mac100_cohort_balanced": round(float(np.mean(list(by_cohort_mac100.values()))), 5) if by_cohort_mac100 else 0.0,
        "mac100_mean_class": round(float(np.mean(list(per_class_named.values()))), 5) if per_class_named else 0.0,
        "mac100_scan_mean": round(float(np.mean(vals_mac)), 5) if vals_mac else 0.0,
        "mac100_p10": round(float(np.percentile(vals_mac, 10)), 5) if vals_mac else 0.0,
        "m1_cohort_balanced": round(float(np.mean(list(by_cohort_m1.values()))), 5) if by_cohort_m1 else 0.0,
        "m1_full": round(float(np.mean(m1_list)), 5) if m1_list else 0.0,
        "m1_p10": round(float(np.percentile(m1_list, 10)), 5) if m1_list else 0.0,
        "groups": groups,
        "by_cohort_mac100": by_cohort_mac100,
        "by_cohort_m1": by_cohort_m1,
        "per_class": per_class_named,
        "per_scan_mac100": {k: round(v, 5) for k, v in sorted(per_scan_mac100.items())},
        "per_scan_m1": {k: round(v, 5) for k, v in sorted(per_scan_m1.items())},
    }


def paired_delta_stats(base_map, cand_map, n_boot=10000, seed=42):
    keys = sorted(set(base_map.keys()) & set(cand_map.keys()))
    if not keys:
        return None
    a = np.array([base_map[k] for k in keys], dtype=np.float64)
    b = np.array([cand_map[k] for k in keys], dtype=np.float64)
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    try:
        _, pval = stats.wilcoxon(diff, alternative="two-sided")
        pval = float(pval)
    except Exception:
        pval = 1.0
    return {
        "n_paired": len(keys),
        "mean_delta": round(float(diff.mean()), 5),
        "median_delta": round(float(np.median(diff)), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "wilcoxon_p": pval,
        "n_improved": int((diff > 0).sum()),
        "n_worsened": int((diff < 0).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/v2_splits/manifest_v2.json")
    ap.add_argument("--real-npz-dir", default="data/v2_cache/real_paired")
    ap.add_argument("--lbl-real-dir", default="data/v2_cache/pigment101_real_paired")
    ap.add_argument("--models", nargs="+", required=True, help="name=ckpt_path[:sv]")
    ap.add_argument("--splits", default="v1_old_val,v2_new_val,v1_old_locked_test,v2_new_locked_test")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flip_idx_gpu = FLIP_IDX.to(dev)
    with open(a.manifest) as f:
        man = json.load(f)

    v1_ds = {"isles24", "sunyatsen", "synthrad2023"}
    v2_ds = {"synthrad2025"}
    req_splits = [s.strip() for s in a.splits.split(",") if s.strip()]

    split_items = {}
    for sp in req_splits:
        if sp == "v1_old_val":
            ents = [e for e in man["entries"] if e["dataset"] in v1_ds and e["split"] == "val"]
        elif sp == "v2_new_val":
            ents = [e for e in man["entries"] if e["dataset"] in v2_ds and e["split"] == "val"]
        elif sp == "v1_old_locked_test":
            ents = [e for e in man["entries"] if e["dataset"] in v1_ds and e["split"] == "locked_test"]
        elif sp == "v2_new_locked_test":
            ents = [e for e in man["entries"] if e["dataset"] in v2_ds and e["split"] == "locked_test"]
        else:
            raise ValueError(f"Unknown split {sp}")
        items = TP101.load_real_pigment101_items(ents, a.real_npz_dir, a.lbl_real_dir, lazy=False)
        split_items[sp] = items
        print(f"Loaded split {sp:20s}: {len(items)} scans", flush=True)

    results = {"splits": req_splits, "models": {}, "paired_comparisons": {}}
    model_names = []
    for spec in a.models:
        name, path_spec = spec.split("=", 1)
        use_tta = True
        if path_spec.endswith(":sv"):
            use_tta = False
            ckpt_path = path_spec[:-3]
        else:
            ckpt_path = path_spec
        t0 = time.time()
        net, out_shape, physics_ch, n_params, _ = load_ckpt_model(ckpt_path, dev)
        model_names.append(name)
        results["models"][name] = {
            "params_m": round(n_params / 1e6, 2),
            "res": list(out_shape),
            "tta": use_tta,
            "splits": {},
        }
        print(f"\n=== Evaluating {name} ({n_params/1e6:.1f}M, res={out_shape}, tta={use_tta}) ===", flush=True)
        for sp in req_splits:
            r = eval_split_detailed(net, split_items[sp], out_shape, dev, flip_idx_gpu, use_tta=use_tta, physics_ch=physics_ch)
            results["models"][name]["splits"][sp] = r
            print(
                f"  {sp:20s} (n={r['n_scans']:3d}) | Mac100_bal={r['mac100_cohort_balanced']:.4f} "
                f"scan_mean={r['mac100_scan_mean']:.4f} p10={r['mac100_p10']:.4f} | "
                f"M1={r['m1_full']:.4f} BA4={r['groups']['BA4']:.4f} S1={r['groups']['S1']:.4f} "
                f"BS={r['groups']['Brainstem']:.4f} | cohorts={r['by_cohort_mac100']}",
                flush=True,
            )
        del net
        torch.cuda.empty_cache()
        print(f"  done in {time.time()-t0:.1f}s", flush=True)

    # Paired statistical comparisons against the first model (baseline v1)
    if len(model_names) >= 2:
        base_name = model_names[0]
        for cand_name in model_names[1:]:
            comp = {}
            for sp in req_splits:
                b_sp = results["models"][base_name]["splits"][sp]
                c_sp = results["models"][cand_name]["splits"][sp]
                comp[sp] = {
                    "mac100": paired_delta_stats(b_sp["per_scan_mac100"], c_sp["per_scan_mac100"]),
                    "m1": paired_delta_stats(b_sp["per_scan_m1"], c_sp["per_scan_m1"]),
                }
            results["paired_comparisons"][f"{cand_name}_vs_{base_name}"] = comp

    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved 2x2 benchmark report -> {a.out_json}", flush=True)


if __name__ == "__main__":
    main()
