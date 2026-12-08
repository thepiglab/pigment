#!/usr/bin/env python3
"""Full 91-scan Locked-Test Evaluation + Visual Audit (Axial + 2.5x Zoom + Coronal)
of Overnight MRI2CT v5 Upgrades: v5-PhotoSharp-Clean (29M) & v5-WM-Refine / v5-WM-Plus (240M FLUX.2).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath("tools/m1"))
sys.path.insert(0, os.path.abspath("scripts_v2"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2

import build_flux2_latents_cache as FL2
import train_mri2ct_v4 as M4
import train_mri2ct_v5 as M5
import train_mri2ct_v5_flux2_wm as WM
import eval_mri2ct_v5_locked_test as EV5


def win_norm(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hires-dir", default="data/v2_cache/mri2ct_v5_hires")
    ap.add_argument("--lat-dir", default="data/v2_cache/flux2_latents")
    ap.add_argument("--v5sharp-prior-dir", default="data/v2_cache/flux2_v5sharp_priors")
    ap.add_argument("--judge-ckpt", default="out/pigment101/p101-229M-160-r2/pigment101_best_mac100.pt")
    ap.add_argument("--out-dir", default="out/mri2ct_v5/locked_test_wm_upgrades")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    test_cache = M5.HiResVolumeCache(args.hires_dir, {"locked_test"})
    lat_v4 = WM.Flux2LatentCache(args.lat_dir, {"locked_test"}, prior_dir="")
    lat_v5 = WM.Flux2LatentCache(args.lat_dir, {"locked_test"}, prior_dir=args.v5sharp_prior_dir)
    lat_v4_idx = {e["key"]: i for i, e in enumerate(lat_v4.entries)}
    lat_v5_idx = {e["key"]: i for i, e in enumerate(lat_v5.entries)}
    meta_by_key = {e["key"]: e for e in test_cache.entries}
    N = len(test_cache)
    print(f"Loaded 91-scan locked test: N={N}", flush=True)

    # Pick 3 showcase cases (one per cohort: sunyatsen, synthrad2023, synthrad2025)
    showcase_keys = []
    seen_ds = set()
    for e in test_cache.entries:
        if e["dataset"] not in seen_ds:
            seen_ds.add(e["dataset"])
            showcase_keys.append(e["key"])
    showcase_set = set(showcase_keys)
    psd_keys = set(e["key"] for e in test_cache.entries[::5])

    j_net, j_res, j_phys = M4.load_frozen_p101(args.judge_ckpt, dev)
    results = {"n_locked_test": N, "models": {}}

    vis = {}
    for k in showcase_keys:
        i = [j for j, e in enumerate(test_cache.entries) if e["key"] == k][0]
        it = test_cache.get(i, cache_in_ram=False)
        vis[k] = {
            "dataset": it["dataset"],
            "t1": it["t1_u16"].astype(np.float32) / 65535.0,
            "gt": it["hu_i16"].astype(np.float32),
            "preds": {},
        }

    # 1. Visual references (v5-Sharp & v5-PhotoSharp) on 3 showcase cases + FULL 91-scan eval on v5-PhotoSharp-Clean!
    for mname, ck_p, full_eval in [
        ("v5_sharp", "out/mri2ct_v5/sharp/mri2ct_v5_best.pt", False),
        ("v5_photosharp", "out/mri2ct_v5/photosharp/mri2ct_v5_last.pt", False),
        ("v5_photo_clean_best", "out/mri2ct_v5/photosharp_clean/mri2ct_v5_best.pt", True),
        ("v5_photo_clean_last", "out/mri2ct_v5/photosharp_clean/mri2ct_v5_last.pt", True),
    ]:
        if not os.path.exists(ck_p):
            continue
        tm = time.time()
        ck = torch.load(ck_p, map_location=dev, weights_only=False)
        net = M5.MRI2CTv5HiResNet3D(c=tuple(ck["channels"]), use_noise=True).to(dev)
        net.load_state_dict(ck["state"])
        net.eval()
        n_par = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
        rows = []
        idxs = range(N) if full_eval else [j for j, e in enumerate(test_cache.entries) if e["key"] in showcase_set]
        for i in idxs:
            it = test_cache.get(i, cache_in_ram=False)
            t1_hi = torch.from_numpy(it["t1_u16"].astype(np.float32) / 65535.0)[None, None].to(dev)
            hu_gt = torch.from_numpy(it["hu_i16"].astype(np.float32))[None, None].to(dev)
            pr_128 = torch.from_numpy(it["prior_hu_128_i16"].astype(np.float32))[None, None].to(dev)
            pr_hi = F.interpolate(pr_128, size=M5.HI_RES, mode="trilinear", align_corners=False)
            hu_pr = M5.predict_full_hires(net, t1_hi, pr_hi, it["style_id"], dev, noise_scale=1.0, seed=7000 + i)
            if full_eval:
                r, _ = EV5.compute_scan_metrics(hu_pr, hu_gt, it, j_net, j_res, j_phys, dev, want_psd=(it["key"] in psd_keys))
                r["key"] = it["key"]
                rows.append(r)
            if it["key"] in showcase_set:
                vis[it["key"]]["preds"][mname] = hu_pr[0, 0].cpu().numpy()
        del net
        torch.cuda.empty_cache()
        if full_eval:
            el = time.time() - tm
            splits = EV5.summarize_per_scan(rows, meta_by_key)
            results["models"][mname] = {"params_m": n_par, "best_ep": int(ck.get("best_ep", -1)), "sec_per_scan": round(el / N, 2), "splits": splits}
            am = splits["all_locked_test"]["metrics"]
            v2m = splits["v2_new_locked_test"]["metrics"]
            print(f"[{mname:22s}] ALL(91): Head={am['head_hu_mae']:.1f} Br={am['brain_hu_mae']:.2f} Bone={am['bone_hu_mae']:.1f} PSNR={am['psnr']:.2f} SSIM={am['ssim']:.4f} FFT={am['hf_fft_err']:.4f} GR={am['grad_ratio']:.3f} Judge={am['judge_mac100']:.4f}/{am['judge_m1']:.4f} | v2(9): {v2m['head_hu_mae']:.1f}/{v2m['brain_hu_mae']:.2f}/{v2m['judge_mac100']:.4f} ({el:.1f}s)", flush=True)

    # 2. FLUX.2 3D World Model Upgrades (v5-WM-Plus K=1 & v5-WM-Refine K=1/K=2)
    vae = AutoencoderKLFlux2.from_pretrained(FL2.FLUX2_DIR, subfolder="vae", torch_dtype=torch.bfloat16).to(dev).eval()
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(dev, vae.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(dev, vae.dtype)

    for base_name, ck_p, lcache, lidx, def_mode, do_k2 in [
        ("v5_wm_plus_best", "out/mri2ct_v5/flux2_wm_bridge_plus/mri2ct_v5_flux2_wm_best.pt", lat_v4, lat_v4_idx, "ar", False),
        ("v5_wm_refine_best", "out/mri2ct_v5/flux2_wm_refine/mri2ct_v5_flux2_wm_best.pt", lat_v5, lat_v5_idx, "hann", True),
    ]:
        if not os.path.exists(ck_p):
            continue
        tm = time.time()
        ck = torch.load(ck_p, map_location=dev, weights_only=False)
        net = WM.Flux2VolumetricWorldModelDiT(lat_ch=128, dim=ck["dim"], depth=ck["depth"], heads=ck["heads"]).to(dev)
        net.load_state_dict(ck["state"])
        net.eval()
        bsig = float(ck.get("bridge_sigma", 0.28))
        rmode = str(ck.get("rollout_mode", def_mode))
        n_par = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)

        rows_k1, rows_k2 = [], []
        for i in range(N):
            it = test_cache.get(i, cache_in_ram=False)
            lit = lcache.get(lidx[it["key"]], cache_in_ram=False)
            hu_gt = torch.from_numpy(it["hu_i16"].astype(np.float32))[None, None].to(dev)
            p1 = WM.rollout_full_volume_wm(net, lit["t1_lat"], lit["pr_lat"], it["style_id"], dev, n_steps=8, seed=8000 + i, bridge_sigma=bsig, rollout_mode=rmode)
            rgb1 = FL2.unpad_from_256(FL2.decode_flux2_batch(vae, p1, bn_mean, bn_std, bs=64))
            hu_pr1 = FL2.flux_rgb_to_hu_v2(rgb1)[:, 0].permute(1, 2, 0)[None, None].contiguous()
            r1, _ = EV5.compute_scan_metrics(hu_pr1, hu_gt, it, j_net, j_res, j_phys, dev, want_psd=(it["key"] in psd_keys))
            r1["key"] = it["key"]
            rows_k1.append(r1)
            if it["key"] in showcase_set:
                vis[it["key"]]["preds"][f"{base_name}_k1"] = hu_pr1[0, 0].cpu().numpy()
            if do_k2:
                p2 = WM.rollout_full_volume_wm(net, lit["t1_lat"], lit["pr_lat"], it["style_id"], dev, n_steps=8, seed=9000 + i, bridge_sigma=bsig, rollout_mode=rmode)
                rgb2 = FL2.unpad_from_256(FL2.decode_flux2_batch(vae, 0.5 * (p1 + p2), bn_mean, bn_std, bs=64))
                hu_pr2 = FL2.flux_rgb_to_hu_v2(rgb2)[:, 0].permute(1, 2, 0)[None, None].contiguous()
                r2, _ = EV5.compute_scan_metrics(hu_pr2, hu_gt, it, j_net, j_res, j_phys, dev, want_psd=(it["key"] in psd_keys))
                r2["key"] = it["key"]
                rows_k2.append(r2)
                if it["key"] in showcase_set:
                    vis[it["key"]]["preds"][f"{base_name}_k2"] = hu_pr2[0, 0].cpu().numpy()
        del net
        torch.cuda.empty_cache()
        el = time.time() - tm
        pairs = [("k1", rows_k1, 0.5 if do_k2 else 1.0)] + ([("k2", rows_k2, 1.0)] if do_k2 else [])
        for suf, rows, fac in pairs:
            mname = f"{base_name}_{suf}"
            splits = EV5.summarize_per_scan(rows, meta_by_key)
            results["models"][mname] = {"params_m": n_par, "best_ep": int(ck.get("best_ep", -1)), "bridge_sigma": bsig, "rollout_mode": rmode, "sec_per_scan": round(el * fac / N, 2), "splits": splits}
            am = splits["all_locked_test"]["metrics"]
            v2m = splits["v2_new_locked_test"]["metrics"]
            print(f"[{mname:22s}] ALL(91): Head={am['head_hu_mae']:.1f} Br={am['brain_hu_mae']:.2f} Bone={am['bone_hu_mae']:.1f} PSNR={am['psnr']:.2f} SSIM={am['ssim']:.4f} FFT={am['hf_fft_err']:.4f} GR={am['grad_ratio']:.3f} Judge={am['judge_mac100']:.4f}/{am['judge_m1']:.4f} | v2(9): {v2m['head_hu_mae']:.1f}/{v2m['brain_hu_mae']:.2f}/{v2m['judge_mac100']:.4f}", flush=True)

    with open(os.path.join(args.out_dir, "wm_and_photoclean_91scans.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Render side-by-side visual audit PNG (Axial Brain + 2.5x Zoom + Coronal 3D)
    cols = [
        ("gt", "Ground-Truth CT"),
        ("v5_sharp", "v5-Sharp (29M)"),
        ("v5_photosharp", "v5-PhotoSharp"),
        ("v5_photo_clean_best", "v5-PhotoClean"),
        ("v5_wm_plus_best_k1", "WM-Plus (240M)"),
        ("v5_wm_refine_best_k1", "WM-Refine (K=1)"),
        ("v5_wm_refine_best_k2", "WM-Refine (K=2)"),
    ]
    cols = [(k, t) for k, t in cols if k == "gt" or any(k in vis[sk]["preds"] for sk in showcase_keys)]
    fig, axes = plt.subplots(len(showcase_keys) * 3, len(cols), figsize=(3.0 * len(cols), 2.8 * len(showcase_keys) * 3), facecolor="#0B0F17")
    for ci, sk in enumerate(showcase_keys):
        d = vis[sk]
        z_mid, y_mid = 88, 128
        for j, (ckey, ttl) in enumerate(cols):
            vol = d["gt"] if ckey == "gt" else d["preds"][ckey]
            ax1 = axes[ci * 3, j]
            sl = np.rot90(win_norm(vol[:, :, z_mid], 0, 80))
            ax1.imshow(sl, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax1.set_xticks([]); ax1.set_yticks([])
            if ci == 0: ax1.set_title(ttl, color="white", fontsize=9.5, fontweight="bold")
            if j == 0: ax1.set_ylabel(f"{d['dataset']}\nAxial Brain", color="#93C5FD", fontsize=8.5, fontweight="bold")

            ax2 = axes[ci * 3 + 1, j]
            H, W = sl.shape
            ax2.imshow(sl[H//4:3*H//4, W//4:3*W//4], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax2.set_xticks([]); ax2.set_yticks([])
            if j == 0: ax2.set_ylabel(f"{d['dataset']}\n2x Cortical Zoom", color="#93C5FD", fontsize=8.5, fontweight="bold")

            ax3 = axes[ci * 3 + 2, j]
            ax3.imshow(np.rot90(win_norm(vol[:, y_mid, :], 0, 80)), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax3.set_xticks([]); ax3.set_yticks([])
            if j == 0: ax3.set_ylabel(f"{d['dataset']}\nCoronal 3D", color="#93C5FD", fontsize=8.5, fontweight="bold")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(args.out_dir, "wm_and_photoclean_audit.png"), facecolor="#0B0F17", dpi=150)
    plt.close(fig)
    print(f"SAVED wm_and_photoclean_91scans.json + wm_and_photoclean_audit.png in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
