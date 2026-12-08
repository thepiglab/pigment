#!/usr/bin/env python3
"""91-scan Locked-Test Eval + Visual Audit PNG for v5-WM-Refine-v2 (sigma=0.12, Hann zero-drift)."""
import json, os, sys, time
sys.path.insert(0, os.path.abspath("tools/m1"))
sys.path.insert(0, os.path.abspath("scripts_v2"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers import AutoencoderKLFlux2

import build_flux2_latents_cache as FL2
import train_mri2ct_v4 as M4
import train_mri2ct_v5 as M5
import train_mri2ct_v5_flux2_wm as WM
import eval_mri2ct_v5_locked_test as EV5


def win_norm(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def main():
    t0 = time.time()
    out_dir = "out/mri2ct_v5/locked_test_wm_upgrades"
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_cache = M5.HiResVolumeCache("data/v2_cache/mri2ct_v5_hires", {"locked_test"})
    lat_v5 = WM.Flux2LatentCache("data/v2_cache/flux2_latents", {"locked_test"}, prior_dir="data/v2_cache/flux2_v5sharp_priors")
    lidx = {e["key"]: i for i, e in enumerate(lat_v5.entries)}
    meta_by_key = {e["key"]: e for e in test_cache.entries}
    N = len(test_cache)

    showcase_keys, seen_ds = [], set()
    for e in test_cache.entries:
        if e["dataset"] not in seen_ds:
            seen_ds.add(e["dataset"])
            showcase_keys.append(e["key"])
    showcase_set = set(showcase_keys)
    psd_keys = set(e["key"] for e in test_cache.entries[::5])

    j_net, j_res, j_phys = M4.load_frozen_p101("out/pigment101/p101-229M-160-r2/pigment101_best_mac100.pt", dev)
    vae = AutoencoderKLFlux2.from_pretrained(FL2.FLUX2_DIR, subfolder="vae", torch_dtype=torch.bfloat16).to(dev).eval()
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(dev, vae.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(dev, vae.dtype)

    ck = torch.load("out/mri2ct_v5/flux2_wm_refine_v2/mri2ct_v5_flux2_wm_best.pt", map_location=dev, weights_only=False)
    net = WM.Flux2VolumetricWorldModelDiT(lat_ch=128, dim=ck["dim"], depth=ck["depth"], heads=ck["heads"]).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    bsig = float(ck.get("bridge_sigma", 0.12))
    rmode = str(ck.get("rollout_mode", "hann"))
    n_par = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)

    vis = {}
    rows_k1, rows_k2 = [], []
    tm = time.time()
    for i in range(N):
        it = test_cache.get(i, cache_in_ram=False)
        lit = lat_v5.get(lidx[it["key"]], cache_in_ram=False)
        hu_gt = torch.from_numpy(it["hu_i16"].astype(np.float32))[None, None].to(dev)

        p1 = WM.rollout_full_volume_wm(net, lit["t1_lat"], lit["pr_lat"], it["style_id"], dev, n_steps=8, seed=8000 + i, bridge_sigma=bsig, rollout_mode=rmode)
        p2 = WM.rollout_full_volume_wm(net, lit["t1_lat"], lit["pr_lat"], it["style_id"], dev, n_steps=8, seed=9000 + i, bridge_sigma=bsig, rollout_mode=rmode)

        rgb1 = FL2.unpad_from_256(FL2.decode_flux2_batch(vae, p1, bn_mean, bn_std, bs=64))
        hu_pr1 = FL2.flux_rgb_to_hu_v2(rgb1)[:, 0].permute(1, 2, 0)[None, None].contiguous()
        rgb2 = FL2.unpad_from_256(FL2.decode_flux2_batch(vae, 0.5 * (p1 + p2), bn_mean, bn_std, bs=64))
        hu_pr2 = FL2.flux_rgb_to_hu_v2(rgb2)[:, 0].permute(1, 2, 0)[None, None].contiguous()

        r1, _ = EV5.compute_scan_metrics(hu_pr1, hu_gt, it, j_net, j_res, j_phys, dev, want_psd=(it["key"] in psd_keys))
        r1["key"] = it["key"]
        rows_k1.append(r1)
        r2, _ = EV5.compute_scan_metrics(hu_pr2, hu_gt, it, j_net, j_res, j_phys, dev, want_psd=(it["key"] in psd_keys))
        r2["key"] = it["key"]
        rows_k2.append(r2)

        if it["key"] in showcase_set:
            vis[it["key"]] = {
                "dataset": it["dataset"],
                "gt": it["hu_i16"].astype(np.float32),
                "k1": hu_pr1[0, 0].cpu().numpy(),
                "k2": hu_pr2[0, 0].cpu().numpy(),
            }
    el = time.time() - tm

    jp = os.path.join(out_dir, "wm_and_photoclean_91scans.json")
    results = json.load(open(jp)) if os.path.exists(jp) else {"n_locked_test": N, "models": {}}
    for suf, rows, fac in [("k1", rows_k1, 0.5), ("k2", rows_k2, 1.0)]:
        mname = f"v5_wm_refine_v2_{suf}"
        splits = EV5.summarize_per_scan(rows, meta_by_key)
        results["models"][mname] = {"params_m": n_par, "best_ep": int(ck.get("best_ep", -1)), "bridge_sigma": bsig, "rollout_mode": rmode, "sec_per_scan": round(el * fac / N, 2), "splits": splits}
        am = splits["all_locked_test"]["metrics"]
        v1m = splits["v1_old_locked_test"]["metrics"]
        v2m = splits["v2_new_locked_test"]["metrics"]
        print(f"[{mname:22s}] ALL(91): Head={am['head_hu_mae']:.1f} Br={am['brain_hu_mae']:.2f} Bone={am['bone_hu_mae']:.1f} PSNR={am['psnr']:.2f} SSIM={am['ssim']:.4f} FFT={am['hf_fft_err']:.4f} GR={am['grad_ratio']:.3f} Judge={am['judge_mac100']:.4f}/{am['judge_m1']:.4f} | v1(82): {v1m['head_hu_mae']:.1f}/{v1m['brain_hu_mae']:.2f}/{v1m['judge_mac100']:.4f} | v2(9): {v2m['head_hu_mae']:.1f}/{v2m['brain_hu_mae']:.2f}/{v2m['judge_mac100']:.4f}", flush=True)
    with open(jp, "w") as f:
        json.dump(results, f, indent=2)

    cols = [("gt", "Ground-Truth CT"), ("k1", "v5-WM-Refine-v2 (K=1)"), ("k2", "v5-WM-Refine-v2 (K=2)")]
    fig, axes = plt.subplots(len(showcase_keys) * 3, len(cols), figsize=(3.4 * len(cols), 2.9 * len(showcase_keys) * 3), facecolor="#0B0F17")
    for ci, sk in enumerate(showcase_keys):
        d = vis[sk]
        for j, (ckey, ttl) in enumerate(cols):
            vol = d[ckey]
            sl = np.rot90(win_norm(vol[:, :, 88], 0, 80))
            H, W = sl.shape
            for r_off, (img, lbl) in enumerate([
                (sl, "Axial Brain"),
                (sl[H//4:3*H//4, W//4:3*W//4], "2x Cortical Zoom"),
                (np.rot90(win_norm(vol[:, 128, :], 0, 80)), "Coronal 3D"),
            ]):
                ax = axes[ci * 3 + r_off, j]
                ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                if ci == 0 and r_off == 0: ax.set_title(ttl, color="white", fontsize=10, fontweight="bold")
                if j == 0: ax.set_ylabel(f"{d['dataset']}\n{lbl}", color="#93C5FD", fontsize=8.5, fontweight="bold")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out_dir, "wm_refine_v2_audit.png"), facecolor="#0B0F17", dpi=150)
    plt.close(fig)
    print(f"DONE eval_wm_refine_v2 in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
