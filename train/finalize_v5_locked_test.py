#!/usr/bin/env python3
"""Fast (~5 min) Finalizer for MRI2CT v5 + FLUX.2 Locked Test:
Uses exact 91-scan locked-test metrics already computed in partial_summary_8models_91scans.json,
computes 3D Radial FFT PSD across 6 locked-test scans (2/cohort), exports all 3 multi-model
interactive Space .npz stacks, renders all 4 publication figures, and writes clean locked_test_v5_flux2.json.
"""
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.abspath("train"))

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel

import build_flux2_latents_cache as FL2
import train_mri2ct_v5 as M5
import train_mri2ct_v5_flux2_wm as WM
import train_mri2ct_v5_flux2_lora as LORA
import train_mri2ct_v5_flux2_nonar as NONAR
import eval_mri2ct_v5_locked_test as EV

OUT_DIR = "out/mri2ct_v5/locked_test_eval"
PARTIAL_JSON = os.path.join(OUT_DIR, "partial_summary_8models_91scans.json")
HIRES_DIR = "data/v2_cache/mri2ct_v5_hires"
LAT_DIR = "data/v2_cache/flux2_latents"


@torch.no_grad()
def main():
    t0 = time.time()
    os.makedirs(os.path.join(OUT_DIR, "space_samples_v5"), exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(PARTIAL_JSON) as f:
        summary_models = json.load(f)

    test_cache = M5.HiResVolumeCache(HIRES_DIR, {"locked_test"})
    lat_cache = WM.Flux2LatentCache(LAT_DIR, {"locked_test"})
    lat_by_key = {e["key"]: i for i, e in enumerate(lat_cache.entries)}
    idx_by_key = {e["key"]: i for i, e in enumerate(test_cache.entries)}

    showcase_cases = []
    psd_keys = []
    for ds, st_want, fname, title in [
        ("sunyatsen", 0, "case_1_sunyatsen.npz", "Sun Yat-sen (CT-BRAIN)"),
        ("synthrad2023", 2, "case_2_synthrad2023.npz", "SynthRAD2023 (Brain RT)"),
        ("synthrad2025", 3, "case_3_synthrad2025.npz", "SynthRAD2025 (Head & Neck RT)"),
    ]:
        cands = [e for e in test_cache.entries if e["dataset"] == ds and e["style_id"] == st_want]
        if not cands:
            cands = [e for e in test_cache.entries if e["dataset"] == ds]
        showcase_cases.append({"key": cands[0]["key"], "dataset": ds, "style_id": int(cands[0]["style_id"]), "filename": fname, "title": title})
        for e in cands[:2]:
            psd_keys.append(e["key"])
    showcase_key_set = {c["key"] for c in showcase_cases}

    print(f"Finalizing 4 figures + 3 Space samples + 6-scan 3D FFT PSD from {len(summary_models)} locked-test models...", flush=True)

    # Load 6 target volumes
    vols = {}
    for k in psd_keys:
        it = test_cache.get(idx_by_key[k], cache_in_ram=False)
        lit = lat_cache.get(lat_by_key[k], cache_in_ram=False)
        t1_hi = torch.from_numpy(it["t1_u16"].astype(np.float32) / 65535.0)[None, None].to(dev)
        hu_gt = torch.from_numpy(it["hu_i16"].astype(np.float32))[None, None].to(dev)
        pr_128 = torch.from_numpy(it["prior_hu_128_i16"].astype(np.float32))[None, None].to(dev)
        pr_hi = F.interpolate(pr_128, size=M5.HI_RES, mode="trilinear", align_corners=False)
        vols[k] = {
            "style_id": int(it["style_id"]),
            "t1_hi_t": t1_hi,
            "hu_gt_t": hu_gt,
            "pr_hi_t": pr_hi,
            "t1_lat": lit["t1_lat"],
            "pr_lat": lit["pr_lat"],
        }

    showcase_vols = {
        k: {
            "t1_hi": vols[k]["t1_hi_t"][0, 0].cpu().numpy(),
            "hu_gt": vols[k]["hu_gt_t"][0, 0].cpu().numpy(),
            "preds": {"v4_fullhu_28m": vols[k]["pr_hi_t"][0, 0].cpu().numpy()},
        }
        for k in showcase_key_set
    }

    all_psd = defaultdict(list)
    gt_psd_list = []
    psd_freqs = None

    def add_psd(mname, hu_t):
        nonlocal psd_freqs
        br = torch.clamp(hu_t[:, :, 48:176, 64:192, 32:128] / 80.0, 0.0, 1.0)
        fr, p = EV.radial_fft_psd(br, n_bins=24)
        psd_freqs = fr
        if mname == "ground_truth":
            gt_psd_list.append(p)
        else:
            all_psd[mname].append(p)

    # 1. GT & v4-FullHU
    for k in psd_keys:
        add_psd("ground_truth", vols[k]["hu_gt_t"])
        add_psd("v4_fullhu_28m", vols[k]["pr_hi_t"])

    # 2. v5-Clean & v5-PhotoSharp
    for mname, ck_p, use_n in [
        ("v5_clean_29m", "out/mri2ct_v5/clean/mri2ct_v5_best.pt", False),
        ("v5_photosharp_29m", "out/mri2ct_v5/photosharp/mri2ct_v5_last.pt", True),
    ]:
        ck = torch.load(ck_p, map_location=dev, weights_only=False)
        net = M5.MRI2CTv5HiResNet3D(c=tuple(ck["channels"]), use_noise=use_n).to(dev)
        net.load_state_dict(ck["state"]); net.eval()
        for idx_k, k in enumerate(psd_keys):
            v = vols[k]
            hu_pr = M5.predict_full_hires(net, v["t1_hi_t"], v["pr_hi_t"], v["style_id"], dev, noise_scale=1.0 if use_n else 0.0, seed=7000 + idx_k)
            add_psd(mname, hu_pr)
            if k in showcase_key_set:
                showcase_vols[k]["preds"][mname] = hu_pr[0, 0].cpu().numpy()
        del net; torch.cuda.empty_cache()

    # 3. Shared FLUX.2 VAE
    vae = AutoencoderKLFlux2.from_pretrained(FL2.FLUX2_DIR, subfolder="vae", torch_dtype=torch.bfloat16).to(dev).eval()
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(dev, vae.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(dev, vae.dtype)

    # 4. v5-WM-Bridge (K=1)
    ck = torch.load("out/mri2ct_v5/flux2_wm_bridge/mri2ct_v5_flux2_wm_best.pt", map_location=dev, weights_only=False)
    net = WM.Flux2VolumetricWorldModelDiT(lat_ch=128, dim=ck["dim"], depth=ck["depth"], heads=ck["heads"]).to(dev)
    net.load_state_dict(ck["state"]); net.eval()
    bsig = float(ck.get("bridge_sigma", 0.45))
    for idx_k, k in enumerate(psd_keys):
        v = vols[k]
        p1 = WM.rollout_full_volume_wm(net, v["t1_lat"], v["pr_lat"], v["style_id"], dev, n_steps=8, seed=8000 + idx_k, bridge_sigma=bsig)
        rgb1 = FL2.unpad_from_256(FL2.decode_flux2_batch(vae, p1, bn_mean, bn_std, bs=64))
        hu_pr1 = FL2.flux_rgb_to_hu_v2(rgb1)[:, 0].permute(1, 2, 0)[None, None].contiguous()
        add_psd("v5_wm_bridge_240m_k1", hu_pr1)
        if k in showcase_key_set:
            showcase_vols[k]["preds"]["v5_wm_bridge_240m_k1"] = hu_pr1[0, 0].cpu().numpy()
    del net; torch.cuda.empty_cache()

    # 5. v5-FLUX2-LoRA-3D (merged LoRA, 6 scans -> ~3 min!)
    ck = torch.load("out/mri2ct_v5/flux2_lora_3d/mri2ct_v5_flux2_lora_nonar_best.pt", map_location="cpu", weights_only=False)
    prompts_doc = torch.load(os.path.join(LAT_DIR, "style_prompts.pt"), map_location="cpu", weights_only=False)
    pe_all = prompts_doc["prompt_embeds"].to(dev, dtype=torch.bfloat16)
    txt_ids = prompts_doc["text_ids"][0].to(dev)
    img_ids = LORA.build_flux2_ids(16, 16, device=dev)
    tr = Flux2Transformer2DModel.from_pretrained(FL2.FLUX2_DIR, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev)
    LORA.inject_flux2_lora(tr, rank=int(ck["rank"]), alpha=float(ck["alpha"]))
    with torch.no_grad():
        for nm, p in tr.named_parameters():
            if nm in ck["lora_state"]:
                p.copy_(ck["lora_state"][nm].to(p.device, p.dtype))
    EV.merge_flux2_lora_into_base(tr)
    tr.eval()
    for idx_k, k in enumerate(psd_keys):
        v = vols[k]
        enc_h1 = pe_all[v["style_id"]:v["style_id"] + 1]
        plat = NONAR.predict_volume_flux2_nonar(tr, v["t1_lat"], v["pr_lat"], v["style_id"], enc_h1, img_ids, txt_ids, dev, n_steps=10, bs_z=80, seed=6000 + idx_k, bridge_sigma=0.0)
        rgb = FL2.unpad_from_256(FL2.decode_flux2_batch(vae, plat, bn_mean, bn_std, bs=64))
        hu_pr = FL2.flux_rgb_to_hu_v2(rgb)[:, 0].permute(1, 2, 0)[None, None].contiguous()
        add_psd("v5_flux2_lora_3d_4b", hu_pr)
        if k in showcase_key_set:
            showcase_vols[k]["preds"]["v5_flux2_lora_3d_4b"] = hu_pr[0, 0].cpu().numpy()
    del tr; torch.cuda.empty_cache()

    psd_data = {
        "freqs": [round(float(f), 4) for f in psd_freqs],
        "n_scans": len(gt_psd_list),
        "curves": {
            "ground_truth": [round(float(v), 4) for v in np.mean(gt_psd_list, axis=0)],
            **{k: [round(float(v), 4) for v in np.mean(vlist, axis=0)] for k, vlist in all_psd.items()},
        },
    }

    # Save 3 multi-model Space samples
    space_index = []
    for case in showcase_cases:
        d = showcase_vols[case["key"]]
        out_npz = os.path.join(OUT_DIR, "space_samples_v5", case["filename"])
        save_preds = {}
        for k_src, k_dst in [
            ("v4_fullhu_28m", "v4_hu_i16"),
            ("v5_photosharp_29m", "v5_photosharp_hu_i16"),
            ("v5_wm_bridge_240m_k1", "v5_wm_bridge_hu_i16"),
            ("v5_flux2_lora_3d_4b", "v5_flux2_lora_hu_i16"),
        ]:
            if k_src in d["preds"]:
                save_preds[k_dst] = d["preds"][k_src]
        EV.save_space_sample(out_npz, d["t1_hi"], d["hu_gt"], save_preds)
        space_index.append({
            "file": case["filename"],
            "title": case["title"],
            "cohort": case["dataset"],
            "style_id": case["style_id"],
            "split": "locked_test",
            "shape": [160, 192, 128],
            "models": sorted(list(save_preds.keys())),
        })
    with open(os.path.join(OUT_DIR, "space_samples_v5", "index.json"), "w") as f:
        json.dump(space_index, f, indent=2)

    # Render all 4 publication figures!
    EV.make_figures(OUT_DIR, showcase_cases, showcase_vols, summary_models, psd_data)

    out_doc = {
        "resolution": list(M5.HI_RES),
        "voxel_mm": 0.67,
        "judge": "Independent Frozen PIGMENT-101 229M (resenc_ms, never used in MRI2CT training)",
        "flux2_decoder": "Black Forest Labs AutoencoderKLFlux2 (Apache 2.0) + pinprick-free despiked flux_rgb_to_hu_v2",
        "splits": {
            "v1_old_locked_test": {"n_scans": 82, "cohorts": ["sunyatsen", "synthrad2023"]},
            "v2_new_locked_test": {"n_scans": 9, "cohorts": ["synthrad2025"]},
            "all_locked_test": {"n_scans": 91, "cohorts": ["sunyatsen", "synthrad2023", "synthrad2025"]},
        },
        "models": summary_models,
        "radial_fft_psd": psd_data,
    }
    with open(os.path.join(OUT_DIR, "locked_test_v5_flux2.json"), "w") as f:
        json.dump(out_doc, f, indent=2)
    print(f"DONE FINALIZE in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
