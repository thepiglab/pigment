#!/usr/bin/env python3
"""Encode native 0.67mm v5-Sharp synthetic CTs into FLUX.2 32-ch VAE latents
(pr_lat only, ~5.5 GB total) so v5-WM-Refine bridges directly from v5-Sharp
(Head 72.2 HU / Judge 0.805) to authentic 3D clinical CT micro-texture!
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath("tools/m1"))
sys.path.insert(0, os.path.abspath("scripts_v2"))

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2

import build_flux2_latents_cache as FL2
import train_mri2ct_v5 as M5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v5-ckpt", default="out/mri2ct_v5/sharp/mri2ct_v5_best.pt")
    ap.add_argument("--hires-dir", default="data/v2_cache/mri2ct_v5_hires")
    ap.add_argument("--lat-index", default="data/v2_cache/flux2_latents/index.json")
    ap.add_argument("--out-dir", default="data/v2_cache/flux2_v5sharp_priors")
    ap.add_argument("--noise-scale", type=float, default=1.0)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.lat_index) as f:
        idx = json.load(f)
    entries = idx["entries"]
    print(f"Building v5-Sharp FLUX.2 priors for {len(entries)} scans -> {args.out_dir}", flush=True)

    ck = torch.load(args.v5_ckpt, map_location=dev, weights_only=False)
    v5_net = M5.MRI2CTv5HiResNet3D(c=tuple(ck["channels"]), use_noise=True).to(dev)
    v5_net.load_state_dict(ck["state"])
    v5_net.eval()

    vae = AutoencoderKLFlux2.from_pretrained(FL2.FLUX2_DIR, subfolder="vae", torch_dtype=torch.bfloat16).to(dev).eval()
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(dev, vae.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(dev, vae.dtype)

    done = 0
    audited = set()
    with torch.no_grad():
        for i, e in enumerate(entries, 1):
            key = e["key"]
            out_p = os.path.join(args.out_dir, f"{key}.npz")
            if os.path.exists(out_p) and os.path.getsize(out_p) > 200000:
                done += 1
                continue
            zh = np.load(os.path.join(args.hires_dir, f"{key}.npz"), allow_pickle=False)
            t1_hi = torch.from_numpy(zh["t1_u16"].astype(np.float32) / 65535.0)[None, None].to(dev)
            pr_128 = torch.from_numpy(zh["prior_hu_128_i16"].astype(np.float32))[None, None].to(dev)
            pr_hi = F.interpolate(pr_128, size=M5.HI_RES, mode="trilinear", align_corners=False)

            hu_v5 = M5.predict_full_hires(
                v5_net, t1_hi, pr_hi, int(e["style_id"]), dev,
                noise_scale=args.noise_scale, seed=7000 + i,
            )  # (1, 1, 224, 256, 160)
            hu_z = hu_v5[0, 0].permute(2, 0, 1).unsqueeze(1).contiguous()  # (160, 1, 224, 256)
            pr_lat = FL2.encode_flux2_batch(vae, FL2.pad_to_256(FL2.hu_to_flux_rgb(hu_z)), bn_mean, bn_std, bs=64)

            if e["split"] == "val" and e["dataset"] not in audited:
                audited.add(e["dataset"])
                hu_gt_z = torch.from_numpy(zh["hu_i16"].astype(np.float32)).permute(2, 0, 1).unsqueeze(1).to(dev)
                dec = FL2.unpad_from_256(FL2.decode_flux2_batch(vae, pr_lat, bn_mean, bn_std, bs=64))
                hu_rec = FL2.flux_rgb_to_hu_v2(dec)
                hm = hu_gt_z > -500.0
                bm = (hu_gt_z > 0.0) & (hu_gt_z < 80.0)
                print(
                    f"  [v5-Sharp->FLUX2VAE VAL {e['dataset']:13s}] "
                    f"HeadMAE={float((hu_rec-hu_gt_z).abs()[hm].mean()):.2f}HU "
                    f"BrainMAE={float((hu_rec-hu_gt_z).abs()[bm].mean()):.2f}HU",
                    flush=True,
                )

            tmp = f"{out_p}.tmp.npz"
            np.savez(tmp, pr_lat=pr_lat.numpy())
            os.replace(tmp, out_p)
            done += 1
            if i % 60 == 0 or i == len(entries):
                print(f"  [v5-Sharp priors {i}/{len(entries)}] done={done} elapsed={time.time()-t0:.1f}s", flush=True)

    print(f"DONE v5-Sharp FLUX.2 priors ({done} scans) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
