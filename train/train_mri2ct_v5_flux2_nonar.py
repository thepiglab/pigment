#!/usr/bin/env python3
"""PIGMENT-MRI2CT v5-FLUX2-LoRA-v2 (Zero-Drift Non-AR 3D-Context + Bridge Option):
Fine-tuning Black Forest Labs' Pre-Trained `FLUX.2-klein-base-4B` (Apache 2.0) with ZERO
autoregressive slice-rollout drift!

Native FLUX.2 4D-RoPE Multi-Reference Conditioning (100% non-AR, parallel 3D inference):
  - T=0  (256 tokens): Target CT slice z (noisy during Flow Matching)
  - T=10 (256 tokens): 2.5D Tri-Slice 16-bit T1w MRI [T1_{z-2}, T1_z, T1_{z+2}]
  - T=20 (256 tokens): 3D-Consistent Prior CT at slice z (mildly jittered during training)
  - T=30 (256 tokens): 3D Adjacent-Slice Context: [T1_{z-4}] (or Prior_{z-3}/Prior_{z+3} blend)
                       so EVERY slice sees +/-4 sub-mm slices of 3D cranial anatomy with ZERO AR error compounding!
  - Static Clinical Radiology Prompts (Styles 0..3) evoking BFL's 4B pre-trained prior
  - Pinprick-free `flux_rgb_to_hu_v2` Full-HU (-1024..+2048 HU) decoding
  - Supports 16-step Heun ODE (K=1 photorealistic clinical CT & K=2 crisp low-MAE ensemble!)
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel

import flux2_latents as FL2
import train_v10_frontier as F10
import train_mri2ct_v4 as M4
import train_mri2ct_v5 as M5
import train_mri2ct_v5_flux2_wm as WM
import train_mri2ct_v5_flux2_lora as LORA

FLUX2_DIR = FL2.FLUX2_DIR
HI_RES = M5.HI_RES
HU_MIN, HU_MAX, HU_SPAN = M5.HU_MIN, M5.HU_MAX, M5.HU_SPAN
N_STYLES = 4
N_CLS_101 = M5.N_CLS_101


@torch.no_grad()
def predict_volume_flux2_nonar(transformer, t1_lat_vol, pr_lat_vol, style_id, enc_h_1, img_ids, txt_ids, dev, n_steps=14, bs_z=32, seed=42, bridge_sigma=0.0):
    """Zero-drift parallel 3D volume synthesis: denoises 32 Z-slices simultaneously with 2nd-order Heun ODE.
    When bridge_sigma > 0, runs Rectified Flow Bridge directly from x_1 = z_prior + bridge_sigma * eps -> z_gt!
    """
    transformer.eval()
    Z, C, H, W = t1_lat_vol.shape
    t1_t = torch.from_numpy(t1_lat_vol.astype(np.float32)).to(dev)
    pr_t = torch.from_numpy(pr_lat_vol.astype(np.float32)).to(dev)

    gen = torch.Generator(device=dev).manual_seed(seed)
    n_raw = torch.randn((Z, 256, 128), generator=gen, device=dev, dtype=torch.float32)
    n_prev = torch.cat([n_raw[:1], n_raw[:-1]], dim=0)
    n_next = torch.cat([n_raw[1:], n_raw[-1:]], dim=0)
    n_corr = (0.18 * n_prev + 0.967 * n_raw + 0.18 * n_next)

    sigmas = torch.linspace(1.0, 0.0, n_steps + 1, device=dev)
    t_scale = float(bridge_sigma) if bridge_sigma > 0.0 else 1.0
    out_lat = torch.zeros((Z, C, H, W), device=dev, dtype=torch.float32)

    zm4 = torch.clamp(torch.arange(Z, device=dev) - 4, 0, Z - 1)
    zp4 = torch.clamp(torch.arange(Z, device=dev) + 4, 0, Z - 1)
    ctx_3d_all = 0.5 * (t1_t[zm4] + t1_t[zp4])

    for z0 in range(0, Z, bs_z):
        z1 = min(Z, z0 + bs_z)
        B = z1 - z0
        mri_tok = LORA.pack_lat(t1_t[z0:z1]).to(torch.bfloat16)
        pr_tok_f = LORA.pack_lat(pr_t[z0:z1])
        pr_tok = pr_tok_f.to(torch.bfloat16)
        ctx_tok = LORA.pack_lat(ctx_3d_all[z0:z1]).to(torch.bfloat16)
        enc_h = enc_h_1.expand(B, -1, -1)
        x = (pr_tok_f + float(bridge_sigma) * n_corr[z0:z1]) if bridge_sigma > 0.0 else n_corr[z0:z1].clone()

        for k in range(n_steps):
            s_c, s_n = float(sigmas[k]), float(sigmas[k + 1])
            dt = s_n - s_c
            t_c = torch.full((B,), s_c * t_scale, device=dev, dtype=torch.bfloat16)
            hs = torch.cat([x.to(torch.bfloat16), mri_tok, pr_tok, ctx_tok], dim=1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v1 = transformer(
                    hidden_states=hs, encoder_hidden_states=enc_h, timestep=t_c,
                    img_ids=img_ids, txt_ids=txt_ids, return_dict=False,
                )[0][:, :256].float()
            x_eu = x + dt * v1
            if k < n_steps - 1:
                t_n = torch.full((B,), s_n * t_scale, device=dev, dtype=torch.bfloat16)
                hs2 = torch.cat([x_eu.to(torch.bfloat16), mri_tok, pr_tok, ctx_tok], dim=1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    v2 = transformer(
                        hidden_states=hs2, encoder_hidden_states=enc_h, timestep=t_n,
                        img_ids=img_ids, txt_ids=txt_ids, return_dict=False,
                    )[0][:, :256].float()
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x_eu
        out_lat[z0:z1] = LORA.unpack_lat(x)
    return out_lat


@torch.no_grad()
def evaluate_nonar_val(
    transformer, va_lat_cache, hires_dir, prompts_doc, vae, bn_mean, bn_std,
    judge_net, judge_res, judge_phys, img_ids, dev, n_steps=14, max_scans=18, bridge_sigma=0.0, cache_ram=True
):
    transformer.eval()
    if max_scans < len(va_lat_cache):
        by_ds = defaultdict(list)
        for i, e in enumerate(va_lat_cache.entries):
            by_ds[e["dataset"]].append(i)
        idxs = list(by_ds["synthrad2025"])
        rem = max(0, max_scans - len(idxs))
        # Include Sun Yat-sen soft-tissue (style=0) & SynthRAD2023 cleanly
        sy_soft = [i for i in by_ds["sunyatsen"] if va_lat_cache.entries[i]["style_id"] == 0]
        sy_bone = [i for i in by_ds["sunyatsen"] if va_lat_cache.entries[i]["style_id"] == 1]
        idxs.extend(sy_soft[:max(1, rem // 4)] + sy_bone[:max(1, rem // 4)])
        idxs.extend(by_ds["synthrad2023"][:max(1, rem // 2)])
    else:
        idxs = list(range(len(va_lat_cache)))

    prompt_embeds_all = prompts_doc["prompt_embeds"].to(dev, dtype=torch.bfloat16)
    txt_ids = prompts_doc["text_ids"][0].to(dev)

    by_coh = defaultdict(lambda: defaultdict(list))
    all_m = defaultdict(list)
    for idx in idxs:
        it = va_lat_cache.get(idx, cache_in_ram=cache_ram)
        enc_h_1 = prompt_embeds_all[it["style_id"]:it["style_id"]+1]
        pred_lat = predict_volume_flux2_nonar(
            transformer, it["t1_lat"], it["pr_lat"], it["style_id"],
            enc_h_1, img_ids, txt_ids, dev, n_steps=n_steps, bs_z=32, seed=5000 + idx, bridge_sigma=bridge_sigma,
        )
        rgb = FL2.unpad_from_256(FL2.decode_flux2_batch(vae, pred_lat, bn_mean, bn_std, bs=64))
        hu_z = FL2.flux_rgb_to_hu_v2(rgb)
        hu_pr = hu_z[:, 0].permute(1, 2, 0)[None, None].contiguous()

        zh = np.load(os.path.join(hires_dir, f"{it['key']}.npz"), allow_pickle=False)
        hu_gt = torch.from_numpy(zh["hu_i16"].astype(np.float32))[None, None].to(dev)

        head_m = hu_gt > -500.0
        bone_m = hu_gt > 250.0
        gt_g = M5.grad3d_mag(hu_gt / HU_SPAN)
        skull_edge_m = (hu_gt > -200.0) & (gt_g > 0.08)

        head_mae = float((hu_pr - hu_gt).abs()[head_m].mean().item()) if head_m.any() else 0.0
        bone_mae = float((hu_pr - hu_gt).abs()[bone_m].mean().item()) if bone_m.any() else 0.0
        skull_edge_mae = float((hu_pr - hu_gt).abs()[skull_edge_m].mean().item()) if skull_edge_m.any() else 0.0
        mse = float(((hu_pr - hu_gt) ** 2)[head_m].mean().item()) if head_m.any() else 1.0
        psnr = 10.0 * math.log10((HU_SPAN ** 2) / max(mse, 1e-6))
        ssim = M4.ssim_3d_fast(hu_pr, hu_gt, data_range=HU_SPAN)

        c_pr = hu_pr[:, :, 48:176, 64:192, 32:128]
        c_gt = hu_gt[:, :, 48:176, 64:192, 32:128]
        br_pr = torch.clamp(c_pr / 80.0, 0.0, 1.0)
        br_gt = torch.clamp(c_gt / 80.0, 0.0, 1.0)
        hf_fft = float(M5.fft3d_hf_loss(br_pr, br_gt).item())
        g_ratio = float((M5.grad3d_mag(br_pr).mean() / M5.grad3d_mag(br_gt).mean().clamp_min(1e-5)).item())

        brain_mae = mac100 = m1_d = 0.0
        v4_p = os.path.join("data/v2_cache/mri2ct_fullhu", f"{it['key']}.npz")
        if os.path.exists(v4_p):
            z4 = np.load(v4_p, allow_pickle=False)
            h101_128 = torch.from_numpy(z4["ham101"][16:144, 16:176, 40:136].astype(np.int64))[None].to(dev)
            hu_shift = float(z4["hu_shift"]) if "hu_shift" in z4 else 0.0
            hu_pr_128 = F.interpolate(hu_pr, size=(128, 160, 96), mode="trilinear", align_corners=False)
            hu_gt_128 = F.interpolate(hu_gt, size=(128, 160, 96), mode="trilinear", align_corners=False)
            bm = (h101_128 > 0).unsqueeze(1)
            br_p128 = torch.clamp((hu_pr_128 - hu_shift) / 80.0, 0.0, 1.0)
            br_g128 = torch.clamp((hu_gt_128 - hu_shift) / 80.0, 0.0, 1.0)
            brain_mae = float(((br_p128 - br_g128).abs() * 80.0)[bm].mean().item()) if bm.any() else 0.0

            if judge_net is not None:
                wd_p128 = torch.clamp((hu_pr_128 + 50.0) / 300.0, 0.0, 1.0)
                m2 = torch.cat([br_p128, wd_p128], dim=1)
                pr_in = F.interpolate(m2, size=judge_res, mode="trilinear", align_corners=False) if tuple(judge_res) != (128, 160, 96) else m2
                xj = F10.build_input_channels(pr_in, physics_ch=judge_phys)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    probs = F.softmax(judge_net(xj, return_extra=False).float(), dim=1)
                if tuple(judge_res) != (128, 160, 96):
                    probs = F.interpolate(probs, size=(128, 160, 96), mode="trilinear", align_corners=False)
                probs = probs[0]
                pred = probs.argmax(dim=0)
                gt = h101_128[0]
                m1s = []
                for c1, c2 in ((1, 3), (2, 4)):
                    pm = (probs[c1] + probs[c2]) >= 0.5
                    gm = (gt == c1) | (gt == c2)
                    m1s.append(float((2.0 * (pm & gm).sum() + 1e-6) / (pm.sum() + gm.sum() + 1e-6)))
                m1_d = float(np.mean(m1s))
                pf, gf = pred.reshape(-1), gt.reshape(-1)
                gc = torch.bincount(gf, minlength=N_CLS_101).float()
                pc = torch.bincount(pf, minlength=N_CLS_101).float()
                mc = torch.bincount(gf[pf == gf], minlength=N_CLS_101).float()
                dv = ((2.0 * mc + 1e-6) / (pc + gc + 1e-6)).cpu().numpy()
                gn = gc.cpu().numpy()
                ds_list = [float(dv[c]) for c in range(1, N_CLS_101) if gn[c] > 10]
                mac100 = float(np.mean(ds_list)) if ds_list else 0.0

        ds = it["dataset"]
        for k, v in [
            ("head_hu_mae", head_mae), ("brain_hu_mae", brain_mae), ("bone_hu_mae", bone_mae),
            ("skull_edge_mae", skull_edge_mae), ("psnr", psnr), ("ssim", ssim),
            ("hf_fft_err", hf_fft), ("grad_ratio", g_ratio),
            ("judge_mac100", mac100), ("judge_m1", m1_d),
        ]:
            all_m[k].append(v)
            by_coh[ds][k].append(v)

    summary = {k: round(float(np.mean(v)), 4) for k, v in all_m.items()}
    summary["n_val_eval"] = len(idxs)
    summary["by_cohort"] = {
        ds: {k: round(float(np.mean(v)), 4) for k, v in dm.items()}
        for ds, dm in sorted(by_coh.items())
    }
    return summary


def train_main(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    tr_cache = WM.Flux2LatentCache(args.lat_dir, {"train", "train_extra"})
    va_cache = WM.Flux2LatentCache(args.lat_dir, {"val"})
    prompts_doc = torch.load(os.path.join(args.lat_dir, "style_prompts.pt"), map_location="cpu", weights_only=False)
    prompt_embeds_all = prompts_doc["prompt_embeds"].to(dev, dtype=torch.bfloat16)
    txt_ids = prompts_doc["text_ids"][0].to(dev)

    ds_cnt = defaultdict(float)
    for e in tr_cache.entries:
        ds_cnt[e["dataset"]] += 1.0
    tr_probs = np.array([1.0 / (ds_cnt[e["dataset"]] ** 0.65) for e in tr_cache.entries], dtype=np.float64)
    tr_probs /= tr_probs.sum()

    transformer = Flux2Transformer2DModel.from_pretrained(FLUX2_DIR, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev)
    if args.grad_ckpt:
        transformer.enable_gradient_checkpointing()
    if args.full_ft:
        for p in transformer.parameters():
            p.requires_grad_(True)
        trainable_params = list(transformer.parameters())
        print(f"Full-Weight Non-AR 3D Fine-Tuning FLUX.2-klein-base-4B: trainable={sum(p.numel() for p in trainable_params)/1e6:.1f}M", flush=True)
        ema_state = None
    else:
        trainable_params = LORA.inject_flux2_lora(transformer, rank=args.rank, alpha=args.alpha)
        ema_state = {k: v.detach().float().clone() for k, v in transformer.named_parameters() if v.requires_grad}

    vae = AutoencoderKLFlux2.from_pretrained(FLUX2_DIR, subfolder="vae", torch_dtype=torch.bfloat16).to(dev).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(dev, vae.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(dev, vae.dtype)
    j_net, j_res, j_phys = M4.load_frozen_p101(args.judge_ckpt, dev)

    img_ids = LORA.build_flux2_ids(16, 16, device=dev)
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    total_steps = args.epochs * args.steps_per_ep
    warmup_steps = min(5 * args.steps_per_ep, total_steps // 10)
    rng = np.random.default_rng(args.seed)

    best_score = -1e9
    step = 0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        transformer.train()
        ep_loss = 0.0
        for _ in range(args.steps_per_ep):
            step += 1
            if step <= warmup_steps:
                lr_mult = step / max(1, warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = args.lr * lr_mult

            idxs = rng.choice(len(tr_cache), size=args.batch, replace=True, p=tr_probs)
            b_ct, b_mri, b_pr, b_pr_clean, b_ctx, b_st = [], [], [], [], [], []
            for idx in idxs:
                it = tr_cache.get(int(idx), cache_in_ram=(not args.lazy_disk))
                Z = it["ct_lat"].shape[0]
                zi = int(rng.integers(0, Z))
                zm4 = max(0, zi - 4)
                zp4 = min(Z - 1, zi + 4)

                b_ct.append(it["ct_lat"][zi].astype(np.float32))
                b_mri.append(it["t1_lat"][zi].astype(np.float32))

                pr_orig = it["pr_lat"][zi].astype(np.float32)
                b_pr_clean.append(pr_orig)
                pr = pr_orig
                r_pr = rng.random()
                if r_pr < 0.12:
                    pr = np.zeros_like(pr)
                elif r_pr < 0.55:
                    pr = pr + rng.normal(0.0, 0.10, size=pr.shape).astype(np.float32)
                b_pr.append(pr)

                ctx = 0.5 * (it["t1_lat"][zm4].astype(np.float32) + it["t1_lat"][zp4].astype(np.float32))
                b_ctx.append(ctx)
                b_st.append(it["style_id"])

            z_ct = LORA.pack_lat(torch.from_numpy(np.stack(b_ct)).to(dev, non_blocking=True))
            z_mri = LORA.pack_lat(torch.from_numpy(np.stack(b_mri)).to(dev, non_blocking=True))
            z_pr = LORA.pack_lat(torch.from_numpy(np.stack(b_pr)).to(dev, non_blocking=True))
            z_pr_clean = LORA.pack_lat(torch.from_numpy(np.stack(b_pr_clean)).to(dev, non_blocking=True))
            z_ctx = LORA.pack_lat(torch.from_numpy(np.stack(b_ctx)).to(dev, non_blocking=True))
            st_t = torch.tensor(b_st, device=dev, dtype=torch.long)
            enc_h = prompt_embeds_all[st_t]

            sig = torch.sigmoid(torch.randn((args.batch,), device=dev, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3)
            noise = torch.randn_like(z_ct)
            s_v = sig.view(args.batch, 1, 1)
            if args.bridge_sigma > 0.0:
                x1 = z_pr_clean + float(args.bridge_sigma) * noise
                z_noisy = (1.0 - s_v) * z_ct + s_v * x1
                v_tgt = x1 - z_ct
                t_in = (sig * float(args.bridge_sigma)).to(torch.bfloat16)
            else:
                z_noisy = (1.0 - s_v) * z_ct + s_v * noise
                v_tgt = noise - z_ct
                t_in = sig.to(torch.bfloat16)

            hs = torch.cat([z_noisy, z_mri, z_pr, z_ctx], dim=1).to(torch.bfloat16)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v_pred = transformer(
                    hidden_states=hs, encoder_hidden_states=enc_h, timestep=t_in,
                    img_ids=img_ids, txt_ids=txt_ids, return_dict=False,
                )[0][:, :256].float()

            loss = (v_pred - v_tgt).pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()

            if ema_state is not None:
                dec = 0.998 if step > 400 else 0.98
                with torch.no_grad():
                    for k, p in transformer.named_parameters():
                        if p.requires_grad:
                            ema_state[k].mul_(dec).add_(p.detach().float(), alpha=1.0 - dec)
            ep_loss += float(loss.item())

        if ep % args.eval_every == 0 or ep == args.epochs:
            backup = {}
            if ema_state is not None:
                with torch.no_grad():
                    for k, p in transformer.named_parameters():
                        if p.requires_grad:
                            backup[k] = p.detach().clone()
                            p.copy_(ema_state[k].to(p.dtype))

            max_s = len(va_cache) if ep == args.epochs else 18
            n_st = 8 if args.bridge_sigma > 0.0 else 14
            va = evaluate_nonar_val(
                transformer, va_cache, args.hires_dir, prompts_doc, vae, bn_mean, bn_std,
                j_net, j_res, j_phys, img_ids, dev, n_steps=n_st, max_scans=max_s,
                bridge_sigma=args.bridge_sigma, cache_ram=(not args.lazy_disk),
            )
            score = (
                va["judge_mac100"]
                - 0.006 * va["brain_hu_mae"]
                - 0.0012 * va["head_hu_mae"]
                - 0.0004 * va["bone_hu_mae"]
                - 0.25 * va["hf_fft_err"]
            )
            cohs = " ".join(
                f"{k}:{v['head_hu_mae']:.1f}/{v['brain_hu_mae']:.2f}HU/{v['judge_mac100']:.3f}"
                for k, v in va["by_cohort"].items()
            )
            print(
                f"ep {ep:3d}/{args.epochs} {time.time()-t0:6.0f}s loss={ep_loss/args.steps_per_ep:.4f} | "
                f"VAL(n={va['n_val_eval']}) Head={va['head_hu_mae']:.1f}HU Brain={va['brain_hu_mae']:.2f}HU Bone={va['bone_hu_mae']:.1f}HU "
                f"SkEdge={va['skull_edge_mae']:.1f}HU PSNR={va['psnr']:.2f}dB SSIM={va['ssim']:.4f} "
                f"HF-FFT={va['hf_fft_err']:.4f} GR={va['grad_ratio']:.3f} | "
                f"Judge Mac100={va['judge_mac100']:.4f} M1={va['judge_m1']:.4f} | {cohs}",
                flush=True,
            )
            mode_tag = "flux2_bridge" if args.bridge_sigma > 0.0 else ("flux2_fullft_3d" if args.full_ft else "flux2_lora_3d")
            if score > best_score:
                best_score = score
                if args.full_ft:
                    transformer.save_pretrained(os.path.join(args.out_dir, "best_transformer"))
                else:
                    torch.save({
                        "model_name": f"pigment-mri2ct-v5-{mode_tag}",
                        "base_model": "black-forest-labs/FLUX.2-klein-base-4B",
                        "mode": mode_tag,
                        "rank": args.rank,
                        "alpha": args.alpha,
                        "bridge_sigma": args.bridge_sigma,
                        "best_ep": ep,
                        "val": va,
                        "lora_state": {k: v.detach().cpu().to(torch.bfloat16) for k, v in ema_state.items()},
                    }, os.path.join(args.out_dir, "mri2ct_v5_flux2_lora_nonar_best.pt"))
                with open(os.path.join(args.out_dir, "val_metrics.json"), "w") as f:
                    json.dump({"best_ep": ep, "mode": mode_tag, "rank": 0 if args.full_ft else args.rank, "val": va}, f, indent=2)
            if not args.full_ft:
                torch.save({
                    "model_name": f"pigment-mri2ct-v5-{mode_tag}",
                    "base_model": "black-forest-labs/FLUX.2-klein-base-4B",
                    "mode": mode_tag,
                    "rank": args.rank,
                    "alpha": args.alpha,
                    "best_ep": ep,
                    "val": va,
                    "lora_state": {k: v.detach().cpu().to(torch.bfloat16) for k, v in ema_state.items()},
                }, os.path.join(args.out_dir, "mri2ct_v5_flux2_lora_nonar_last.pt"))

            if backup:
                with torch.no_grad():
                    for k, p in transformer.named_parameters():
                        if p.requires_grad:
                            p.copy_(backup[k])

    print(f"DONE MRI2CT-v5-FLUX2-LoRA-NonAR in {time.time()-t0:.1f}s | best_score={best_score:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat-dir", default="data/v2_cache/flux2_latents")
    ap.add_argument("--hires-dir", default="data/v2_cache/mri2ct_v5_hires")
    ap.add_argument("--judge-ckpt", default="out/pigment101/p101-229M-160-r2/pigment101_best_mac100.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--steps-per-ep", type=int, default=150)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--eval-every", type=int, default=30)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--full-ft", action="store_true")
    ap.add_argument("--bridge-sigma", type=float, default=0.0)
    ap.add_argument("--lazy-disk", action="store_true")
    ap.add_argument("--seed", type=int, default=5901)
    args = ap.parse_args()
    train_main(args)


if __name__ == "__main__":
    main()
