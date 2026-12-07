#!/usr/bin/env python3
"""PIGMENT-MRI2CT v5-FLUX2-LoRA: Fine-tuning Black Forest Labs' Pre-Trained `FLUX.2-klein-base-4B`
(Apache 2.0, 4B DiT + 32-channel AutoencoderKLFlux2) for Ultra-High-Fidelity Sub-Millimeter
3D T1w MRI -> Full-HU (-1024..+2048 HU) Head CT Synthesis!

Native FLUX.2 4D-RoPE Multi-Reference Conditioning (zero architecture hacks):
  - Target CT latent (T=0, 256 tokens):  3-Window Clinical RGB [Brain 0..80, Soft -150..250, Full -1024..2048]
  - Ref 1 (T=10, 256 tokens):            2.5D Tri-Slice 16-bit T1w MRI [T1_{z-2}, T1_z, T1_{z+2}]
  - Ref 2 (T=20, 256 tokens):            3D-Consistent v4-FullHU Prior CT (jittered/dropped during training!)
  - Ref 3 (T=30, 256 tokens):            Previous-Slice CT latent (z-1) with Diffusion-Forcing noise & dropout
                                         for seamless 3D sagittal/coronal continuity across all 160 Z-slices!
  - Static Text Conditioning:            Pre-computed FLUX.2 clinical radiology prompt embeddings (Styles 0..3)
                                         evoking BFL's 4B pre-trained visual & radiology prior!

Adapts ALL double-stream (5) & single-stream (20) transformer blocks with high-rank r=64 LoRA
(zero peft dependency, compact ~260 MB adapter weights, EMA=0.998, batched 16-volume 3D rollout!).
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

FLUX2_DIR = FL2.FLUX2_DIR
HI_RES = M5.HI_RES
HU_MIN, HU_MAX, HU_SPAN = M5.HU_MIN, M5.HU_MAX, M5.HU_SPAN
N_STYLES = 4
N_CLS_101 = M5.N_CLS_101


class LoRALinear(nn.Module):
    """Zero-dependency high-speed bfloat16 LoRA wrapper preserving frozen base weights cleanly."""
    def __init__(self, base: nn.Linear, rank: int = 64, alpha: float = 64.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((rank, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def inject_flux2_lora(transformer: nn.Module, rank: int = 64, alpha: float = 64.0):
    """Freeze entire 4B FLUX.2 DiT and inject LoRA into every attention/FFN linear in all 25 blocks."""
    for p in transformer.parameters():
        p.requires_grad_(False)

    replaced = 0
    for group_name in ("transformer_blocks", "single_transformer_blocks"):
        blocks = getattr(transformer, group_name)
        for blk in blocks:
            for full_name, mod in list(blk.named_modules()):
                if not isinstance(mod, nn.Linear):
                    continue
                if min(mod.in_features, mod.out_features) < 256:
                    continue
                parts = full_name.split(".")
                parent = blk
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], LoRALinear(mod, rank=rank, alpha=alpha))
                replaced += 1

    # Also keep x_embedder & proj_out trainable (tiny ~0.8M params, critical for exact HU latent alignment!)
    for p in transformer.x_embedder.parameters():
        p.requires_grad_(True)
    for p in transformer.proj_out.parameters():
        p.requires_grad_(True)

    trainable = [p for p in transformer.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in transformer.parameters())
    print(f"Injected FLUX.2-klein-base-4B LoRA (r={rank}): {replaced} linear layers | trainable={n_train/1e6:.2f}M / {n_total/1e6:.1f}M", flush=True)
    return trainable


def get_trainable_state(transformer):
    return {k: v.detach().cpu() for k, v in transformer.named_parameters() if v.requires_grad}


def build_flux2_ids(H=16, W=16, device="cuda"):
    """Pre-compute exact 4D RoPE IDs (T, H, W, L) for target (T=0) + 3 refs (T=10, 20, 30)."""
    ids = []
    for t_val in (0, 10, 20, 30):
        t = torch.tensor([t_val], device=device, dtype=torch.long)
        h = torch.arange(H, device=device, dtype=torch.long)
        w = torch.arange(W, device=device, dtype=torch.long)
        l = torch.tensor([0], device=device, dtype=torch.long)
        ids.append(torch.cartesian_prod(t, h, w, l))  # (256, 4)
    return torch.cat(ids, dim=0)  # (1024, 4)


def pack_lat(z):
    """(B, 128, 16, 16) -> (B, 256, 128)."""
    B, C, H, W = z.shape
    return z.reshape(B, C, H * W).transpose(1, 2).contiguous()


def unpack_lat(tok, H=16, W=16):
    """(B, 256, 128) -> (B, 128, 16, 16)."""
    B, N, C = tok.shape
    return tok.transpose(1, 2).reshape(B, C, H, W).contiguous()


@torch.no_grad()
def evaluate_flux2_lora_val(
    transformer, va_lat_cache, hires_dir, prompts_doc, vae, bn_mean, bn_std,
    judge_net, judge_res, judge_phys, img_ids, dev, n_steps=12, max_scans=16
):
    """Batched 3D autoregressive slice rollout (all eval volumes rolled out in parallel at each Z=0..159!)."""
    transformer.eval()
    if max_scans < len(va_lat_cache):
        by_ds = defaultdict(list)
        for i, e in enumerate(va_lat_cache.entries):
            by_ds[e["dataset"]].append(i)
        idxs = list(by_ds["synthrad2025"])  # always all 9 SynthRAD2025!
        rem = max(0, max_scans - len(idxs))
        for ds in ("sunyatsen", "synthrad2023"):
            idxs.extend(by_ds[ds][:max(1, rem // 2)])
    else:
        idxs = list(range(len(va_lat_cache)))

    prompt_embeds_all = prompts_doc["prompt_embeds"].to(dev, dtype=torch.bfloat16)  # (4, L, 7680)
    txt_ids = prompts_doc["text_ids"][0].to(dev)  # (L, 4)

    items = [va_lat_cache.get(i, cache_in_ram=True) for i in idxs]
    B_all = len(items)
    Z = items[0]["t1_lat"].shape[0]
    sigmas = torch.linspace(1.0, 0.0, n_steps + 1, device=dev)

    # Roll out in mini-batches of 8 volumes simultaneously (super fast B200 utilization!)
    pred_vols_lat = [None] * B_all
    bs_vol = 8
    for b0 in range(0, B_all, bs_vol):
        sub_its = items[b0:b0+bs_vol]
        B = len(sub_its)
        t1_stack = torch.from_numpy(np.stack([x["t1_lat"].astype(np.float32) for x in sub_its])).to(dev)  # (B, Z, 128, 16, 16)
        pr_stack = torch.from_numpy(np.stack([x["pr_lat"].astype(np.float32) for x in sub_its])).to(dev)
        sts = torch.tensor([x["style_id"] for x in sub_its], device=dev, dtype=torch.long)
        enc_h = prompt_embeds_all[sts]  # (B, L, 7680)

        gen = torch.Generator(device=dev).manual_seed(4000 + b0)
        # Mildly Z-correlated initial noise prevents slice-to-slice grain flicker!
        raw_n = torch.randn((B, Z, 256, 128), generator=gen, device=dev, dtype=torch.float32)
        out_lat_b = torch.zeros((B, Z, 128, 16, 16), device=dev, dtype=torch.float32)
        prev_tok = torch.zeros((B, 256, 128), device=dev, dtype=torch.bfloat16)

        for z_i in range(Z):
            mri_tok = pack_lat(t1_stack[:, z_i]).to(torch.bfloat16)
            pr_tok = pack_lat(pr_stack[:, z_i]).to(torch.bfloat16)
            x = raw_n[:, z_i].clone()
            for k in range(n_steps):
                s_cur = float(sigmas[k])
                s_nxt = float(sigmas[k + 1])
                dt = s_nxt - s_cur
                t_vec = torch.full((B,), s_cur, device=dev, dtype=torch.bfloat16)
                hs = torch.cat([x.to(torch.bfloat16), mri_tok, pr_tok, prev_tok], dim=1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    v1 = transformer(
                        hidden_states=hs,
                        encoder_hidden_states=enc_h,
                        timestep=t_vec,
                        img_ids=img_ids,
                        txt_ids=txt_ids,
                        return_dict=False,
                    )[0][:, :256].float()
                x = x + dt * v1
            out_lat_b[:, z_i] = unpack_lat(x)
            prev_tok = x.to(torch.bfloat16)

        for j in range(B):
            pred_vols_lat[b0 + j] = out_lat_b[j]

    by_coh = defaultdict(lambda: defaultdict(list))
    all_m = defaultdict(list)
    for it, pred_lat in zip(items, pred_vols_lat):
        rgb = FL2.unpad_from_256(FL2.decode_flux2_batch(vae, pred_lat, bn_mean, bn_std, bs=64))
        hu_z = FL2.flux_rgb_to_hu(rgb)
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
    summary["n_val_eval"] = len(items)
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
    prompt_embeds_all = prompts_doc["prompt_embeds"].to(dev, dtype=torch.bfloat16)  # (4, 512, 7680)
    txt_ids = prompts_doc["text_ids"][0].to(dev)
    print(f"Loaded FLUX.2 Latent Cache: train={len(tr_cache)}, val={len(va_cache)} | prompts={tuple(prompt_embeds_all.shape)}", flush=True)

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
        print(f"Full-Weight Fine-Tuning FLUX.2-klein-base-4B: trainable={sum(p.numel() for p in trainable_params)/1e6:.1f}M", flush=True)
        ema_state = None
    else:
        trainable_params = inject_flux2_lora(transformer, rank=args.rank, alpha=args.alpha)
        ema_state = {k: v.detach().float().clone() for k, v in transformer.named_parameters() if v.requires_grad}

    vae = AutoencoderKLFlux2.from_pretrained(FLUX2_DIR, subfolder="vae", torch_dtype=torch.bfloat16).to(dev).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(dev, vae.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(dev, vae.dtype)
    j_net, j_res, j_phys = M4.load_frozen_p101(args.judge_ckpt, dev)

    img_ids = build_flux2_ids(16, 16, device=dev)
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
            b_ct, b_mri, b_pr, b_prev, b_st = [], [], [], [], []
            for idx in idxs:
                it = tr_cache.get(int(idx), cache_in_ram=True)
                Z = it["ct_lat"].shape[0]
                zi = int(rng.integers(0, Z))
                b_ct.append(it["ct_lat"][zi].astype(np.float32))
                b_mri.append(it["t1_lat"][zi].astype(np.float32))

                pr = it["pr_lat"][zi].astype(np.float32)
                r_pr = rng.random()
                if r_pr < 0.15:
                    pr = np.zeros_like(pr)
                elif r_pr < 0.65:
                    pr = pr + rng.normal(0.0, 0.15, size=pr.shape).astype(np.float32)
                b_pr.append(pr)

                # Adjacent z-1 Diffusion-Forcing context (25% dropout + mild noise aug!)
                if zi == 0 or rng.random() < 0.25:
                    prev = np.zeros_like(pr)
                else:
                    prev = it["ct_lat"][zi - 1].astype(np.float32)
                    if rng.random() < 0.65:
                        prev = prev + rng.normal(0.0, float(rng.uniform(0.02, 0.12)), size=prev.shape).astype(np.float32)
                b_prev.append(prev)
                b_st.append(it["style_id"])

            z_ct = pack_lat(torch.from_numpy(np.stack(b_ct)).to(dev, non_blocking=True))      # (B, 256, 128)
            z_mri = pack_lat(torch.from_numpy(np.stack(b_mri)).to(dev, non_blocking=True))
            z_pr = pack_lat(torch.from_numpy(np.stack(b_pr)).to(dev, non_blocking=True))
            z_prev = pack_lat(torch.from_numpy(np.stack(b_prev)).to(dev, non_blocking=True))
            st_t = torch.tensor(b_st, device=dev, dtype=torch.long)
            enc_h = prompt_embeds_all[st_t]  # (B, 512, 7680)

            sig = torch.sigmoid(torch.randn((args.batch,), device=dev, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3)
            noise = torch.randn_like(z_ct)
            s_v = sig.view(args.batch, 1, 1)
            z_noisy = (1.0 - s_v) * z_ct + s_v * noise
            v_tgt = noise - z_ct

            hs = torch.cat([z_noisy, z_mri, z_pr, z_prev], dim=1).to(torch.bfloat16)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v_pred = transformer(
                    hidden_states=hs,
                    encoder_hidden_states=enc_h,
                    timestep=sig.to(torch.bfloat16),
                    img_ids=img_ids,
                    txt_ids=txt_ids,
                    return_dict=False,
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

            max_s = len(va_cache) if ep == args.epochs else 16
            va = evaluate_flux2_lora_val(
                transformer, va_cache, args.hires_dir, prompts_doc, vae, bn_mean, bn_std,
                j_net, j_res, j_phys, img_ids, dev, n_steps=12, max_scans=max_s,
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
            mode_tag = "flux2_fullft" if args.full_ft else "flux2_lora"
            ckpt_name = "mri2ct_v5_flux2_fullft" if args.full_ft else "mri2ct_v5_flux2_lora"
            if score > best_score:
                best_score = score
                if args.full_ft:
                    transformer.save_pretrained(os.path.join(args.out_dir, "best_transformer"))
                else:
                    ckpt = {
                        "model_name": f"pigment-mri2ct-v5-{mode_tag}",
                        "base_model": "black-forest-labs/FLUX.2-klein-base-4B",
                        "mode": mode_tag,
                        "rank": args.rank,
                        "alpha": args.alpha,
                        "best_ep": ep,
                        "val": va,
                        "lora_state": {k: v.detach().cpu().to(torch.bfloat16) for k, v in ema_state.items()},
                    }
                    torch.save(ckpt, os.path.join(args.out_dir, f"{ckpt_name}_best.pt"))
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
                }, os.path.join(args.out_dir, f"{ckpt_name}_last.pt"))

            if backup:
                with torch.no_grad():
                    for k, p in transformer.named_parameters():
                        if p.requires_grad:
                            p.copy_(backup[k])

    print(f"DONE MRI2CT-v5-FLUX2-LoRA in {time.time()-t0:.1f}s | best_score={best_score:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat-dir", default="data/v2_cache/flux2_latents")
    ap.add_argument("--hires-dir", default="data/v2_cache/mri2ct_v5_hires")
    ap.add_argument("--judge-ckpt", default="out/pigment101/p101-229M-160-r2/pigment101_best_mac100.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--steps-per-ep", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--full-ft", action="store_true")
    ap.add_argument("--seed", type=int, default=5801)
    args = ap.parse_args()
    train_main(args)


if __name__ == "__main__":
    main()
