#!/usr/bin/env python3
"""PIGMENT-MRI2CT v5-Flow: Native Sub-Millimeter (224x256x160, ~0.67mm) Disentangled 2-Channel
3D Residual Rectified Flow Refiner for Ultra-High-Fidelity MRI -> Full-HU Head CT Synthesis.

Key Innovations:
  1. Disentangled 2-Channel CT Residual Space:
       - Channel 0: Full-Range HU residual  r_full  = clip((GT_HU - Prior_HU) / 400.0, -3.5, 3.5)
                    (captures razor-sharp skull inner/outer tables, diploe trabeculae, sinuses, bone)
       - Channel 1: Brain-Window residual   r_brain = clip((GT_Br - Prior_Br) / 0.15, -3.5, 3.5)
                    (33x higher SNR dedicated to cortical sulci, CSF, deep nuclei, calcifications & CT grain!)
  2. Optimal-Transport Straight-Line Rectified Flow:
       - x_t = (1 - t) * x_0 + t * x_1,  t ~ LogitNormal(0, 1) (SD3),  target v* = x_1 - x_0
       - Jointly supervised with velocity MSE (edge/brain weighted) + implied-x1 3D High-Freq FFT loss!
  3. 2nd-Order Heun ODE Sampling (12 steps) with consistent global 3D noise field across Hann-blended tiles:
       - K=1 sample: maximum authentic clinical CT high-frequency texture & Noise Power Spectrum
       - K=4 ensemble: ultra-low MAE/PSNR + 3D Epistemic Uncertainty Map!
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath("tools/m1"))
sys.path.insert(0, os.path.abspath("scripts_v2"))
import prepare_ham101_dataset as P101
import train_v10_frontier as F10
import optimizers_v10 as OPT10
import train_mri2ct_v4 as M4
import train_mri2ct_v5 as M5

HI_RES = M5.HI_RES
PATCH = M5.PATCH
HU_MIN, HU_MAX = M5.HU_MIN, M5.HU_MAX
HU_SPAN = M5.HU_SPAN
N_STYLES = M5.N_STYLES
N_CLS_101 = M5.N_CLS_101

R_FULL_SCALE = 400.0
R_BRAIN_SCALE = 0.15
R_CLAMP = 3.5


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1))
        ang = t.float().view(-1, 1) * freqs.view(1, -1) * 1000.0
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class MRI2CTv5FlowNet3D(nn.Module):
    """5-stage Time+Style-FiLM + SE + Bottleneck-MHSA 3D Velocity Network for Residual Rectified Flow."""
    def __init__(self, c=(32, 64, 128, 256, 384), n_styles=N_STYLES):
        super().__init__()
        self.channels = list(c)
        self.n_styles = n_styles
        # [x_t(2), t1(1), t1_hp(1), t1_grad(1), prior_norm(1), prior_br(1), prior_wd(1), coords(3), style_oh(4)] = 15ch
        in_ch = 2 + 1 + 2 + 3 + 3 + n_styles
        sdim = 128
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(64),
            nn.Linear(64, sdim),
            nn.SiLU(),
            nn.Linear(sdim, sdim),
        )
        self.style_mlp = nn.Sequential(
            nn.Embedding(n_styles, 64),
            nn.Linear(64, sdim),
            nn.SiLU(),
            nn.Linear(sdim, sdim),
        )
        self.e0 = M4.StyleResBlock3D(in_ch, c[0], sdim, stride=1)
        self.e1 = M4.StyleResBlock3D(c[0], c[1], sdim, stride=2)
        self.e2 = M4.StyleResBlock3D(c[1], c[2], sdim, stride=2)
        self.e3 = M4.StyleResBlock3D(c[2], c[3], sdim, stride=2)
        self.e4 = M4.StyleResBlock3D(c[3], c[4], sdim, stride=2)
        self.attn = M4.BottleneckMHSA3D(c[4], heads=8 if c[4] % 8 == 0 else 4)
        self.bot = M4.StyleResBlock3D(c[4], c[4], sdim, stride=1)

        self.d3 = M4.StyleResBlock3D(c[4] + c[3], c[3], sdim)
        self.d2 = M4.StyleResBlock3D(c[3] + c[2], c[2], sdim)
        self.d1 = M4.StyleResBlock3D(c[2] + c[1], c[1], sdim)
        self.d0 = M4.StyleResBlock3D(c[1] + c[0], c[0], sdim)
        self.head = nn.Sequential(
            nn.Conv3d(c[0], c[0], 3, padding=1, bias=False),
            nn.InstanceNorm3d(c[0], affine=True),
            nn.SiLU(),
            nn.Conv3d(c[0], 2, 1),  # [v_full, v_brain]
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x_t, t, t1, prior_hu, coords, style_id):
        B, _, X, Y, Z = t1.shape
        t1_hp, t1_grad = M5.extract_t1_highfreq(t1)
        pr_norm = torch.clamp((prior_hu - HU_MIN) / HU_SPAN, 0.0, 1.0)
        pr_br, _, _, pr_wd = M5.hu_to_windows(prior_hu)
        st_idx = style_id.long().clamp(0, self.n_styles - 1)
        cond_emb = self.time_mlp(t) + self.style_mlp(st_idx)
        st_oh = F.one_hot(st_idx, self.n_styles).to(t1.dtype).view(B, self.n_styles, 1, 1, 1).expand(B, self.n_styles, X, Y, Z)

        x = torch.cat([x_t.to(t1.dtype), t1, t1_hp, t1_grad, pr_norm, pr_br, pr_wd, coords.to(t1.dtype), st_oh], dim=1)
        s0 = self.e0(x, cond_emb)
        s1 = self.e1(s0, cond_emb)
        s2 = self.e2(s1, cond_emb)
        s3 = self.e3(s2, cond_emb)
        b = self.bot(self.attn(self.e4(s3, cond_emb)), cond_emb)

        u3 = self.d3(torch.cat([F.interpolate(b, size=s3.shape[2:], mode="trilinear", align_corners=False), s3], dim=1), cond_emb)
        u2 = self.d2(torch.cat([F.interpolate(u3, size=s2.shape[2:], mode="trilinear", align_corners=False), s2], dim=1), cond_emb)
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[2:], mode="trilinear", align_corners=False), s1], dim=1), cond_emb)
        u0 = self.d0(torch.cat([F.interpolate(u1, size=s0.shape[2:], mode="trilinear", align_corners=False), s0], dim=1), cond_emb)
        return self.head(u0).float()


def encode_residual(gt_hu, prior_hu):
    r_full = torch.clamp((gt_hu - prior_hu) / R_FULL_SCALE, -R_CLAMP, R_CLAMP)
    gt_br = torch.clamp(gt_hu / 80.0, 0.0, 1.0)
    pr_br = torch.clamp(prior_hu / 80.0, 0.0, 1.0)
    r_br = torch.clamp((gt_br - pr_br) / R_BRAIN_SCALE, -R_CLAMP, R_CLAMP)
    return torch.cat([r_full, r_br], dim=1)


def decode_residual(x1_pred, prior_hu):
    x1_c = torch.clamp(x1_pred.float(), -R_CLAMP, R_CLAMP)
    hu_raw = torch.clamp(prior_hu.float() + x1_c[:, :1] * R_FULL_SCALE, HU_MIN, HU_MAX)
    pr_br = torch.clamp(prior_hu.float() / 80.0, 0.0, 1.0)
    br_win = torch.clamp(pr_br + x1_c[:, 1:2] * R_BRAIN_SCALE, 0.0, 1.0)
    return M5.blend_hires_hu(hu_raw, br_win)


@torch.no_grad()
def sample_patch_heun(net, t1, prior_hu, coords, style_id, x0, n_steps=12):
    """2nd-order Heun ODE integration from t=0 (noise) -> t=1 (sharp high-res CT residual)."""
    x = x0.clone()
    B = t1.shape[0]
    dev = t1.device
    ts = torch.linspace(0.0, 1.0, n_steps + 1, device=dev)
    for k in range(n_steps):
        t_cur = ts[k].expand(B)
        t_nxt = ts[k + 1].expand(B)
        dt = float(ts[k + 1] - ts[k])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            v1 = net(x, t_cur, t1, prior_hu, coords, style_id)
        x_euler = x + dt * v1
        if k < n_steps - 1:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v2 = net(x_euler, t_nxt, t1, prior_hu, coords, style_id)
            x = x + 0.5 * dt * (v1 + v2)
        else:
            x = x_euler
    return decode_residual(x, prior_hu)


@torch.no_grad()
def predict_full_hires_flow(net, t1_hi_t, prior_hi_t, style_id, dev, n_steps=12, seed=42):
    """Hann-window stitched full 224x256x160 3D Rectified Flow synthesis using one coherent global noise field."""
    net.eval()
    starts = M5.get_tile_starts(HI_RES, PATCH)
    w_tile = M5.build_hann_weight(PATCH, dev)
    acc = torch.zeros((1, 1, *HI_RES), device=dev, dtype=torch.float32)
    wsum = torch.zeros((1, 1, *HI_RES), device=dev, dtype=torch.float32)
    st_t = torch.tensor([int(style_id)], device=dev, dtype=torch.long)

    gen = torch.Generator(device=dev).manual_seed(seed)
    x0_global = torch.randn((1, 2, *HI_RES), generator=gen, device=dev, dtype=torch.float32)

    px, py, pz = PATCH
    for (sx, sy, sz) in starts:
        t1_p = t1_hi_t[:, :, sx:sx+px, sy:sy+py, sz:sz+pz]
        pr_p = prior_hi_t[:, :, sx:sx+px, sy:sy+py, sz:sz+pz]
        x0_p = x0_global[:, :, sx:sx+px, sy:sy+py, sz:sz+pz]
        coords = M5.make_patch_coords(1, [(sx, sy, sz)], PATCH, HI_RES, dev, torch.float32)
        hu_p = sample_patch_heun(net, t1_p, pr_p, coords, st_t, x0_p, n_steps=n_steps)
        acc[:, :, sx:sx+px, sy:sy+py, sz:sz+pz] += hu_p.float() * w_tile
        wsum[:, :, sx:sx+px, sy:sy+py, sz:sz+pz] += w_tile
    return torch.clamp(acc / wsum.clamp_min(1e-5), HU_MIN, HU_MAX)


@torch.no_grad()
def evaluate_flow_val(net, val_cache, judge_net, judge_res, judge_phys, dev, n_steps=10, max_scans=24):
    """Fast stratified VAL subset (all 9 SynthRAD2025 + balanced SunYatSen & SynthRAD2023) during training,
    and full 72-scan VAL at final epoch!
    """
    net.eval()
    # Select balanced indices if max_scans < len(val_cache)
    if max_scans < len(val_cache):
        by_ds = defaultdict(list)
        for i, e in enumerate(val_cache.entries):
            by_ds[e["dataset"]].append(i)
        idxs = list(by_ds["synthrad2025"])
        rem = max(0, max_scans - len(idxs))
        for ds in ("sunyatsen", "synthrad2023"):
            take = by_ds[ds][:max(1, rem // 2)]
            idxs.extend(take)
    else:
        idxs = list(range(len(val_cache)))

    by_coh = defaultdict(lambda: defaultdict(list))
    all_m = defaultdict(list)
    for i in idxs:
        it = val_cache.get(i, cache_in_ram=True)
        t1_hi = torch.from_numpy(it["t1_u16"].astype(np.float32) / 65535.0)[None, None].to(dev)
        hu_gt = torch.from_numpy(it["hu_i16"].astype(np.float32))[None, None].to(dev)
        pr_128 = torch.from_numpy(it["prior_hu_128_i16"].astype(np.float32))[None, None].to(dev)
        pr_hi = F.interpolate(pr_128, size=HI_RES, mode="trilinear", align_corners=False)

        hu_pr = predict_full_hires_flow(net, t1_hi, pr_hi, it["style_id"], dev, n_steps=n_steps, seed=2000 + i)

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
        if it["ham101_128"] is not None:
            h101_128 = torch.from_numpy(it["ham101_128"].astype(np.int64))[None].to(dev)
            hu_shift = float(it.get("hu_shift", 0.0))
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

    tr_cache = M5.HiResVolumeCache(args.cache_dir, {"train", "train_extra"})
    va_cache = M5.HiResVolumeCache(args.cache_dir, {"val"})
    print(f"Loaded MRI2CT-v5-Flow Sub-mm {HI_RES} Cache: train={len(tr_cache)}, val={len(va_cache)}", flush=True)

    ds_cnt = defaultdict(float)
    for e in tr_cache.entries:
        ds_cnt[e["dataset"]] += 1.0
    tr_probs = np.array([1.0 / (ds_cnt[e["dataset"]] ** 0.65) for e in tr_cache.entries], dtype=np.float64)
    tr_probs /= tr_probs.sum()

    chs = (32, 64, 128, 256, 384)
    net = MRI2CTv5FlowNet3D(c=chs, n_styles=N_STYLES).to(dev)
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"MRI2CT-v5-Flow (2-ch Disentangled Residual Rectified Flow): ch={chs} params={n_params/1e6:.2f}M", flush=True)

    j_net, j_res, j_phys = M4.load_frozen_p101(args.judge_ckpt, dev)
    opt = OPT10.build_v10_optimizer(net, opt_name="normuon", lr=args.lr, weight_decay=1e-4, width_mult=1.0, use_mup=False)

    steps_per_ep = args.steps_per_ep
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(8 * steps_per_ep, total_steps // 10)
    rng = np.random.default_rng(args.seed)

    best_score = -1e9
    step = 0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        net.train()
        ep_vel = ep_fft = 0.0
        for _ in range(steps_per_ep):
            step += 1
            if step <= warmup_steps:
                lr_mult = step / max(1, warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = (pg["base_lr"] if "base_lr" in pg else args.lr) * lr_mult

            t1_t, hu_gt, pr_clean, coords, st_t = M5.sample_train_batch(tr_cache, tr_probs, args.batch, rng, dev)
            pr_in = M5.corrupt_prior_for_train(pr_clean, rng)

            x1 = encode_residual(hu_gt, pr_in)  # (B, 2, px, py, pz)
            x0 = torch.randn_like(x1)
            # SD3 Logit-Normal timestep sampling concentrates capacity on mid-to-high frequency detail!
            t = torch.sigmoid(torch.randn((args.batch,), device=dev, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3)
            t_view = t.view(args.batch, 1, 1, 1, 1)
            x_t = (1.0 - t_view) * x0 + t_view * x1
            v_tgt = x1 - x0

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v_pred = net(x_t, t, t1_t, pr_in, coords, st_t)

            with torch.no_grad():
                gt_g = M5.grad3d_mag(hu_gt / HU_SPAN)
                skull_edge = ((hu_gt > -200.0) & (gt_g > 0.06)).float()
                bone_m = (hu_gt > 250.0).float()
                brain_m = ((hu_gt > -5.0) & (hu_gt < 85.0)).float()
                w0 = 1.0 + 3.0 * skull_edge + 1.5 * bone_m + 1.5 * brain_m
                w1 = 1.0 + 3.0 * brain_m

            l_v0 = (w0 * (v_pred[:, :1] - v_tgt[:, :1]).pow(2)).mean()
            l_v1 = (w1 * (v_pred[:, 1:2] - v_tgt[:, 1:2]).pow(2)).mean()
            l_vel = l_v0 + 1.25 * l_v1

            # Implied x1 = x_t + (1-t)*v_pred -> weighted high-frequency 3D FFT consistency!
            x1_hat = x_t + (1.0 - t_view) * v_pred
            t_w = (t_view * t_view).mean()
            l_fft = M5.fft3d_hf_loss(x1_hat[:, 1:2], x1[:, 1:2]) + 0.6 * M5.fft3d_hf_loss(x1_hat[:, :1], x1[:, :1])
            loss = l_vel + args.fft_w * t_w * l_fft

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            M5.update_ema(ema_net, net, decay=0.999 if step > 500 else 0.985)

            ep_vel += float(l_vel.item())
            ep_fft += float(l_fft.item())

        if ep % args.eval_every == 0 or ep == args.epochs:
            max_s = len(va_cache) if ep == args.epochs else 24
            va = evaluate_flow_val(ema_net, va_cache, j_net, j_res, j_phys, dev, n_steps=10, max_scans=max_s)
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
                f"ep {ep:3d}/{args.epochs} {time.time()-t0:6.0f}s vel={ep_vel/steps_per_ep:.4f} fft={ep_fft/steps_per_ep:.4f} | "
                f"VAL(n={va['n_val_eval']}) Head={va['head_hu_mae']:.1f}HU Brain={va['brain_hu_mae']:.2f}HU Bone={va['bone_hu_mae']:.1f}HU "
                f"SkEdge={va['skull_edge_mae']:.1f}HU PSNR={va['psnr']:.2f}dB SSIM={va['ssim']:.4f} "
                f"HF-FFT={va['hf_fft_err']:.4f} GR={va['grad_ratio']:.3f} | "
                f"Judge Mac100={va['judge_mac100']:.4f} M1={va['judge_m1']:.4f} | {cohs}",
                flush=True,
            )
            ckpt = {
                "model_name": "pigment-mri2ct-v5-flow",
                "mode": "flow",
                "channels": list(chs),
                "n_styles": N_STYLES,
                "hi_res": list(HI_RES),
                "patch_shape": list(PATCH),
                "r_full_scale": R_FULL_SCALE,
                "r_brain_scale": R_BRAIN_SCALE,
                "r_clamp": R_CLAMP,
                "hu_min": HU_MIN,
                "hu_max": HU_MAX,
                "n_params": n_params,
                "best_ep": ep,
                "val": va,
                "state": {k: v.detach().cpu() for k, v in ema_net.state_dict().items()},
            }
            torch.save(ckpt, os.path.join(args.out_dir, "mri2ct_v5_flow_last.pt"))
            if score > best_score:
                best_score = score
                torch.save(ckpt, os.path.join(args.out_dir, "mri2ct_v5_flow_best.pt"))
                with open(os.path.join(args.out_dir, "val_metrics.json"), "w") as f:
                    json.dump({"best_ep": ep, "mode": "flow", "params_m": round(n_params / 1e6, 2), "val": va}, f, indent=2)

    print(f"DONE MRI2CT-v5-Flow in {time.time()-t0:.1f}s | best_score={best_score:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="data/v2_cache/mri2ct_v5_hires")
    ap.add_argument("--judge-ckpt", default="out/pigment101/p101-229M-160-r2/pigment101_best_mac100.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--steps-per-ep", type=int, default=80)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--fft-w", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=30)
    ap.add_argument("--seed", type=int, default=5601)
    args = ap.parse_args()
    train_main(args)


if __name__ == "__main__":
    main()
