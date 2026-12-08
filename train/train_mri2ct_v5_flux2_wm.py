#!/usr/bin/env python3
"""PIGMENT-MRI2CT v5-FLUX2-WM: 3D Volumetric Slice-Sequence Diffusion-Forcing World Model DiT (~165M)
operating natively inside Black Forest Labs' 32-channel `AutoencoderKLFlux2` latent space!

Inspired directly by Ali Panju's `kart-wm` (FLUX VAE + Diffusion-Forcing DiT), elevated to
sub-millimeter 3D medical imaging:
  - Sequence axis = 16 consecutive sub-millimeter 3D Z-slices (~10.7mm slab, 256x256 -> 16x16x128 FLUX.2 latents)
  - Factorized 3D DiT blocks: 2D In-Slice Spatial Attention + 3D Through-Plane Z-Axis Attention + SwiGLU FFN
  - AdaLN-Zero conditioned on independent per-slice Diffusion-Forcing sigma_s, global Z-pos & Scanner Style (0..3)
  - Autoregressive 3D sliding-window rollout (4 clean context slices -> 12 new slices, 14-step Heun ODE)
    for seamless 160-slice 3D sagittal/coronal continuity + Black Forest Labs FLUX.2 VAE sharpness!
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.abspath("tools/m1"))
sys.path.insert(0, os.path.abspath("scripts_v2"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2

import build_flux2_latents_cache as FL2
import train_v10_frontier as F10
import train_mri2ct_v4 as M4
import train_mri2ct_v5 as M5

FLUX2_DIR = FL2.FLUX2_DIR
HI_RES = M5.HI_RES
HU_MIN, HU_MAX, HU_SPAN = M5.HU_MIN, M5.HU_MAX, M5.HU_SPAN
N_STYLES = 4
N_CLS_101 = M5.N_CLS_101


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


def build_1d_rope(seq_len, dim, device, base=1000.0):
    half = dim // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(1, half)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    ang = torch.outer(pos, freqs)
    return torch.cos(ang), torch.sin(ang)


def build_2d_rope(H, W, dim, device, base=1000.0):
    d_half = dim // 2
    ch, sh = build_1d_rope(H, d_half, device, base)
    cw, sw = build_1d_rope(W, d_half, device, base)
    ch = ch[:, None, :].expand(H, W, -1).reshape(H * W, -1)
    sh = sh[:, None, :].expand(H, W, -1).reshape(H * W, -1)
    cw = cw[None, :, :].expand(H, W, -1).reshape(H * W, -1)
    sw = sw[None, :, :].expand(H, W, -1).reshape(H * W, -1)
    return torch.cat([ch, cw], dim=-1), torch.cat([sh, sw], dim=-1)


def apply_rope(x, cos, sin):
    # x: (..., L, D), cos/sin: (L, D//2)
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class Factorized3DAttention(nn.Module):
    def __init__(self, dim, heads=12):
        super().__init__()
        self.heads = heads
        self.hd = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cos, sin):
        # x: (N_batch, L, D)
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, L, self.heads, self.hd).transpose(1, 2))
        k = self.k_norm(k.view(B, L, self.heads, self.hd).transpose(1, 2))
        v = v.view(B, L, self.heads, self.hd).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).contiguous().view(B, L, D))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class Flux2WMBlock3D(nn.Module):
    """Factorized 3D DiT block: 2D Spatial Attn -> 3D Z-Axis Attn -> SwiGLU FFN, all AdaLN-Zero gated."""
    def __init__(self, dim=768, heads=12, ffn_mult=2.67):
        super().__init__()
        self.n_sp = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_sp = Factorized3DAttention(dim, heads)
        self.n_z = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_z = Factorized3DAttention(dim, heads)
        self.n_ff = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(round(dim * ffn_mult / 64.0)) * 64
        self.ff = SwiGLU(dim, hidden)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 9))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, cond, cos_sp, sin_sp, cos_z, sin_z):
        # x: (B, S, N, D), cond: (B, S, D)
        B, S, N, D = x.shape
        mods = self.ada(cond).unsqueeze(2).chunk(9, dim=-1)
        sh_sp, sc_sp, g_sp, sh_z, sc_z, g_z, sh_f, sc_f, g_f = mods

        # 1. 2D In-Slice Spatial Attention
        h = self.n_sp(x) * (1.0 + sc_sp) + sh_sp
        h = self.attn_sp(h.reshape(B * S, N, D), cos_sp, sin_sp).view(B, S, N, D)
        x = x + g_sp * h

        # 2. 3D Through-Plane Z-Axis Attention (across S slices at every (h,w) token!)
        h = self.n_z(x) * (1.0 + sc_z) + sh_z
        h = h.transpose(1, 2).contiguous().view(B * N, S, D)
        h = self.attn_z(h, cos_z, sin_z).view(B, N, S, D).transpose(1, 2).contiguous()
        x = x + g_z * h

        # 3. SwiGLU FFN
        h = self.n_ff(x) * (1.0 + sc_f) + sh_f
        x = x + g_f * self.ff(h)
        return x


class SinusoidalScalarEmb(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.dim = dim

    def forward(self, v):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=v.device, dtype=torch.float32) / max(1, half - 1))
        ang = v.float().unsqueeze(-1) * freqs * 1000.0
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class Flux2VolumetricWorldModelDiT(nn.Module):
    """3D Volumetric Slice-Sequence Diffusion-Forcing Transformer in FLUX.2 32-ch VAE Latent Space."""
    def __init__(self, lat_ch=128, dim=768, depth=16, heads=12, n_styles=N_STYLES):
        super().__init__()
        self.lat_ch = lat_ch
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.in_proj = nn.Linear(lat_ch * 3, dim)
        self.sig_mlp = nn.Sequential(SinusoidalScalarEmb(128), nn.Linear(128, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.z_mlp = nn.Sequential(SinusoidalScalarEmb(128), nn.Linear(128, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.st_emb = nn.Sequential(nn.Embedding(n_styles, 128), nn.Linear(128, dim), nn.SiLU(), nn.Linear(dim, dim))

        self.blocks = nn.ModuleList([Flux2WMBlock3D(dim=dim, heads=heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))
        self.out_proj = nn.Linear(dim, lat_ch)
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z_noisy, z_mri, z_prior, sigmas, z_pos, style_id):
        # z_*: (B, S, 128, 16, 16); sigmas/z_pos: (B, S); style_id: (B,)
        B, S, C, H, W = z_noisy.shape
        N = H * W
        x_in = torch.cat([z_noisy, z_mri, z_prior], dim=2)  # (B, S, 384, H, W)
        x = x_in.flatten(3).transpose(2, 3)  # (B, S, N, 384)
        x = self.in_proj(x)

        cond = (
            self.sig_mlp(sigmas)
            + self.z_mlp(z_pos)
            + self.st_emb(style_id.long().clamp(0, N_STYLES - 1)).unsqueeze(1)
        )
        cos_sp, sin_sp = build_2d_rope(H, W, self.dim // self.heads, x.device)
        cos_z, sin_z = build_1d_rope(S, self.dim // self.heads, x.device, base=200.0)

        for blk in self.blocks:
            x = blk(x, cond, cos_sp, sin_sp, cos_z, sin_z)

        sh, sc = self.final_ada(cond).unsqueeze(2).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + sc) + sh
        v = self.out_proj(x).float()  # (B, S, N, 128)
        return v.transpose(2, 3).reshape(B, S, C, H, W)


class Flux2LatentCache:
    def __init__(self, lat_dir, splits, prior_dir=""):
        with open(os.path.join(lat_dir, "index.json")) as f:
            idx = json.load(f)
        self.lat_dir = lat_dir
        self.prior_dir = prior_dir or ""
        self.entries = [e for e in idx["entries"] if e["split"] in splits]
        self._mem = {}

    def __len__(self):
        return len(self.entries)

    def get(self, i, cache_in_ram=True):
        e = self.entries[i]
        k = e["key"]
        if k in self._mem:
            return self._mem[k]
        z = np.load(os.path.join(self.lat_dir, f"{k}.npz"), allow_pickle=False)
        pr_lat = z["pr_lat"]
        if self.prior_dir:
            pp = os.path.join(self.prior_dir, f"{k}.npz")
            if os.path.exists(pp):
                pr_lat = np.load(pp, allow_pickle=False)["pr_lat"]
        item = {
            "key": k,
            "dataset": e["dataset"],
            "split": e["split"],
            "style_id": int(e["style_id"]),
            "ct_lat": z["ct_lat"],   # float16 (160, 128, 16, 16)
            "t1_lat": z["t1_lat"],
            "pr_lat": pr_lat,
        }
        if cache_in_ram:
            self._mem[k] = item
        return item


@torch.no_grad()
def rollout_full_volume_wm(net, t1_lat_vol, pr_lat_vol, style_id, dev, slab_len=16, ctx_len=4, n_steps=14, seed=42, bridge_sigma=0.0, rollout_mode="ar"):
    """Autoregressive 3D sliding-window Diffusion-Forcing rollout across all 160 Z-slices!
    When bridge_sigma > 0, runs 3D Rectified Flow Bridge from x_1 = z_prior + bridge_sigma * eps -> z_gt!
    """
    net.eval()
    Z, C, H, W = t1_lat_vol.shape
    t1_t = torch.from_numpy(t1_lat_vol.astype(np.float32)).to(dev)
    pr_t = torch.from_numpy(pr_lat_vol.astype(np.float32)).to(dev)
    st_t = torch.tensor([int(style_id)], device=dev, dtype=torch.long)

    gen = torch.Generator(device=dev).manual_seed(seed)
    noise_global = torch.randn((Z, C, H, W), generator=gen, device=dev, dtype=torch.float32)

    sigmas_sched = torch.linspace(1.0, 0.0, n_steps + 1, device=dev)
    if rollout_mode == "hann":
        out_acc = torch.zeros((Z, C, H, W), device=dev, dtype=torch.float32)
        w_acc = torch.zeros((Z, 1, 1, 1), device=dev, dtype=torch.float32)
        stride = max(1, slab_len // 2)
        starts = list(range(0, Z - slab_len + 1, stride))
        if starts[-1] != Z - slab_len:
            starts.append(Z - slab_len)
        w_slab = torch.sin(math.pi * (torch.arange(slab_len, device=dev, dtype=torch.float32) + 0.5) / float(slab_len)).pow(2).clamp_min(1e-3).view(slab_len, 1, 1, 1)
        for s0 in starts:
            s1 = s0 + slab_len
            z_mri = t1_t[s0:s1].unsqueeze(0)
            z_pr = pr_t[s0:s1].unsqueeze(0)
            z_pos = (torch.arange(s0, s1, device=dev, dtype=torch.float32) / float(Z - 1)).unsqueeze(0)
            x = (z_pr + float(bridge_sigma) * noise_global[s0:s1].unsqueeze(0)) if bridge_sigma > 0.0 else noise_global[s0:s1].unsqueeze(0).clone()
            for k in range(n_steps):
                s_cur = float(sigmas_sched[k])
                s_nxt = float(sigmas_sched[k + 1])
                dt = s_nxt - s_cur
                sig_cur = torch.full((1, slab_len), s_cur, device=dev, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    v1 = net(x, z_mri, z_pr, sig_cur, z_pos, st_t)
                x_eu = x + dt * v1
                if k < n_steps - 1:
                    sig_nxt = torch.full((1, slab_len), s_nxt, device=dev, dtype=torch.float32)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        v2 = net(x_eu, z_mri, z_pr, sig_nxt, z_pos, st_t)
                    x = x + 0.5 * dt * (v1 + v2)
                else:
                    x = x_eu
            out_acc[s0:s1] += x[0] * w_slab
            w_acc[s0:s1] += w_slab
        return out_acc / w_acc.clamp_min(1e-6)

    out_lat = torch.zeros((Z, C, H, W), device=dev, dtype=torch.float32)
    stride = slab_len - ctx_len

    starts = list(range(0, Z - slab_len + 1, stride))
    if starts[-1] != Z - slab_len:
        starts.append(Z - slab_len)

    filled_up_to = 0
    for s0 in starts:
        s1 = s0 + slab_len
        n_ctx = max(0, filled_up_to - s0)
        z_mri = t1_t[s0:s1].unsqueeze(0)
        z_pr = pr_t[s0:s1].unsqueeze(0)
        z_pos = (torch.arange(s0, s1, device=dev, dtype=torch.float32) / float(Z - 1)).unsqueeze(0)

        x = (z_pr + float(bridge_sigma) * noise_global[s0:s1].unsqueeze(0)) if bridge_sigma > 0.0 else noise_global[s0:s1].unsqueeze(0).clone()
        if n_ctx > 0:
            x[:, :n_ctx] = out_lat[s0:s0+n_ctx].unsqueeze(0)

        for k in range(n_steps):
            s_cur = float(sigmas_sched[k])
            s_nxt = float(sigmas_sched[k + 1])
            dt = s_nxt - s_cur  # negative: 1.0 -> 0.0

            sig_cur = torch.full((1, slab_len), s_cur, device=dev, dtype=torch.float32)
            if n_ctx > 0:
                sig_cur[:, :n_ctx] = 0.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v1 = net(x, z_mri, z_pr, sig_cur, z_pos, st_t)
            x_eu = x.clone()
            x_eu[:, n_ctx:] = x[:, n_ctx:] + dt * v1[:, n_ctx:]
            if k < n_steps - 1:
                sig_nxt = torch.full((1, slab_len), s_nxt, device=dev, dtype=torch.float32)
                if n_ctx > 0:
                    sig_nxt[:, :n_ctx] = 0.0
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    v2 = net(x_eu, z_mri, z_pr, sig_nxt, z_pos, st_t)
                x[:, n_ctx:] = x[:, n_ctx:] + 0.5 * dt * (v1[:, n_ctx:] + v2[:, n_ctx:])
            else:
                x = x_eu

        out_lat[s0+n_ctx:s1] = x[0, n_ctx:]
        filled_up_to = s1
    return out_lat


@torch.no_grad()
def evaluate_wm_val(net, va_lat_cache, hires_dir, vae, bn_mean, bn_std, judge_net, judge_res, judge_phys, dev, n_steps=14, max_scans=24, bridge_sigma=0.0, cache_ram=True, rollout_mode="ar"):
    net.eval()
    if max_scans < len(va_lat_cache):
        by_ds = defaultdict(list)
        for i, e in enumerate(va_lat_cache.entries):
            by_ds[e["dataset"]].append(i)
        idxs = list(by_ds["synthrad2025"])
        rem = max(0, max_scans - len(idxs))
        for ds in ("sunyatsen", "synthrad2023"):
            idxs.extend(by_ds[ds][:max(1, rem // 2)])
    else:
        idxs = list(range(len(va_lat_cache)))

    by_coh = defaultdict(lambda: defaultdict(list))
    all_m = defaultdict(list)
    for i in idxs:
        it = va_lat_cache.get(i, cache_in_ram=cache_ram)
        pred_lat = rollout_full_volume_wm(net, it["t1_lat"], it["pr_lat"], it["style_id"], dev, n_steps=n_steps, seed=3000 + i, bridge_sigma=bridge_sigma, rollout_mode=rollout_mode)
        rgb = FL2.unpad_from_256(FL2.decode_flux2_batch(vae, pred_lat, bn_mean, bn_std, bs=64))
        hu_z = FL2.flux_rgb_to_hu_v2(rgb)  # pinprick-free v2 decoder!
        hu_pr = hu_z[:, 0].permute(1, 2, 0)[None, None].contiguous()  # (1, 1, 224, 256, 160)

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

    tr_cache = Flux2LatentCache(args.lat_dir, {"train", "train_extra"}, prior_dir=args.prior_dir)
    va_cache = Flux2LatentCache(args.lat_dir, {"val"}, prior_dir=args.prior_dir)
    print(f"Loaded FLUX.2 Latent Cache: train={len(tr_cache)}, val={len(va_cache)}", flush=True)

    ds_cnt = defaultdict(float)
    for e in tr_cache.entries:
        ds_cnt[e["dataset"]] += 1.0
    tr_probs = np.array([1.0 / (ds_cnt[e["dataset"]] ** 0.65) for e in tr_cache.entries], dtype=np.float64)
    tr_probs /= tr_probs.sum()

    net = Flux2VolumetricWorldModelDiT(lat_ch=128, dim=args.dim, depth=args.depth, heads=args.heads).to(dev)
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        ick = torch.load(args.init_ckpt, map_location=dev, weights_only=False)
        net.load_state_dict(ick["state"], strict=True)
        print(f"Warm-started FLUX2-WM from {args.init_ckpt} (ep={ick.get('best_ep')})", flush=True)
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"MRI2CT-v5-FLUX2-WM (3D Slice-Sequence Diffusion-Forcing DiT): dim={args.dim} depth={args.depth} params={n_params/1e6:.2f}M", flush=True)

    vae = AutoencoderKLFlux2.from_pretrained(FLUX2_DIR, subfolder="vae", torch_dtype=torch.bfloat16).to(dev).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(dev, vae.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(dev, vae.dtype)
    j_net, j_res, j_phys = M4.load_frozen_p101(args.judge_ckpt, dev)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    steps_per_ep = args.steps_per_ep
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(5 * steps_per_ep, total_steps // 10)
    rng = np.random.default_rng(args.seed)

    S = args.slab_len
    best_score = -1e9
    step = 0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        net.train()
        ep_loss = 0.0
        for _ in range(steps_per_ep):
            step += 1
            if step <= warmup_steps:
                lr_mult = step / max(1, warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = args.lr * lr_mult

            idxs = rng.choice(len(tr_cache), size=args.batch, replace=True, p=tr_probs)
            b_ct, b_t1, b_pr, b_pr_clean, b_zpos, b_st = [], [], [], [], [], []
            for idx in idxs:
                it = tr_cache.get(int(idx), cache_in_ram=(not args.lazy_disk))
                Z = it["ct_lat"].shape[0]
                s0 = int(rng.integers(0, Z - S + 1))
                b_ct.append(it["ct_lat"][s0:s0+S].astype(np.float32))
                b_t1.append(it["t1_lat"][s0:s0+S].astype(np.float32))
                pr_orig = it["pr_lat"][s0:s0+S].astype(np.float32)
                b_pr_clean.append(pr_orig)
                pr = pr_orig
                r_pr = rng.random()
                if r_pr < 0.12:
                    pr = np.zeros_like(pr)
                elif r_pr < 0.55:
                    pr = pr + rng.normal(0.0, 0.12, size=pr.shape).astype(np.float32)
                b_pr.append(pr)
                b_zpos.append(np.arange(s0, s0 + S, dtype=np.float32) / float(Z - 1))
                b_st.append(it["style_id"])

            z_ct = torch.from_numpy(np.stack(b_ct)).to(dev, non_blocking=True)
            z_t1 = torch.from_numpy(np.stack(b_t1)).to(dev, non_blocking=True)
            z_pr = torch.from_numpy(np.stack(b_pr)).to(dev, non_blocking=True)
            z_pr_clean = torch.from_numpy(np.stack(b_pr_clean)).to(dev, non_blocking=True)
            z_pos = torch.from_numpy(np.stack(b_zpos)).to(dev, non_blocking=True)
            st_t = torch.tensor(b_st, device=dev, dtype=torch.long)

            sig = torch.sigmoid(torch.randn((args.batch, S), device=dev, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3)
            loss_mask = torch.ones((args.batch, S), device=dev, dtype=torch.float32)
            for b in range(args.batch):
                m = rng.random()
                if m < 0.25:
                    sig[b, :4] = 0.0
                    loss_mask[b, :4] = 0.0
                elif m < (0.75 if args.rollout_mode == "hann" else 0.50):
                    sig[b, :] = sig[b, 0]

            noise = torch.randn_like(z_ct)
            s_v = sig.view(args.batch, S, 1, 1, 1)
            if args.bridge_sigma > 0.0:
                x1 = z_pr_clean + float(args.bridge_sigma) * noise
                z_noisy = (1.0 - s_v) * z_ct + s_v * x1
                v_tgt = x1 - z_ct
            else:
                z_noisy = (1.0 - s_v) * z_ct + s_v * noise
                v_tgt = noise - z_ct

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v_pred = net(z_noisy, z_t1, z_pr, sig, z_pos, st_t)

            per_sl = (v_pred - v_tgt).pow(2).mean(dim=(2, 3, 4))
            loss = (per_sl * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
            if args.x0_w > 0.0 or args.zdiff_w > 0.0:
                z0_pred = z_noisy - s_v * v_pred
                if args.x0_w > 0.0:
                    x0_err = torch.sqrt((z0_pred - z_ct).pow(2) + 1e-4).mean(dim=(2, 3, 4))
                    w_t = (1.15 - sig).clamp(0.15, 1.15) * loss_mask
                    loss = loss + float(args.x0_w) * ((x0_err * w_t).sum() / w_t.sum().clamp_min(1.0))
                if args.zdiff_w > 0.0:
                    dz_p = z0_pred[:, 1:] - z0_pred[:, :-1]
                    dz_t = z_ct[:, 1:] - z_ct[:, :-1]
                    m_dz = loss_mask[:, 1:] * loss_mask[:, :-1]
                    dz_err = (dz_p - dz_t).pow(2).mean(dim=(2, 3, 4))
                    loss = loss + float(args.zdiff_w) * ((dz_err * m_dz).sum() / m_dz.sum().clamp_min(1.0))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            M5.update_ema(ema_net, net, decay=0.999 if step > 500 else 0.985)
            ep_loss += float(loss.item())

        if ep % args.eval_every == 0 or ep == args.epochs:
            max_s = len(va_cache) if ep == args.epochs else 24
            n_st = 8 if args.bridge_sigma > 0.0 else 14
            va = evaluate_wm_val(
                ema_net, va_cache, args.hires_dir, vae, bn_mean, bn_std, j_net, j_res, j_phys, dev,
                n_steps=n_st, max_scans=max_s, bridge_sigma=args.bridge_sigma, cache_ram=(not args.lazy_disk), rollout_mode=args.rollout_mode,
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
                f"ep {ep:3d}/{args.epochs} {time.time()-t0:6.0f}s loss={ep_loss/steps_per_ep:.4f} | "
                f"VAL(n={va['n_val_eval']}) Head={va['head_hu_mae']:.1f}HU Brain={va['brain_hu_mae']:.2f}HU Bone={va['bone_hu_mae']:.1f}HU "
                f"SkEdge={va['skull_edge_mae']:.1f}HU PSNR={va['psnr']:.2f}dB SSIM={va['ssim']:.4f} "
                f"HF-FFT={va['hf_fft_err']:.4f} GR={va['grad_ratio']:.3f} | "
                f"Judge Mac100={va['judge_mac100']:.4f} M1={va['judge_m1']:.4f} | {cohs}",
                flush=True,
            )
            ckpt = {
                "model_name": "pigment-mri2ct-v5-flux2-wm-bridge" if args.bridge_sigma > 0.0 else "pigment-mri2ct-v5-flux2-wm",
                "mode": "flux2_wm_bridge" if args.bridge_sigma > 0.0 else "flux2_wm",
                "dim": args.dim,
                "depth": args.depth,
                "heads": args.heads,
                "slab_len": S,
                "bridge_sigma": args.bridge_sigma,
                "rollout_mode": args.rollout_mode,
                "prior_dir": args.prior_dir,
                "n_params": n_params,
                "best_ep": ep,
                "val": va,
                "state": {k: v.detach().cpu() for k, v in ema_net.state_dict().items()},
            }
            torch.save(ckpt, os.path.join(args.out_dir, "mri2ct_v5_flux2_wm_last.pt"))
            if score > best_score:
                best_score = score
                torch.save(ckpt, os.path.join(args.out_dir, "mri2ct_v5_flux2_wm_best.pt"))
                with open(os.path.join(args.out_dir, "val_metrics.json"), "w") as f:
                    json.dump({"best_ep": ep, "mode": "flux2_wm", "params_m": round(n_params / 1e6, 2), "val": va}, f, indent=2)

    print(f"DONE MRI2CT-v5-FLUX2-WM in {time.time()-t0:.1f}s | best_score={best_score:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat-dir", default="data/v2_cache/flux2_latents")
    ap.add_argument("--hires-dir", default="data/v2_cache/mri2ct_v5_hires")
    ap.add_argument("--judge-ckpt", default="out/pigment101/p101-229M-160-r2/pigment101_best_mac100.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--slab-len", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--steps-per-ep", type=int, default=150)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--bridge-sigma", type=float, default=0.0)
    ap.add_argument("--x0-w", type=float, default=0.0)
    ap.add_argument("--zdiff-w", type=float, default=0.0)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--prior-dir", default="")
    ap.add_argument("--rollout-mode", default="ar", choices=["ar", "hann"])
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lazy-disk", action="store_true")
    ap.add_argument("--seed", type=int, default=5701)
    args = ap.parse_args()
    train_main(args)


if __name__ == "__main__":
    main()
