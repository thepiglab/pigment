#!/usr/bin/env python3
"""PIGMENT-MRI2CT v5 (`v5-Clean` & `v5-Sharp`): Native Sub-Millimeter (224x256x160, ~0.67mm)
Coarse-to-Fine 3D T1w MRI -> Full-HU (-1024..+2048 HU) Head CT with:
  - 16-bit full-dynamic-range T1w MRI + explicit 3D High-Pass Laplacian & Gradient edge channels
  - Frozen v4-FullHU global prior with train-time spatial/blur/bias jitter (snaps edges to native 0.67mm MRI!)
  - Multi-Window Charbonnier L1 (4x skull-table boundary weight + 4x brain-window weight)
  - 3D Radial High-Frequency FFT Spectral Loss (amplitude + log-spectrum energy match)
  - 3D Multi-Scale Laplacian Pyramid & Gradient Loss
  - (`--mode sharp`) 3D Dual-Scale Conditional Spectral-Norm PatchGAN (Brain + Soft + Bone windows)
    + Multi-Layer Feature Matching + Lazy R1 Penalty + Stochastic Noise Channel for authentic CT texture!
  - Full-volume 224x256x160 Hann-window tiled evaluation + High-Freq Sharpness / FFT metrics
    + Independent Separate-Family Frozen PIGMENT-101 229M Anatomical Judge!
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
from torch.nn.utils.parametrizations import spectral_norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_ham101_dataset as P101
import train_v10_frontier as F10
import optimizers_v10 as OPT10
import train_mri2ct_v4 as M4

HI_RES = (224, 256, 160)
PATCH = (128, 128, 96)
HU_MIN, HU_MAX = -1024.0, 2048.0
HU_SPAN = HU_MAX - HU_MIN
N_STYLES = 4
N_CLS_101 = P101.NUM_CLS_HAM101


def extract_t1_highfreq(t1):
    """Explicit 3D high-pass Laplacian + gradient magnitude from 16-bit T1w MRI."""
    smooth = F.avg_pool3d(t1, kernel_size=5, stride=1, padding=2)
    hp = (t1 - smooth) * 4.0
    dx = F.pad(t1[:, :, 1:, :, :] - t1[:, :, :-1, :, :], (0, 0, 0, 0, 0, 1))
    dy = F.pad(t1[:, :, :, 1:, :] - t1[:, :, :, :-1, :], (0, 0, 0, 1, 0, 0))
    dz = F.pad(t1[:, :, :, :, 1:] - t1[:, :, :, :, :-1], (0, 1, 0, 0, 0, 0))
    grad = torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-6) * 3.0
    return hp.clamp(-2.0, 2.0), grad.clamp(0.0, 3.0)


def hu_to_windows(hu):
    br = torch.clamp(hu / 80.0, 0.0, 1.0)
    soft = torch.clamp((hu + 150.0) / 400.0, 0.0, 1.0)
    bone = torch.clamp((hu + 400.0) / 2000.0, 0.0, 1.0)
    wide = torch.clamp((hu + 50.0) / 300.0, 0.0, 1.0)
    return br, soft, bone, wide


def blend_hires_hu(hu_raw, br_win):
    """Seamless cosine full-HU fusion keeping sub-HU brain sharpness + full -1024..+2048 bone/air."""
    hu_br = br_win * 80.0
    w_lo = torch.clamp((hu_raw - (-10.0)) / 15.0, 0.0, 1.0)
    w_hi = torch.clamp((95.0 - hu_raw) / 23.0, 0.0, 1.0)
    w = 0.5 * (1.0 - torch.cos(math.pi * (w_lo * w_hi)))
    return torch.clamp(hu_raw * (1.0 - w) + hu_br * w, HU_MIN, HU_MAX)


def make_patch_coords(B, starts, pshape, full_shape, device, dtype):
    """Exact global [-1, 1] 3D coordinates for each patch inside full HI_RES head."""
    xs = []
    ys = []
    zs = []
    for (sx, sy, sz) in starts:
        gx = torch.linspace(2.0 * sx / (full_shape[0] - 1) - 1.0,
                            2.0 * (sx + pshape[0] - 1) / (full_shape[0] - 1) - 1.0,
                            pshape[0], device=device, dtype=dtype).view(1, pshape[0], 1, 1).expand(1, *pshape)
        gy = torch.linspace(2.0 * sy / (full_shape[1] - 1) - 1.0,
                            2.0 * (sy + pshape[1] - 1) / (full_shape[1] - 1) - 1.0,
                            pshape[1], device=device, dtype=dtype).view(1, 1, pshape[1], 1).expand(1, *pshape)
        gz = torch.linspace(2.0 * sz / (full_shape[2] - 1) - 1.0,
                            2.0 * (sz + pshape[2] - 1) / (full_shape[2] - 1) - 1.0,
                            pshape[2], device=device, dtype=dtype).view(1, 1, 1, pshape[2]).expand(1, *pshape)
        xs.append(torch.cat([gx, gy, gz], dim=0))
    return torch.stack(xs, dim=0)  # (B, 3, px, py, pz)


class MRI2CTv5HiResNet3D(nn.Module):
    """Native sub-millimeter 5-stage Style-FiLM + SE + Bottleneck-MHSA Residual 3D U-Net."""
    def __init__(self, c=(32, 64, 128, 256, 384), n_styles=N_STYLES, use_noise=False):
        super().__init__()
        self.channels = list(c)
        self.n_styles = n_styles
        self.use_noise = use_noise
        # [t1, t1_hp, t1_grad, prior_hu_norm, prior_br, prior_wd, coords(3), style_oh(4), z_noise(1)]
        in_ch = 1 + 2 + 3 + 3 + n_styles + 1
        sdim = 64
        self.style_mlp = nn.Sequential(
            nn.Embedding(n_styles, sdim),
            nn.Linear(sdim, sdim),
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
            nn.Conv3d(c[0], 2, 1),  # [delta_hu_raw, delta_br_raw]
        )
        # Zero-init final residual conv so training starts smoothly from calibrated v4 prior!
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, t1, prior_hu, coords, style_id, noise_scale=1.0, z_noise=None):
        B, _, X, Y, Z = t1.shape
        t1_hp, t1_grad = extract_t1_highfreq(t1)
        pr_norm = torch.clamp((prior_hu - HU_MIN) / HU_SPAN, 0.0, 1.0)
        pr_br, _, _, pr_wd = hu_to_windows(prior_hu)
        st_idx = style_id.long().clamp(0, self.n_styles - 1)
        s_emb = self.style_mlp(st_idx)
        st_oh = F.one_hot(st_idx, self.n_styles).to(t1.dtype).view(B, self.n_styles, 1, 1, 1).expand(B, self.n_styles, X, Y, Z)
        if self.use_noise and noise_scale > 0.0:
            if z_noise is None:
                z_noise = torch.randn((B, 1, X, Y, Z), device=t1.device, dtype=t1.dtype) * float(noise_scale)
            else:
                z_noise = z_noise.to(t1.dtype) * float(noise_scale)
        else:
            z_noise = torch.zeros((B, 1, X, Y, Z), device=t1.device, dtype=t1.dtype)

        x = torch.cat([t1, t1_hp, t1_grad, pr_norm, pr_br, pr_wd, coords.to(t1.dtype), st_oh, z_noise], dim=1)
        s0 = self.e0(x, s_emb)
        s1 = self.e1(s0, s_emb)
        s2 = self.e2(s1, s_emb)
        s3 = self.e3(s2, s_emb)
        b = self.bot(self.attn(self.e4(s3, s_emb)), s_emb)

        u3 = self.d3(torch.cat([F.interpolate(b, size=s3.shape[2:], mode="trilinear", align_corners=False), s3], dim=1), s_emb)
        u2 = self.d2(torch.cat([F.interpolate(u3, size=s2.shape[2:], mode="trilinear", align_corners=False), s2], dim=1), s_emb)
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[2:], mode="trilinear", align_corners=False), s1], dim=1), s_emb)
        u0 = self.d0(torch.cat([F.interpolate(u1, size=s0.shape[2:], mode="trilinear", align_corners=False), s0], dim=1), s_emb)
        out = self.head(u0).float()

        hu_raw = torch.clamp(prior_hu.float() + 1500.0 * torch.tanh(out[:, :1]), HU_MIN, HU_MAX)
        br_win = torch.clamp(pr_br.float() + 0.50 * torch.tanh(out[:, 1:2]), 0.0, 1.0)
        hu_full = blend_hires_hu(hu_raw, br_win)
        return hu_full, hu_raw, br_win


class SNPatchDisc3D(nn.Module):
    """Single-scale 3D Conditional Spectral-Norm PatchGAN (no InstanceNorm so absolute CT HU contrast is preserved!)."""
    def __init__(self, in_ch=5, base=32, n_layers=4):
        super().__init__()
        layers = [nn.Sequential(spectral_norm(nn.Conv3d(in_ch, base, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))]
        ch = base
        for i in range(1, n_layers):
            nxt = min(base * (2 ** i), 256)
            st = 2 if i < n_layers - 1 else 1
            layers.append(nn.Sequential(
                spectral_norm(nn.Conv3d(ch, nxt, 4, stride=st, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            ))
            ch = nxt
        self.blocks = nn.ModuleList(layers)
        self.out_conv = spectral_norm(nn.Conv3d(ch, 1, 3, stride=1, padding=1))

    def forward(self, x):
        feats = []
        h = x
        for blk in self.blocks:
            h = blk(h)
            feats.append(h)
        return self.out_conv(h), feats


class MultiScalePatchDisc3D(nn.Module):
    """Dual-scale 3D PatchGAN: D_fine (full 0.67mm micro-texture/grain/spots) + D_med (2x pooled structure)."""
    def __init__(self, in_ch=5):
        super().__init__()
        self.d_fine = SNPatchDisc3D(in_ch=in_ch, base=32, n_layers=4)
        self.d_med = SNPatchDisc3D(in_ch=in_ch, base=32, n_layers=3)

    def forward(self, t1, hu, style_id):
        br, soft, bone, _ = hu_to_windows(hu)
        st = (style_id.float() / max(1, N_STYLES - 1)).view(-1, 1, 1, 1, 1).expand_as(t1)
        x = torch.cat([t1, br, soft, bone, st], dim=1)
        o1, f1 = self.d_fine(x)
        x2 = F.avg_pool3d(x, kernel_size=2, stride=2)
        o2, f2 = self.d_med(x2)
        return (o1, o2), (f1, f2)


def charbonnier(a, b, eps=1e-3):
    d = a - b
    return torch.sqrt(d * d + eps * eps)


def grad3d_mag(x):
    dx = F.pad(x[:, :, 1:, :, :] - x[:, :, :-1, :, :], (0, 0, 0, 0, 0, 1))
    dy = F.pad(x[:, :, :, 1:, :] - x[:, :, :, :-1, :], (0, 0, 0, 1, 0, 0))
    dz = F.pad(x[:, :, :, :, 1:] - x[:, :, :, :, :-1], (0, 1, 0, 0, 0, 0))
    return torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-6)


_FFT_W_CACHE = {}


def fft3d_hf_loss(pred, target):
    """3D Radial High-Frequency Weighted Spectral Loss (complex + log-amplitude energy match)."""
    pf = pred.float()
    tf = target.float()
    key = (pf.shape[2:], pf.device)
    if key not in _FFT_W_CACHE:
        X, Y, Z = pf.shape[2:]
        fx = torch.fft.fftfreq(X, device=pf.device).view(1, 1, X, 1, 1)
        fy = torch.fft.fftfreq(Y, device=pf.device).view(1, 1, 1, Y, 1)
        fz = torch.fft.rfftfreq(Z, device=pf.device).view(1, 1, 1, 1, Z // 2 + 1)
        rad = torch.sqrt(fx * fx + fy * fy + fz * fz)  # [0..0.866]
        w = 1.0 + 5.0 * rad
        _FFT_W_CACHE[key] = w
    w = _FFT_W_CACHE[key]
    Fp = torch.fft.rfftn(pf, dim=(2, 3, 4), norm="ortho")
    Ft = torch.fft.rfftn(tf, dim=(2, 3, 4), norm="ortho")
    l_cplx = (w * (Fp - Ft).abs()).mean()
    l_log = (w * (torch.log1p(Fp.abs() * 4.0) - torch.log1p(Ft.abs() * 4.0)).abs()).mean()
    return 0.55 * l_cplx + 0.45 * l_log


def laplacian_pyramid_loss(pred, target, weight):
    loss = 0.0
    p, t, w = pred.float(), target.float(), weight.float()
    for sc in range(3):
        lp = p - F.avg_pool3d(p, 3, stride=1, padding=1)
        lt = t - F.avg_pool3d(t, 3, stride=1, padding=1)
        loss = loss + (w * charbonnier(lp, lt, eps=1e-3)).mean()
        if sc < 2:
            p = F.avg_pool3d(p, 2, stride=2)
            t = F.avg_pool3d(t, 2, stride=2)
            w = F.avg_pool3d(w, 2, stride=2)
    return loss / 3.0


def corrupt_prior_for_train(prior_hu, rng):
    """Train-time prior corruption so v5 NEVER blindly trusts v4's smooth prior & snaps edges to 0.67mm MRI!"""
    # prior_hu: (B, 1, px, py, pz) float32 on GPU
    B = prior_hu.shape[0]
    out = prior_hu.clone()
    for b in range(B):
        r = rng.random()
        if r < 0.10:
            # Heavy blur dropout: forces v5 to reconstruct sharply from 16-bit T1w alone!
            out[b:b+1] = F.avg_pool3d(out[b:b+1], kernel_size=9, stride=1, padding=4)
        elif r < 0.80:
            # Random +/-2 vox shift (~1.3mm) simulating unseen test skull-table misalignment
            sx = int(rng.integers(-2, 3))
            sy = int(rng.integers(-2, 3))
            sz = int(rng.integers(-2, 3))
            if sx != 0 or sy != 0 or sz != 0:
                out[b:b+1] = torch.roll(out[b:b+1], shifts=(sx, sy, sz), dims=(2, 3, 4))
            if rng.random() < 0.55:
                k = 3 if rng.random() < 0.5 else 5
                out[b:b+1] = F.avg_pool3d(out[b:b+1], kernel_size=k, stride=1, padding=k // 2)
            bias = float(rng.uniform(-14.0, 14.0))
            out[b:b+1] = torch.clamp(out[b:b+1] + bias, HU_MIN, HU_MAX)
    return out


class HiResVolumeCache:
    """Fast lazy-loading cache for sub-millimeter 224x256x160 MRI2CT-v5 paired volumes."""
    def __init__(self, cache_dir, splits):
        with open(os.path.join(cache_dir, "index.json")) as f:
            idx = json.load(f)
        self.cache_dir = cache_dir
        self.entries = [e for e in idx["entries"] if e["split"] in splits]
        self._mem = {}

    def __len__(self):
        return len(self.entries)

    def get(self, i, cache_in_ram=False):
        e = self.entries[i]
        k = e["key"]
        if k in self._mem:
            return self._mem[k]
        z = np.load(os.path.join(self.cache_dir, f"{k}.npz"), allow_pickle=False)
        ham101_128 = None
        hu_shift = 0.0
        v4_p = os.path.join("data/v2_cache/mri2ct_fullhu", f"{k}.npz")
        if os.path.exists(v4_p):
            z4 = np.load(v4_p, allow_pickle=False)
            # Exact P.MARGIN_LO = (16, 16, 40) aligns 1-to-1 with [lo_w, hi_w] (r=0.99996!)
            ham101_128 = z4["ham101"][16:144, 16:176, 40:136].astype(np.uint8)
            hu_shift = float(z4["hu_shift"]) if "hu_shift" in z4 else 0.0
        item = {
            "key": k,
            "dataset": e["dataset"],
            "split": e["split"],
            "split_era": e["split_era"],
            "style_id": int(e["style_id"]),
            "hu_i16": z["hu_i16"],
            "t1_u16": z["t1_u16"],
            "prior_hu_128_i16": z["prior_hu_128_i16"],
            "ham101_128": ham101_128,
            "hu_shift": hu_shift,
        }
        if cache_in_ram:
            self._mem[k] = item
        return item


def build_hann_weight(pshape, device):
    wx = torch.hann_window(pshape[0], periodic=False, device=device).clamp_min(0.05)
    wy = torch.hann_window(pshape[1], periodic=False, device=device).clamp_min(0.05)
    wz = torch.hann_window(pshape[2], periodic=False, device=device).clamp_min(0.05)
    return (wx[:, None, None] * wy[None, :, None] * wz[None, None, :])[None, None]


def get_tile_starts(full_shape=HI_RES, pshape=PATCH):
    xs = [0, full_shape[0] - pshape[0]]
    ys = [0, (full_shape[1] - pshape[1]) // 2, full_shape[1] - pshape[1]]
    zs = [0, full_shape[2] - pshape[2]]
    return [(x, y, z) for x in xs for y in ys for z in zs]


@torch.no_grad()
def predict_full_hires(net, t1_hi_t, prior_hi_t, style_id, dev, noise_scale=1.0, seed=42):
    """Smooth Hann-window tiled full 224x256x160 sub-millimeter 3D inference (~0.35s on B200!)."""
    net.eval()
    starts = get_tile_starts(HI_RES, PATCH)
    w_tile = build_hann_weight(PATCH, dev)
    acc = torch.zeros((1, 1, *HI_RES), device=dev, dtype=torch.float32)
    wsum = torch.zeros((1, 1, *HI_RES), device=dev, dtype=torch.float32)
    st_t = torch.tensor([int(style_id)], device=dev, dtype=torch.long)

    # Global consistent noise field so tile boundaries never clash in stochastic texture!
    if getattr(net, "use_noise", False) and noise_scale > 0.0:
        gen = torch.Generator(device=dev).manual_seed(seed)
        z_global = torch.randn((1, 1, *HI_RES), generator=gen, device=dev, dtype=torch.float32)
    else:
        z_global = None

    px, py, pz = PATCH
    for (sx, sy, sz) in starts:
        t1_p = t1_hi_t[:, :, sx:sx+px, sy:sy+py, sz:sz+pz]
        pr_p = prior_hi_t[:, :, sx:sx+px, sy:sy+py, sz:sz+pz]
        zp = z_global[:, :, sx:sx+px, sy:sy+py, sz:sz+pz] if z_global is not None else None
        coords = make_patch_coords(1, [(sx, sy, sz)], PATCH, HI_RES, dev, torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            hu_p, _, _ = net(t1_p, pr_p, coords, st_t, noise_scale=noise_scale, z_noise=zp)
        acc[:, :, sx:sx+px, sy:sy+py, sz:sz+pz] += hu_p.float() * w_tile
        wsum[:, :, sx:sx+px, sy:sy+py, sz:sz+pz] += w_tile
    return torch.clamp(acc / wsum.clamp_min(1e-5), HU_MIN, HU_MAX)


@torch.no_grad()
def evaluate_full_hires(net, val_cache, judge_net, judge_res, judge_phys, dev, noise_scale=1.0):
    net.eval()
    by_coh = defaultdict(lambda: defaultdict(list))
    all_m = defaultdict(list)

    for i in range(len(val_cache)):
        it = val_cache.get(i, cache_in_ram=True)
        t1_hi = torch.from_numpy(it["t1_u16"].astype(np.float32) / 65535.0)[None, None].to(dev)
        hu_gt = torch.from_numpy(it["hu_i16"].astype(np.float32))[None, None].to(dev)
        pr_128 = torch.from_numpy(it["prior_hu_128_i16"].astype(np.float32))[None, None].to(dev)
        pr_hi = F.interpolate(pr_128, size=HI_RES, mode="trilinear", align_corners=False)

        hu_pr = predict_full_hires(net, t1_hi, pr_hi, it["style_id"], dev, noise_scale=noise_scale, seed=1000 + i)

        head_m = hu_gt > -500.0
        bone_m = hu_gt > 250.0
        gt_g = grad3d_mag(hu_gt / HU_SPAN)
        pr_g = grad3d_mag(hu_pr / HU_SPAN)
        skull_edge_m = (hu_gt > -200.0) & (gt_g > 0.08)

        head_mae = float((hu_pr - hu_gt).abs()[head_m].mean().item()) if head_m.any() else 0.0
        bone_mae = float((hu_pr - hu_gt).abs()[bone_m].mean().item()) if bone_m.any() else 0.0
        skull_edge_mae = float((hu_pr - hu_gt).abs()[skull_edge_m].mean().item()) if skull_edge_m.any() else 0.0
        mse = float(((hu_pr - hu_gt) ** 2)[head_m].mean().item()) if head_m.any() else 1.0
        psnr = 10.0 * math.log10((HU_SPAN ** 2) / max(mse, 1e-6))
        ssim = M4.ssim_3d_fast(hu_pr, hu_gt, data_range=HU_SPAN)

        # High-frequency sharpness & FFT metrics on center brain+skull crop
        c_pr = hu_pr[:, :, 48:176, 64:192, 32:128]
        c_gt = hu_gt[:, :, 48:176, 64:192, 32:128]
        br_pr = torch.clamp(c_pr / 80.0, 0.0, 1.0)
        br_gt = torch.clamp(c_gt / 80.0, 0.0, 1.0)
        hf_fft = float(fft3d_hf_loss(br_pr, br_gt).item())
        g_ratio = float((grad3d_mag(br_pr).mean() / grad3d_mag(br_gt).mean().clamp_min(1e-5)).item())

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
    summary["by_cohort"] = {
        ds: {k: round(float(np.mean(v)), 4) for k, v in dm.items()}
        for ds, dm in sorted(by_coh.items())
    }
    return summary


def sample_train_batch(tr_cache, tr_probs, batch_size, rng, dev):
    px, py, pz = PATCH
    idxs = rng.choice(len(tr_cache), size=batch_size, replace=True, p=tr_probs)
    b_t1, b_hu, b_pr128, b_st, b_starts, b_flips = [], [], [], [], [], []
    for idx in idxs:
        it = tr_cache.get(int(idx), cache_in_ram=True)
        sx = int(rng.integers(0, HI_RES[0] - px + 1))
        sy = int(rng.integers(0, HI_RES[1] - py + 1))
        sz = int(rng.integers(0, HI_RES[2] - pz + 1))

        t1 = it["t1_u16"][sx:sx+px, sy:sy+py, sz:sz+pz].astype(np.float32) / 65535.0
        hu = it["hu_i16"][sx:sx+px, sy:sy+py, sz:sz+pz].astype(np.float32)
        flip = bool(rng.random() < 0.5)
        if flip:
            t1 = t1[::-1].copy()
            hu = hu[::-1].copy()

        # Realistic MRI contrast/gamma/noise aug (preserves 16-bit micro-structure)
        g = float(rng.uniform(0.84, 1.18))
        sc = float(rng.uniform(0.92, 1.08))
        bi = float(rng.uniform(-0.04, 0.04))
        t1 = np.clip((t1 ** g) * sc + bi, 0.0, 1.0).astype(np.float32)
        if rng.random() < 0.30:
            t1 = np.clip(t1 + rng.normal(0.0, float(rng.uniform(0.003, 0.015)), size=t1.shape).astype(np.float32), 0.0, 1.0)

        b_t1.append(t1[None])
        b_hu.append(hu[None])
        b_pr128.append(it["prior_hu_128_i16"].astype(np.float32)[None])
        b_st.append(it["style_id"])
        b_starts.append((sx, sy, sz))
        b_flips.append(flip)

    t1_t = torch.from_numpy(np.stack(b_t1)).to(dev, non_blocking=True)
    hu_t = torch.from_numpy(np.stack(b_hu)).to(dev, non_blocking=True)
    pr128_t = torch.from_numpy(np.stack(b_pr128)).to(dev, non_blocking=True)
    pr_hi_all = F.interpolate(pr128_t, size=HI_RES, mode="trilinear", align_corners=False)
    pr_patches = []
    coord_starts = []
    for b, ((sx, sy, sz), flip) in enumerate(zip(b_starts, b_flips)):
        p = pr_hi_all[b:b+1, :, sx:sx+px, sy:sy+py, sz:sz+pz]
        if flip:
            p = torch.flip(p, dims=(2,))
            coord_starts.append(((HI_RES[0] - px) - sx, sy, sz))
        else:
            coord_starts.append((sx, sy, sz))
        pr_patches.append(p)
    pr_t = torch.cat(pr_patches, dim=0)
    st_t = torch.tensor(b_st, device=dev, dtype=torch.long)
    coords = make_patch_coords(batch_size, coord_starts, PATCH, HI_RES, dev, torch.float32)
    return t1_t, hu_t, pr_t, coords, st_t


@torch.no_grad()
def update_ema(ema_net, net, decay=0.998):
    for ep, p in zip(ema_net.parameters(), net.parameters()):
        ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train_main(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    tr_cache = HiResVolumeCache(args.cache_dir, {"train", "train_extra"})
    va_cache = HiResVolumeCache(args.cache_dir, {"val"})
    by_ds = defaultdict(int)
    for e in tr_cache.entries:
        by_ds[(e["dataset"], e["split"])] += 1
    print(f"Loaded MRI2CT-v5 Sub-mm {HI_RES} Cache: train={len(tr_cache)} ({dict(by_ds)}), val={len(va_cache)}", flush=True)

    ds_cnt = defaultdict(float)
    for e in tr_cache.entries:
        ds_cnt[e["dataset"]] += 1.0
    tr_probs = np.array([1.0 / (ds_cnt[e["dataset"]] ** 0.65) for e in tr_cache.entries], dtype=np.float64)
    tr_probs /= tr_probs.sum()

    use_gan = (args.mode == "sharp")
    chs = (32, 64, 128, 256, 384)
    net = MRI2CTv5HiResNet3D(c=chs, n_styles=N_STYLES, use_noise=use_gan).to(dev)
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        ick = torch.load(args.init_ckpt, map_location=dev, weights_only=False)
        net.load_state_dict(ick["state"], strict=True)
        print(f"Warm-started v5 from {args.init_ckpt} (best_ep={ick.get('best_ep')})", flush=True)
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"MRI2CT-v5 ({args.mode}): ch={chs} params={n_params/1e6:.2f}M use_gan={use_gan}", flush=True)

    disc = opt_d = None
    if use_gan:
        disc = MultiScalePatchDisc3D(in_ch=5).to(dev)
        opt_d = torch.optim.AdamW(disc.parameters(), lr=args.d_lr, betas=(0.0, 0.9), weight_decay=1e-4)
        print(f"  3D Dual-Scale SN-PatchGAN Discriminator: {sum(p.numel() for p in disc.parameters())/1e6:.2f}M params", flush=True)

    j_net, j_res, j_phys = M4.load_frozen_p101(args.judge_ckpt, dev)
    print(f"Loaded Independent Frozen Judge: {os.path.basename(os.path.dirname(args.judge_ckpt))}", flush=True)

    opt_g = OPT10.build_v10_optimizer(net, opt_name="normuon", lr=args.lr, weight_decay=1e-4, width_mult=1.0, use_mup=False)

    steps_per_ep = args.steps_per_ep
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(6 * steps_per_ep, total_steps // 10)
    rng = np.random.default_rng(args.seed)

    # Baseline v4 prior evaluation on exact same sub-mm VAL grid for apples-to-apples comparison!
    if args.eval_prior_baseline:
        va0 = evaluate_full_hires(ema_net, va_cache, j_net, j_res, j_phys, dev, noise_scale=0.0)
        print(
            f"[v4-Prior Baseline @ {HI_RES}] HeadMAE={va0['head_hu_mae']:.1f}HU BrainMAE={va0['brain_hu_mae']:.2f}HU "
            f"BoneMAE={va0['bone_hu_mae']:.1f}HU SkullEdge={va0['skull_edge_mae']:.1f}HU PSNR={va0['psnr']:.2f}dB "
            f"SSIM={va0['ssim']:.4f} HF-FFT={va0['hf_fft_err']:.4f} GradRatio={va0['grad_ratio']:.3f} | "
            f"Judge Mac100={va0['judge_mac100']:.4f} M1={va0['judge_m1']:.4f}",
            flush=True,
        )

    best_score = -1e9
    step = 0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        net.train()
        if disc is not None:
            disc.train()
        ep_rec = ep_fft = ep_gan = ep_d = 0.0
        gan_w = 0.0
        if use_gan and ep >= args.gan_start_ep:
            ramp = min(1.0, (ep - args.gan_start_ep + 1) / float(max(1, args.gan_ramp_ep)))
            gan_w = args.gan_w * ramp

        for _ in range(steps_per_ep):
            step += 1
            if step <= warmup_steps:
                lr_mult = step / max(1, warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_g.param_groups:
                pg["lr"] = (pg["base_lr"] if "base_lr" in pg else args.lr) * lr_mult

            t1_t, hu_gt, pr_clean, coords, st_t = sample_train_batch(tr_cache, tr_probs, args.batch, rng, dev)
            pr_in = corrupt_prior_for_train(pr_clean, rng)

            # ---- 1. Discriminator step (only when GAN active) ----
            if disc is not None and gan_w > 0.0:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        hu_fake_det, _, _ = net(t1_t, pr_in, coords, st_t, noise_scale=1.0)
                opt_d.zero_grad(set_to_none=True)
                do_r1 = (step % 16 == 0)
                hu_real_in = hu_gt.detach().requires_grad_(do_r1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda" and not do_r1)):
                    (dr1, dr2), _ = disc(t1_t, hu_real_in, st_t)
                    (df1, df2), _ = disc(t1_t, hu_fake_det.detach(), st_t)
                    l_d = 0.5 * (
                        F.relu(1.0 - dr1.float()).mean() + F.relu(1.0 + df1.float()).mean()
                        + F.relu(1.0 - dr2.float()).mean() + F.relu(1.0 + df2.float()).mean()
                    )
                if do_r1:
                    r1_grads = torch.autograd.grad(
                        outputs=dr1.float().sum() + dr2.float().sum(),
                        inputs=hu_real_in,
                        create_graph=True,
                        only_inputs=True,
                    )[0]
                    l_r1 = 0.5 * 5.0 * (r1_grads.float().pow(2).sum(dim=(1, 2, 3, 4)).mean()) * 1e-4
                    l_d = l_d + l_r1
                l_d.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
                opt_d.step()
                ep_d += float(l_d.item())

            # ---- 2. Generator step ----
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                hu_full, hu_raw, br_pred = net(t1_t, pr_in, coords, st_t, noise_scale=1.0 if use_gan else 0.0)

            gt_br, gt_soft, gt_bone, _ = hu_to_windows(hu_gt)
            pr_br_f, pr_soft_f, pr_bone_f, _ = hu_to_windows(hu_full)

            # Edge-aware anatomical weighting (4x skull tables + 2x bone + 3x brain!)
            with torch.no_grad():
                gt_g = grad3d_mag(hu_gt / HU_SPAN)
                skull_edge = ((hu_gt > -200.0) & (gt_g > 0.06)).float()
                bone_m = (hu_gt > 250.0).float()
                brain_m = ((hu_gt > -5.0) & (hu_gt < 85.0)).float()
                w_hu = 1.0 + 4.0 * skull_edge + 2.0 * bone_m + 2.0 * brain_m
                w_br = 1.0 + 3.5 * brain_m

            l_hu = (w_hu * charbonnier(hu_full / HU_SPAN, hu_gt / HU_SPAN, eps=1e-3)).mean()
            l_raw = (w_hu * charbonnier(hu_raw / HU_SPAN, hu_gt / HU_SPAN, eps=1e-3)).mean()
            l_br = (w_br * charbonnier(br_pred, gt_br, eps=2e-3)).mean() + 0.5 * (w_br * charbonnier(pr_br_f, gt_br, eps=2e-3)).mean()
            l_soft = (w_br * charbonnier(pr_soft_f, gt_soft, eps=2e-3)).mean()
            l_bone = ((1.0 + 3.0 * skull_edge + 2.0 * bone_m) * charbonnier(pr_bone_f, gt_bone, eps=2e-3)).mean()

            l_fft = fft3d_hf_loss(pr_br_f, gt_br) + 0.8 * fft3d_hf_loss(pr_bone_f, gt_bone)
            l_lap = laplacian_pyramid_loss(pr_br_f, gt_br, w_br) + 0.8 * laplacian_pyramid_loss(pr_bone_f, gt_bone, 1.0 + 2.0 * skull_edge)

            loss = (
                2.8 * l_hu + 0.8 * l_raw + 2.8 * l_br + 1.0 * l_soft + 1.5 * l_bone
                + args.fft_w * l_fft + args.lap_w * l_lap
            )
            ep_rec += float((l_hu + l_br + l_bone).item())
            ep_fft += float(l_fft.item())

            if disc is not None and gan_w > 0.0:
                for p in disc.parameters():
                    p.requires_grad_(False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    (df1, df2), (ff1, ff2) = disc(t1_t, hu_full, st_t)
                    with torch.no_grad():
                        _, (fr1, fr2) = disc(t1_t, hu_gt, st_t)
                l_adv = -0.5 * (df1.float().mean() + df2.float().mean())
                l_fm = 0.0
                for a, b in list(zip(ff1, fr1)) + list(zip(ff2, fr2)):
                    l_fm = l_fm + (a.float() - b.float()).abs().mean()
                l_fm = l_fm / float(len(ff1) + len(ff2))
                loss = loss + gan_w * l_adv + (args.fm_w * (gan_w / max(args.gan_w, 1e-6))) * l_fm
                ep_gan += float(l_adv.item())
                for p in disc.parameters():
                    p.requires_grad_(True)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt_g.step()
            update_ema(ema_net, net, decay=0.998 if step > 200 else 0.98)

        if ep % args.eval_every == 0 or ep == args.epochs:
            va = evaluate_full_hires(ema_net, va_cache, j_net, j_res, j_phys, dev, noise_scale=1.0 if use_gan else 0.0)
            # Selection favors anatomical fidelity + low Head/Bone/Brain MAE + crisp high-frequency FFT!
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
                f"ep {ep:3d}/{args.epochs} {time.time()-t0:6.0f}s rec={ep_rec/steps_per_ep:.4f} fft={ep_fft/steps_per_ep:.4f} "
                f"gan={ep_gan/steps_per_ep:.3f} d={ep_d/steps_per_ep:.3f} | "
                f"VAL Head={va['head_hu_mae']:.1f}HU Brain={va['brain_hu_mae']:.2f}HU Bone={va['bone_hu_mae']:.1f}HU "
                f"SkEdge={va['skull_edge_mae']:.1f}HU PSNR={va['psnr']:.2f}dB SSIM={va['ssim']:.4f} "
                f"HF-FFT={va['hf_fft_err']:.4f} GR={va['grad_ratio']:.3f} | "
                f"Judge Mac100={va['judge_mac100']:.4f} M1={va['judge_m1']:.4f} | {cohs}",
                flush=True,
            )
            # Only compare best after GAN is fully active (for sharp mode) so we save sharpest GAN model too!
            can_save_best = (not use_gan) or (ep >= args.gan_start_ep + args.gan_ramp_ep)
            ckpt = {
                "model_name": f"pigment-mri2ct-v5-{args.mode}",
                "mode": args.mode,
                "channels": list(chs),
                "n_styles": N_STYLES,
                "use_noise": bool(use_gan),
                "hi_res": list(HI_RES),
                "patch_shape": list(PATCH),
                "hu_min": HU_MIN,
                "hu_max": HU_MAX,
                "n_params": n_params,
                "best_ep": ep,
                "val": va,
                "state": {k: v.detach().cpu() for k, v in ema_net.state_dict().items()},
            }
            torch.save(ckpt, os.path.join(args.out_dir, "mri2ct_v5_last.pt"))
            if can_save_best and score > best_score:
                best_score = score
                torch.save(ckpt, os.path.join(args.out_dir, "mri2ct_v5_best.pt"))
                with open(os.path.join(args.out_dir, "val_metrics.json"), "w") as f:
                    json.dump({"best_ep": ep, "mode": args.mode, "params_m": round(n_params / 1e6, 2), "val": va}, f, indent=2)

    print(f"DONE MRI2CT-v5 ({args.mode}) in {time.time()-t0:.1f}s | best_score={best_score:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("clean", "sharp"), default="clean")
    ap.add_argument("--cache-dir", default="data/v2_cache/mri2ct_v5_hires")
    ap.add_argument("--judge-ckpt", default="out/pigment101/p101-229M-160-r2/pigment101_best_mac100.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--steps-per-ep", type=int, default=80)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.006)
    ap.add_argument("--d-lr", type=float, default=0.0002)
    ap.add_argument("--fft-w", type=float, default=0.55)
    ap.add_argument("--lap-w", type=float, default=0.60)
    ap.add_argument("--gan-w", type=float, default=0.04)
    ap.add_argument("--fm-w", type=float, default=2.0)
    ap.add_argument("--gan-start-ep", type=int, default=20)
    ap.add_argument("--gan-ramp-ep", type=int, default=15)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--eval-prior-baseline", action="store_true")
    ap.add_argument("--seed", type=int, default=5501)
    args = ap.parse_args()
    train_main(args)


if __name__ == "__main__":
    main()
