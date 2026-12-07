#!/usr/bin/env python3
"""MRI2CT-v4 (`pigment-mri2ct`): Zero-Leakage Full-HU 3D MRI -> Head CT & PixelPort-101 Synthesizer.

Two modes in one clean cluster-agnostic codebase:
  1. `standalone_fullhu` (`pigment-mri2ct`):
       Input:  Raw T1w MRI ONLY (1ch) + 3D spatial coords (3ch) + CT scanner style (4ch).
               NO FreeSurfer labels required at inference!
       Output: Full Hounsfield Units (-1024..+2048 HU) covering air, sinuses, CSF, brain parenchyma,
               vessels, diploe, and cortical skull bone + high-precision [brain, wide] CT windows.
  2. `synth_pixelport101` (`MRI2CT-v4-Synth`):
       Input:  T1w MRI + 4-ch coarse tissue priors (from HAM-101) + coords + 4-way CT style.
       Output: Ultra-crisp 101-class-preserving synthetic CTs (`synth_ct_v4`) for PIGMENT-101 v2.

Supervision (strictly TRAIN-only, zero VAL/test leakage):
  - Multi-window HU L1 (Full HU + Skull Bone + High-Precision Brain/Soft-Tissue)
  - Cross-head HU <-> Window consistency loss
  - 3D Finite-Difference Gradient L1 + Multi-scale Pool2 L1
  - Frozen PIGMENT-101 (101-class!) Multi-Scale Perceptual Feature Loss + 101-Class Seg Loss
  - Independent separate-family Frozen PIGMENT-101 Judge for zero-bias VAL/Test evaluation (MOOSE).
"""
import argparse
import glob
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_ham101_dataset as P101
import train_v9_wholebrain as W9
import train_v10_frontier as F10
import optimizers_v10 as OPT10

MASTER = (128, 160, 96)
STORED = (160, 192, 152)
MARGIN_LO = (16, 16, 28)  # exact match with W9.MARGIN_LO!
N_CLS_101 = P101.NUM_CLS_HAM101
FLIP_101_NP = np.array(P101.FLIP_HAM101, dtype=np.int64)
N_STYLES = 4  # 0: SunYatSen-Brain, 1: SunYatSen-Bone, 2: SynthRAD2023-RT, 3: SynthRAD2025-HN
HU_MIN, HU_MAX = -1024.0, 2048.0
HU_SPAN = HU_MAX - HU_MIN  # 3072.0


def coarse_tissue_from_ham101(h101):
    """4-ch coarse tissue prior from 101-class labels: [cortex, WM, CSF/vent, deepGM/BS/Cb]."""
    ctx = (((h101 >= 1) & (h101 <= 6)) | (h101 >= 37)).float()
    wm = ((h101 == 35) | (h101 == 36) | (h101 == 31) | (h101 == 32)).float()
    csf = ((h101 >= 7) & (h101 <= 13)).float()
    deep = (((h101 >= 14) & (h101 <= 30)) | (h101 == 33) | (h101 == 34)).float()
    return torch.stack([ctx, wm, csf, deep], dim=1)


def make_coords_3d(B, X, Y, Z, device, dtype):
    gx = torch.linspace(-1.0, 1.0, X, device=device, dtype=dtype).view(1, 1, X, 1, 1).expand(B, 1, X, Y, Z)
    gy = torch.linspace(-1.0, 1.0, Y, device=device, dtype=dtype).view(1, 1, 1, Y, 1).expand(B, 1, X, Y, Z)
    gz = torch.linspace(-1.0, 1.0, Z, device=device, dtype=dtype).view(1, 1, 1, 1, Z).expand(B, 1, X, Y, Z)
    return torch.cat([gx, gy, gz], dim=1)


class SEBlock3D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        mid = max(8, ch // r)
        self.fc1 = nn.Linear(ch, mid)
        self.fc2 = nn.Linear(mid, ch)

    def forward(self, x):
        w = x.mean(dim=(2, 3, 4))
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w)))).view(x.shape[0], x.shape[1], 1, 1, 1)
        return x * w


class StyleResBlock3D(nn.Module):
    def __init__(self, ci, co, style_dim=64, stride=1):
        super().__init__()
        self.c1 = nn.Conv3d(ci, co, 3, stride=stride, padding=1, bias=False)
        self.n1 = nn.InstanceNorm3d(co, affine=True)
        self.c2 = nn.Conv3d(co, co, 3, padding=1, bias=False)
        self.n2 = nn.InstanceNorm3d(co, affine=True)
        self.film = nn.Linear(style_dim, co * 2)
        self.se = SEBlock3D(co)
        self.skip = nn.Conv3d(ci, co, 1, stride=stride, bias=False) if (ci != co or stride != 1) else nn.Identity()

    def forward(self, x, s_emb):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        gb = self.film(s_emb).view(x.shape[0], -1, 1, 1, 1)
        gamma, beta = gb.chunk(2, dim=1)
        h = h * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta
        h = self.se(h)
        return F.silu(h + self.skip(x))


class BottleneckMHSA3D(nn.Module):
    def __init__(self, ch, heads=8):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(ch)
        self.qkv = nn.Linear(ch, ch * 3, bias=False)
        self.proj = nn.Linear(ch, ch)
        self.norm2 = nn.LayerNorm(ch)
        self.ffn = nn.Sequential(nn.Linear(ch, ch * 2), nn.SiLU(), nn.Linear(ch * 2, ch))

    def forward(self, x):
        B, C, X, Y, Z = x.shape
        t = x.flatten(2).transpose(1, 2)  # (B, N, C)
        h = self.norm1(t)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        H = self.heads
        D = C // H
        q = q.view(B, -1, H, D).transpose(1, 2)
        k = k.view(B, -1, H, D).transpose(1, 2)
        v = v.view(B, -1, H, D).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v)
        a = a.transpose(1, 2).contiguous().view(B, -1, C)
        t = t + self.proj(a)
        t = t + self.ffn(self.norm2(t))
        return t.transpose(1, 2).view(B, C, X, Y, Z)


class MRI2CTv4Net3D(nn.Module):
    """5-stage Style-FiLM + SE + Bottleneck-Attention 3D U-Net for Full-HU & Windowed MRI->CT."""
    def __init__(self, c=(32, 64, 128, 256, 384), use_tissue=False, n_styles=N_STYLES):
        super().__init__()
        self.use_tissue = use_tissue
        self.n_styles = n_styles
        self.channels = list(c)
        in_ch = 1 + 3 + n_styles + (4 if use_tissue else 0)
        sdim = 64
        self.style_mlp = nn.Sequential(
            nn.Embedding(n_styles, sdim),
            nn.Linear(sdim, sdim),
            nn.SiLU(),
            nn.Linear(sdim, sdim),
        )
        self.e0 = StyleResBlock3D(in_ch, c[0], sdim, stride=1)
        self.e1 = StyleResBlock3D(c[0], c[1], sdim, stride=2)
        self.e2 = StyleResBlock3D(c[1], c[2], sdim, stride=2)
        self.e3 = StyleResBlock3D(c[2], c[3], sdim, stride=2)
        self.e4 = StyleResBlock3D(c[3], c[4], sdim, stride=2)
        self.attn = BottleneckMHSA3D(c[4], heads=8 if c[4] % 8 == 0 else 4)
        self.bot = StyleResBlock3D(c[4], c[4], sdim, stride=1)

        self.d3 = StyleResBlock3D(c[4] + c[3], c[3], sdim)
        self.d2 = StyleResBlock3D(c[3] + c[2], c[2], sdim)
        self.d1 = StyleResBlock3D(c[2] + c[1], c[1], sdim)
        self.d0 = StyleResBlock3D(c[1] + c[0], c[0], sdim)
        self.head = nn.Sequential(
            nn.Conv3d(c[0], c[0], 3, padding=1, bias=False),
            nn.InstanceNorm3d(c[0], affine=True),
            nn.SiLU(),
            nn.Conv3d(c[0], 3, 1),  # [hu_norm, m_brain, m_wide]
        )

    def forward(self, t1, style_id, ham101=None):
        B, _, X, Y, Z = t1.shape
        coords = make_coords_3d(B, X, Y, Z, t1.device, t1.dtype)
        st_idx = style_id.long().clamp(0, self.n_styles - 1)
        s_emb = self.style_mlp(st_idx)
        st_oh = F.one_hot(st_idx, self.n_styles).to(t1.dtype).view(B, self.n_styles, 1, 1, 1).expand(B, self.n_styles, X, Y, Z)
        if self.use_tissue:
            if ham101 is None:
                tis = torch.zeros((B, 4, X, Y, Z), device=t1.device, dtype=t1.dtype)
            else:
                tis = coarse_tissue_from_ham101(ham101).to(t1.dtype)
            x = torch.cat([t1, coords, st_oh, tis], dim=1)
        else:
            x = torch.cat([t1, coords, st_oh], dim=1)

        s0 = self.e0(x, s_emb)
        s1 = self.e1(s0, s_emb)
        s2 = self.e2(s1, s_emb)
        s3 = self.e3(s2, s_emb)
        b = self.bot(self.attn(self.e4(s3, s_emb)), s_emb)

        u3 = self.d3(torch.cat([F.interpolate(b, size=s3.shape[2:], mode="trilinear", align_corners=False), s3], dim=1), s_emb)
        u2 = self.d2(torch.cat([F.interpolate(u3, size=s2.shape[2:], mode="trilinear", align_corners=False), s2], dim=1), s_emb)
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[2:], mode="trilinear", align_corners=False), s1], dim=1), s_emb)
        u0 = self.d0(torch.cat([F.interpolate(u1, size=s0.shape[2:], mode="trilinear", align_corners=False), s0], dim=1), s_emb)
        out = torch.sigmoid(self.head(u0))
        return out[:, :1], out[:, 1:]  # hu_norm (B,1,...), m_win (B,2,...)


def blend_full_hu(hu_norm, m_win):
    """Seamless full-HU reconstruction combining bone/air range with sub-HU brain window sharpness."""
    hu_raw = hu_norm * HU_SPAN + HU_MIN
    hu_br = m_win[:, :1] * 80.0
    # Smooth cosine weight = 1 inside [5..72 HU], tapering cleanly to 0 outside [-10..95 HU]
    w_lo = torch.clamp((hu_raw - (-10.0)) / 15.0, 0.0, 1.0)
    w_hi = torch.clamp((95.0 - hu_raw) / 23.0, 0.0, 1.0)
    w = 0.5 * (1.0 - torch.cos(math.pi * (w_lo * w_hi)))
    return hu_raw * (1.0 - w) + hu_br * w


def grad3d_loss(pred, target, weight):
    loss = 0.0
    for dim in (2, 3, 4):
        dp = torch.diff(pred, dim=dim)
        dt = torch.diff(target, dim=dim)
        sl = [slice(None)] * 5
        sl[dim] = slice(1, None)
        loss = loss + (weight[tuple(sl)] * (dp - dt).abs()).mean()
    return loss / 3.0


def load_frozen_p101(ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    fam = ck.get("family", "resenc_ms")
    phys = bool(ck.get("physics_ch", True))
    in_ch = int(ck.get("in_ch", 5 if phys else 3))
    res = tuple(ck.get("res", MASTER))
    net = F10.FrontierUNet3D(
        family=fam, in_ch=in_ch, n_cls=N_CLS_101,
        width_mult=float(ck.get("width", 1.0)),
        use_mup=bool(ck.get("mup", True)),
        drop=0.0,
        qk_norm=bool(ck.get("qk_norm", True)),
    ).to(dev)
    net.load_state_dict(ck["state"], strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, res, phys


class P101FeatureExtractor:
    """Architecture-agnostic hook extractor for multi-scale [enc0..enc3] + 101-class logits."""
    def __init__(self, net, res, phys):
        self.net = net
        self.res = res
        self.phys = phys
        self._feats = []
        for name in ("enc0", "enc1", "enc2", "enc3"):
            getattr(net, name).register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self._feats.append(out)

    def __call__(self, m_2ch):
        self._feats = []
        inp = F.interpolate(m_2ch, size=self.res, mode="trilinear", align_corners=False) if tuple(m_2ch.shape[2:]) != tuple(self.res) else m_2ch
        x = F10.build_input_channels(inp, physics_ch=self.phys)
        logits = self.net(x, return_extra=False)
        feats = list(self._feats)
        self._feats = []
        return feats, logits


def perceptual_feat_loss(fp_list, ft_list):
    weights = (0.35, 0.30, 0.20, 0.15)
    loss = 0.0
    for w, fp, ft in zip(weights, fp_list, ft_list):
        with torch.no_grad():
            std = ft.float().std().clamp_min(1e-3)
        loss = loss + w * ((fp.float() - ft.float()).abs().mean() / std)
    return loss


def seg101_loss(logits, tgt101):
    if tuple(logits.shape[2:]) != tuple(tgt101.shape[1:]):
        tgt = F.interpolate(tgt101.unsqueeze(1).float(), size=logits.shape[2:], mode="nearest").squeeze(1).long()
    else:
        tgt = tgt101
    l_ce = F.cross_entropy(logits.float(), tgt)
    probs = F.softmax(logits.float(), dim=1)
    B, C = probs.shape[0], probs.shape[1]
    t_flat = tgt.reshape(B, -1)
    p_gt = probs.gather(1, tgt.unsqueeze(1)).squeeze(1).reshape(B, -1)
    inter = torch.zeros((B, C), device=probs.device, dtype=torch.float32).scatter_add(1, t_flat, p_gt)
    with torch.no_grad():
        tsum = torch.zeros((B, C), device=probs.device, dtype=torch.float32).scatter_add(1, t_flat, torch.ones_like(p_gt))
    psum = probs.sum(dim=(2, 3, 4))
    valid = (tsum[:, 1:] > 10).float()
    dice = (2.0 * inter[:, 1:] + 1.0) / (psum[:, 1:] + tsum[:, 1:] + 1.0)
    l_mac = ((1.0 - dice) * valid).sum() / valid.sum().clamp_min(1.0)
    pml, pmr = probs[:, 1] + probs[:, 3], probs[:, 2] + probs[:, 4]
    tml = ((tgt == 1) | (tgt == 3)).float()
    tmr = ((tgt == 2) | (tgt == 4)).float()
    dl = 1.0 - (2.0 * (pml * tml).sum((1, 2, 3)) + 1.0) / (pml.sum((1, 2, 3)) + tml.sum((1, 2, 3)) + 1.0)
    dr = 1.0 - (2.0 * (pmr * tmr).sum((1, 2, 3)) + 1.0) / (pmr.sum((1, 2, 3)) + tmr.sum((1, 2, 3)) + 1.0)
    return 0.30 * l_ce + 0.50 * l_mac + 0.40 * (0.5 * (dl + dr).mean())


def load_fullhu_items(manifest_path, cache_dir, splits):
    with open(manifest_path) as f:
        man = json.load(f)
    items = []
    for e in man["entries"]:
        if e.get("split") not in splits:
            continue
        if e.get("dataset") not in ("sunyatsen", "synthrad2023", "synthrad2025"):
            continue
        key = e["scan_id"].replace("::", "__").replace("/", "_")
        p = os.path.join(cache_dir, f"{key}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        items.append({
            "scan_id": e["scan_id"],
            "dataset": e["dataset"],
            "split_era": e.get("split_era", "v1_old"),
            "hu": z["hu"],          # int16 [160, 192, 152]
            "t1": z["t1"],          # uint8 [1, 160, 192, 152]
            "m": z["m"],            # uint8 [2, 160, 192, 152]
            "ham101": z["ham101"],  # uint8 [160, 192, 152]
            "style_id": int(z["style_id"]),
        })
    return items


def sample_crop(item, rng, aug=True):
    ox, oy, oz = MARGIN_LO
    if aug:
        ox = int(np.clip(ox + rng.integers(-8, 9), 0, STORED[0] - MASTER[0]))
        oy = int(np.clip(oy + rng.integers(-8, 9), 0, STORED[1] - MASTER[1]))
        oz = int(np.clip(oz + rng.integers(-10, 11), 0, STORED[2] - MASTER[2]))
    sx, sy, sz = MASTER
    t1 = item["t1"][:, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32) / 255.0
    m = item["m"][:, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32) / 255.0
    hu = item["hu"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32)
    h101 = item["ham101"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.int64)
    if aug and rng.random() < 0.5:
        t1 = t1[:, ::-1].copy()
        m = m[:, ::-1].copy()
        hu = hu[::-1].copy()
        h101 = FLIP_101_NP[h101[::-1]].copy()
    if aug:
        # Realistic MRI scanner contrast / bias-field / noise augmentation
        g = float(rng.uniform(0.78, 1.25))
        scale = float(rng.uniform(0.90, 1.10))
        bias = float(rng.uniform(-0.05, 0.05))
        t1 = np.clip((t1 ** g) * scale + bias, 0.0, 1.0)
        if rng.random() < 0.4:
            t1 = np.clip(t1 + rng.normal(0.0, float(rng.uniform(0.005, 0.025)), size=t1.shape).astype(np.float32), 0.0, 1.0)
    hu_norm = np.clip((hu - HU_MIN) / HU_SPAN, 0.0, 1.0)[None]
    return t1, hu_norm, hu[None], m, h101, item["style_id"]


def ssim_3d_fast(pred, target, data_range=3072.0):
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_x = F.avg_pool3d(pred, 5, stride=2, padding=2)
    mu_y = F.avg_pool3d(target, 5, stride=2, padding=2)
    sig_x = F.avg_pool3d(pred * pred, 5, stride=2, padding=2) - mu_x * mu_x
    sig_y = F.avg_pool3d(target * target, 5, stride=2, padding=2) - mu_y * mu_y
    sig_xy = F.avg_pool3d(pred * target, 5, stride=2, padding=2) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x.clamp_min(0) + sig_y.clamp_min(0) + c2)
    return float((num / den).mean().item())


@torch.no_grad()
def evaluate_mri2ct(net, items, judge_net, judge_res, judge_phys, dev):
    net.eval()
    rng = np.random.default_rng(0)
    by_coh = defaultdict(lambda: defaultdict(list))
    all_m = defaultdict(list)

    for it in items:
        t1, hu_norm, hu_gt, m_gt, h101, st = sample_crop(it, rng, aug=False)
        t1_t = torch.from_numpy(t1[None]).to(dev)
        hu_gt_t = torch.from_numpy(hu_gt[None]).to(dev)
        m_gt_t = torch.from_numpy(m_gt[None]).to(dev)
        h101_t = torch.from_numpy(h101[None]).to(dev)
        st_t = torch.tensor([st], device=dev)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pr_hu_n, pr_m = net(t1_t, st_t, h101_t if net.use_tissue else None)
        pr_hu_n = pr_hu_n.float()
        pr_m = pr_m.float()
        pr_hu = blend_full_hu(pr_hu_n, pr_m)

        head_mask = hu_gt_t > -500.0
        brain_mask = (h101_t > 0).unsqueeze(1)
        bone_mask = hu_gt_t > 250.0

        head_mae = float((pr_hu - hu_gt_t).abs()[head_mask].mean().item()) if head_mask.any() else 0.0
        brain_hu_mae = float(((pr_m[:, :1] - m_gt_t[:, :1]).abs() * 80.0)[brain_mask].mean().item()) if brain_mask.any() else 0.0
        bone_mae = float((pr_hu - hu_gt_t).abs()[bone_mask].mean().item()) if bone_mask.any() else 0.0
        mse = float(((pr_hu - hu_gt_t) ** 2)[head_mask].mean().item()) if head_mask.any() else 1.0
        psnr = 10.0 * math.log10((HU_SPAN ** 2) / max(mse, 1e-6))
        ssim = ssim_3d_fast(pr_hu, hu_gt_t, data_range=HU_SPAN)

        mac100 = m1_d = 0.0
        if judge_net is not None:
            pr_in = F.interpolate(pr_m, size=judge_res, mode="trilinear", align_corners=False) if tuple(judge_res) != MASTER else pr_m
            xj = F10.build_input_channels(pr_in, physics_ch=judge_phys)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                probs = F.softmax(judge_net(xj, return_extra=False).float(), dim=1)
            if tuple(judge_res) != MASTER:
                probs = F.interpolate(probs, size=MASTER, mode="trilinear", align_corners=False)
            probs = probs[0]
            pred = probs.argmax(dim=0)
            gt = h101_t[0]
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
        for k, v in [("head_hu_mae", head_mae), ("brain_hu_mae", brain_hu_mae), ("bone_hu_mae", bone_mae),
                     ("psnr", psnr), ("ssim", ssim), ("judge_mac100", mac100), ("judge_m1", m1_d)]:
            all_m[k].append(v)
            by_coh[ds][k].append(v)

    summary = {k: round(float(np.mean(v)), 4) for k, v in all_m.items()}
    summary["by_cohort"] = {
        ds: {k: round(float(np.mean(v)), 4) for k, v in dm.items()}
        for ds, dm in sorted(by_coh.items())
    }
    return summary


@torch.no_grad()
def synthesize_mri_cohorts(args):
    """Synthesize ultra-crisp 101-class-preserving synth_ct_v4 across Mindboggle-101, IXI, NKI-Elderly."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    net = MRI2CTv4Net3D(
        c=tuple(ck["channels"]),
        use_tissue=bool(ck["use_tissue"]),
        n_styles=int(ck.get("n_styles", N_STYLES)),
    ).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()

    with open(args.manifest) as f:
        man = json.load(f)
    mri_train_keys = {
        e["scan_id"].replace("::", "__").replace("/", "_")
        for e in man["entries"]
        if e.get("split") == "train" and e.get("task_group") == "mri_synth_ct"
    }

    styles = [int(x) for x in args.styles.split(",")]
    os.makedirs(args.synth_out_dir, exist_ok=True)

    # Collect (source_dataset, stem, t1_npz, ham101_npz)
    jobs = []
    for p in sorted(glob.glob(os.path.join(args.mri_npz_dir, "*.npz"))):
        key = os.path.basename(p)[:-4]
        if key not in mri_train_keys:
            continue
        lp = os.path.join(args.lbl_mri_dir, f"{key}.npz")
        if os.path.exists(lp):
            ds_name, stem = key.split("__", 1) if "__" in key else ("mri", key)
            jobs.append((ds_name, stem, p, lp))
    if args.nki_npz_dir and os.path.isdir(args.nki_npz_dir):
        for p in sorted(glob.glob(os.path.join(args.nki_npz_dir, "*.npz"))):
            stem = os.path.basename(p)[:-4]
            lp = os.path.join(args.lbl_nki_dir, f"nki_elderly__{stem}.npz")
            if os.path.exists(lp):
                jobs.append(("nki_elderly", stem, p, lp))

    print(f"[MRI2CT-v4 Synthesize] {len(jobs)} TRAIN-ONLY MRIs x {len(styles)} styles={styles} -> {args.synth_out_dir}", flush=True)
    t0 = time.time()
    written = 0
    for idx, (ds_name, stem, p_t1, p_lbl) in enumerate(jobs, 1):
        z = np.load(p_t1)
        t1_full = z["t1"].astype(np.float32) / 255.0  # (1, 160, 192, 152)
        zl = np.load(p_lbl)
        h101_full = (zl["ham101"] if "ham101" in zl else zl["pigment101"]).astype(np.int64)
        t1_t = torch.from_numpy(t1_full[None]).to(dev)
        h101_t = torch.from_numpy(h101_full[None]).to(dev) if net.use_tissue else None

        for st in styles:
            out_p = os.path.join(args.synth_out_dir, f"nki_elderly__s{st}__{stem}.npz" if ds_name == "nki_elderly" else f"synth_s{st}__{ds_name}__{stem}.npz")
            if os.path.exists(out_p) and os.path.getsize(out_p) > 50000:
                written += 1
                continue
            st_t = torch.tensor([st], device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                _, pr_m = net(t1_t, st_t, h101_t)
            m_u8 = np.round(np.clip(pr_m[0].float().cpu().numpy(), 0.0, 1.0) * 255.0).astype(np.uint8)
            tmp = f"{out_p}.tmp.npz"
            np.savez_compressed(
                tmp,
                m=m_u8,
                cls33=z["cls33"],
                walls=z["walls"],
                lo_w=z["lo_w"],
                hi_w=z["hi_w"],
                hu_shift=np.float32(0.0),
                label_quality=np.float32(0.92),
                style_id=np.int32(st),
                source_dataset=np.array(ds_name),
            )
            os.replace(tmp, out_p)
            written += 1
        if idx % 100 == 0 or idx == len(jobs):
            print(f"  [{idx}/{len(jobs)}] written={written} elapsed={time.time()-t0:.1f}s", flush=True)
    print(f"DONE synth_ct_v4: {written} synthetic CT volumes in {time.time()-t0:.1f}s!", flush=True)


def train_main(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    tr_items = load_fullhu_items(args.manifest, args.cache_dir, {"train"})
    va_items = load_fullhu_items(args.manifest, args.cache_dir, {"val"})
    print(f"Loaded MRI2CT-v4 Full-HU paired cache: train={len(tr_items)}, val={len(va_items)}", flush=True)
    by_ds_tr = defaultdict(int)
    for it in tr_items:
        by_ds_tr[it["dataset"]] += 1
    print(f"  train cohorts: {dict(by_ds_tr)}", flush=True)

    # Cohort-balanced sampling probabilities so SynthRAD2025 gets fair weight alongside SunYatSen & SynthRAD2023
    ds_counts = {d: float(c) for d, c in by_ds_tr.items()}
    tr_probs = np.array([1.0 / (ds_counts[it["dataset"]] ** 0.7) for it in tr_items], dtype=np.float64)
    tr_probs /= tr_probs.sum()

    use_tissue = (args.mode == "synth_pixelport101")
    chs = (20, 40, 80, 160, 224) if args.compact else (32, 64, 128, 256, 384)
    net = MRI2CTv4Net3D(c=chs, use_tissue=use_tissue, n_styles=N_STYLES).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"MRI2CT-v4 ({args.mode}, compact={args.compact}): ch={chs} params={n_params/1e6:.2f}M", flush=True)

    # Frozen 101-class PixelPort teacher & separate independent MOOSE judge
    t_net, t_res, t_phys = load_frozen_p101(args.teacher_ckpt, dev)
    teacher = P101FeatureExtractor(t_net, t_res, t_phys)
    j_net, j_res, j_phys = load_frozen_p101(args.judge_ckpt, dev)
    print(f"Loaded Frozen Teacher={os.path.basename(os.path.dirname(args.teacher_ckpt))} & Independent Judge={os.path.basename(os.path.dirname(args.judge_ckpt))}", flush=True)

    opt = OPT10.build_v10_optimizer(net, opt_name="normuon", lr=args.lr, weight_decay=1e-4, width_mult=1.0, use_mup=False)
    steps_per_ep = max(24, len(tr_items) // args.batch)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(5 * steps_per_ep, total_steps // 10)
    rng = np.random.default_rng(args.seed)

    best_score = -1e9
    t0 = time.time()
    step = 0
    for ep in range(1, args.epochs + 1):
        net.train()
        ep_loss = ep_hu = ep_br = ep_perc = ep_seg = 0.0
        for _ in range(steps_per_ep):
            step += 1
            if step <= warmup_steps:
                lr_mult = step / max(1, warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult if "base_lr" in pg else args.lr * lr_mult

            idxs = rng.choice(len(tr_items), size=args.batch, replace=True, p=tr_probs)
            b_t1, b_hun, b_hu, b_m, b_h101, b_st = [], [], [], [], [], []
            for idx in idxs:
                t1, hun, hu, m, h101, st = sample_crop(tr_items[idx], rng, aug=True)
                b_t1.append(t1); b_hun.append(hun); b_hu.append(hu); b_m.append(m); b_h101.append(h101); b_st.append(st)

            t1_t = torch.from_numpy(np.stack(b_t1)).to(dev)
            hun_t = torch.from_numpy(np.stack(b_hun)).to(dev)
            hu_t = torch.from_numpy(np.stack(b_hu)).to(dev)
            m_t = torch.from_numpy(np.stack(b_m)).to(dev)
            h101_t = torch.from_numpy(np.stack(b_h101)).to(dev)
            st_t = torch.tensor(b_st, device=dev)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                pr_hun, pr_m = net(t1_t, st_t, h101_t if use_tissue else None)

                brain_m = (h101_t > 0).unsqueeze(1).float()
                bone_m = (hu_t > 250.0).float()
                w_hu = 1.0 + 1.5 * brain_m + 2.0 * bone_m
                w_win = 1.0 + 3.5 * brain_m

                l_hu = (w_hu * (pr_hun.float() - hun_t).abs()).mean()
                l_win = (w_win * (pr_m.float() - m_t).abs()).mean()

                # Cross-head HU <-> window consistency
                pr_hu_raw = pr_hun.float() * HU_SPAN + HU_MIN
                w_br_from_hu = torch.clamp(pr_hu_raw / 80.0, 0.0, 1.0)
                w_wd_from_hu = torch.clamp((pr_hu_raw + 50.0) / 300.0, 0.0, 1.0)
                l_cons = (w_win * (torch.cat([w_br_from_hu, w_wd_from_hu], dim=1) - pr_m.float()).abs()).mean()

                l_grad = grad3d_loss(pr_hun.float(), hun_t, w_hu) + grad3d_loss(pr_m.float(), m_t, w_win)
                l_pool = (
                    (F.avg_pool3d(pr_hun.float(), 2) - F.avg_pool3d(hun_t, 2)).abs().mean()
                    + (F.avg_pool3d(pr_m.float(), 2) - F.avg_pool3d(m_t, 2)).abs().mean()
                )

                # Frozen 101-class PixelPort perceptual + segmentation loss
                with torch.no_grad():
                    ft_real, _ = teacher(m_t)
                fp_pred, seg_logits = teacher(pr_m)
                l_perc = perceptual_feat_loss(fp_pred, ft_real)
                l_seg = seg101_loss(seg_logits, h101_t)

                loss = (
                    2.5 * l_hu + 2.5 * l_win + 0.6 * l_cons
                    + 0.45 * l_grad + 0.30 * l_pool
                    + args.perc_w * l_perc + args.seg_w * l_seg
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

            ep_loss += float(loss.item())
            ep_hu += float(l_hu.item())
            ep_br += float(l_win.item())
            ep_perc += float(l_perc.item())
            ep_seg += float(l_seg.item())

        if ep % args.eval_every == 0 or ep == args.epochs:
            va = evaluate_mri2ct(net, va_items, j_net, j_res, j_phys, dev)
            # Composite selection score: maximize Judge Mac100 + minimize Brain & Head HU MAE
            score = va["judge_mac100"] - 0.008 * va["brain_hu_mae"] - 0.0008 * va["head_hu_mae"]
            cohs = " ".join(f"{k}:{v['judge_mac100']:.4f}/{v['brain_hu_mae']:.1f}HU" for k, v in va["by_cohort"].items())
            print(
                f"ep {ep:3d}/{args.epochs} {time.time()-t0:6.0f}s loss={ep_loss/steps_per_ep:.4f} | "
                f"VAL HeadMAE={va['head_hu_mae']:.1f}HU BrainMAE={va['brain_hu_mae']:.2f}HU BoneMAE={va['bone_hu_mae']:.1f}HU "
                f"PSNR={va['psnr']:.2f}dB SSIM={va['ssim']:.4f} | Judge Mac100={va['judge_mac100']:.4f} M1={va['judge_m1']:.4f} | {cohs}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                ckpt = {
                    "model_name": "pigment-mri2ct-v4",
                    "mode": args.mode,
                    "compact": bool(args.compact),
                    "channels": list(chs),
                    "use_tissue": bool(use_tissue),
                    "n_styles": N_STYLES,
                    "hu_min": HU_MIN,
                    "hu_max": HU_MAX,
                    "n_params": n_params,
                    "best_ep": ep,
                    "val": va,
                    "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                }
                torch.save(ckpt, os.path.join(args.out_dir, "mri2ct_v4_best.pt"))
                with open(os.path.join(args.out_dir, "val_metrics.json"), "w") as f:
                    json.dump({"best_ep": ep, "mode": args.mode, "params_m": round(n_params / 1e6, 2), "val": va}, f, indent=2)

    print(f"DONE MRI2CT-v4 ({args.mode}) in {time.time()-t0:.1f}s | best_score={best_score:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train")
    pt.add_argument("--mode", choices=("standalone_fullhu", "synth_pixelport101"), default="standalone_fullhu")
    pt.add_argument("--compact", action="store_true")
    pt.add_argument("--manifest", default="./data/splits/manifest.json")
    pt.add_argument("--cache-dir", default="./data/cache/mri2ct_fullhu")
    pt.add_argument("--teacher-ckpt", default="./checkpoints/pigment101_teacher.pt")
    pt.add_argument("--judge-ckpt", default="./checkpoints/pigment101_judge.pt")
    pt.add_argument("--out-dir", required=True)
    pt.add_argument("--epochs", type=int, default=200)
    pt.add_argument("--batch", type=int, default=2)
    pt.add_argument("--lr", type=float, default=0.008)
    pt.add_argument("--perc-w", type=float, default=0.20)
    pt.add_argument("--seg-w", type=float, default=0.18)
    pt.add_argument("--eval-every", type=int, default=20)
    pt.add_argument("--seed", type=int, default=2026)

    ps = sub.add_parser("synthesize")
    ps.add_argument("--ckpt", required=True)
    ps.add_argument("--manifest", default="./data/splits/manifest.json")
    ps.add_argument("--mri-npz-dir", default="./data/cache/mri_only")
    ps.add_argument("--nki-npz-dir", default="./data/cache/mri_only_extra")
    ps.add_argument("--lbl-mri-dir", default="./data/cache/mri_labels")
    ps.add_argument("--lbl-nki-dir", default="./data/cache/mri_labels_extra")
    ps.add_argument("--synth-out-dir", default="./data/cache/synth_ct_v4")
    ps.add_argument("--styles", default="0,1,2,3")

    args = ap.parse_args()
    if args.cmd == "train":
        train_main(args)
    else:
        synthesize_mri_cohorts(args)


if __name__ == "__main__":
    main()
