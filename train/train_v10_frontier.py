#!/usr/bin/env python3
"""v10 Frontier Full-Resolution 3D Whole-Brain & Motor Cortex Lab (Zero-Leakage).

Removes ALL browser-era bottlenecks (NO s2d 2x downsampling!) to push raw segmentation accuracy
to the true frontier on modern data-center and workstation GPUs:
  1. True Full-Resolution stride-1 3D Conv stem at native 128x160x96 (~1.45 mm) or 144x176x112 (~1.25 mm)
  2. Three orthogonal full-res frontier families (all InstanceNorm3d + Bilateral Mirror + Multi-Scale DS):
       - `resenc`      : Full-Res nnU-Net ResEnc-XL (3x3x3 Residual 3D Conv + SE + Mirror)
       - `hybrid_attn` : Full-Res 3D ResEnc + Global 3D Pre-LN MHSA at L3 & L4 + Mirror
       - `mednext_full`: Full-Res 3D MedNeXt (5x5x5 Large-Kernel Inverted Bottleneck + Mirror)
  3. Exact muP width scaling (`--width 0.5 / 1.0 / 1.5 / 2.0` -> ~8M to ~140M+ params)
     with zero-init readout + 1/width scaling and built-in `--coord-check`!
  4. Frontier Optimizers via `optimizers_v10.py`: `adamw`, `muon` (Muon3D Newton-Schulz), `soap` (SOAP3D)
  5. Controlled Data-Mixture (`--synth-frac`, `--cohort-balance`), Batch-Size (`--batch`, `--grad-accum`),
     and Resolution scaling strictly on `VAL` (never touching `LOCKED_TEST`!).
"""
import argparse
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
import torch.utils.checkpoint as ckpt_utils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leakage_guard as LG
import optimizers_v10 as OPT10
import prepare_v9_multiclass as V9
import train_m1_unet_v8 as V8
import train_v9_wholebrain as W9

N_CLS = V9.NUM_CLS_V9
FLIP_IDX = W9.FLIP_IDX


def _gn_groups(c):
    for g in (16, 8, 4, 2, 1):
        if c % g == 0:
            return g
    return 1


class SE3d(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        mid = max(8, c // r)
        self.fc1 = nn.Linear(c, mid)
        self.fc2 = nn.Linear(mid, c)

    def forward(self, x):
        g = x.mean(dim=(2, 3, 4))
        g = torch.sigmoid(self.fc2(F.silu(self.fc1(g))))
        return x * g[:, :, None, None, None]


class MirrorFusion3d(nn.Module):
    """Equivariant L<->R hemisphere mirror fusion (dim=2 is RAS X-axis)."""
    def __init__(self, c):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv3d(c * 2, c, 1, bias=False),
            nn.InstanceNorm3d(c, affine=True),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return x + self.proj(torch.cat([x, torch.flip(x, dims=[2])], dim=1))


class GlobalMHSA3d(nn.Module):
    """Pre-LayerNorm 3D Global Self-Attention with 6-feat spatial coord projection, optional QK-Norm, + FFN."""
    def __init__(self, c, n_heads=8, drop=0.0, qk_norm=False):
        super().__init__()
        while c % n_heads != 0 and n_heads > 1:
            n_heads //= 2
        self.c = c
        self.n_heads = n_heads
        self.head_dim = c // n_heads
        self.qk_norm = bool(qk_norm)
        self.pos_proj = nn.Linear(6, c, bias=False)
        self.ln1 = nn.LayerNorm(c, eps=1e-5)
        self.qkv = nn.Linear(c, 3 * c, bias=True)
        if self.qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim, eps=1e-5)
            self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-5)
        self.out_proj = nn.Linear(c, c, bias=True)
        self.ln2 = nn.LayerNorm(c, eps=1e-5)
        self.ffn = nn.Sequential(
            nn.Linear(c, c * 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(c * 2, c),
        )
        nn.init.normal_(self.pos_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(self, x):
        b, c, nx, ny, nz = x.shape
        n = nx * ny * nz
        tok = x.reshape(b, c, n).transpose(1, 2)
        pos = self.pos_proj(V8.coord6_tokens(nx, ny, nz, x.device, x.dtype))
        h = self.ln1(tok + pos.unsqueeze(0))
        qkv = self.qkv(h).reshape(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, c)
        tok = tok + self.out_proj(out)
        tok = tok + self.ffn(self.ln2(tok))
        return tok.transpose(1, 2).reshape(b, c, nx, ny, nz)


class MultiScaleResBlock3d(nn.Module):
    """Muon-native Multi-Scale 3D Residual Block: fused 3x3x3 (d=1) + 3x3x3 (d=2, 5x5x5 RF) at full TensorCore speed."""
    def __init__(self, ci, co, drop=0.0):
        super().__init__()
        self.c1 = nn.Conv3d(ci, co, 3, padding=1, bias=False)
        self.n1 = nn.InstanceNorm3d(co, affine=True)
        half = co // 2
        self.c2_local = nn.Conv3d(co, half, 3, padding=1, bias=False)
        self.c2_wide = nn.Conv3d(co, co - half, 3, padding=2, dilation=2, bias=False)
        self.n2 = nn.InstanceNorm3d(co, affine=True)
        self.skip = nn.Conv3d(ci, co, 1, bias=False) if ci != co else nn.Identity()
        self.drop = nn.Dropout3d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)), inplace=True)
        h = self.drop(h)
        h = torch.cat([self.c2_local(h), self.c2_wide(h)], dim=1)
        h = self.n2(h)
        return F.silu(h + self.skip(x), inplace=True)


class ResConvBlock3d(nn.Module):
    """Full-res nnU-Net ResEnc block: Conv3 -> IN -> SiLU -> Conv3 -> IN + skip -> SiLU."""
    def __init__(self, ci, co, drop=0.0):
        super().__init__()
        self.c1 = nn.Conv3d(ci, co, 3, padding=1, bias=False)
        self.n1 = nn.InstanceNorm3d(co, affine=True)
        self.c2 = nn.Conv3d(co, co, 3, padding=1, bias=False)
        self.n2 = nn.InstanceNorm3d(co, affine=True)
        self.skip = nn.Conv3d(ci, co, 1, bias=False) if ci != co else nn.Identity()
        self.drop = nn.Dropout3d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)), inplace=True)
        h = self.drop(h)
        h = self.n2(self.c2(h))
        return F.silu(h + self.skip(x), inplace=True)


class MedNeXtBlock3d(nn.Module):
    """Full-res 5x5x5 Large-Kernel MedNeXt Inverted Bottleneck block."""
    def __init__(self, c, expand=3, k=5):
        super().__init__()
        self.dw = nn.Conv3d(c, c, k, padding=k // 2, groups=c, bias=False)
        self.norm = nn.GroupNorm(_gn_groups(c), c)
        self.pw1 = nn.Conv3d(c, c * expand, 1, bias=False)
        self.pw2 = nn.Conv3d(c * expand, c, 1, bias=False)
        self.gamma = nn.Parameter(torch.ones(1, c, 1, 1, 1) * 0.1)

    def forward(self, x):
        h = self.norm(self.dw(x))
        h = F.gelu(self.pw1(h))
        h = self.pw2(h)
        return x + self.gamma * h


class DualPhysicsStem3d(nn.Module):
    """Dual-path CT physics stem: half InstanceNorm (scanner-invariant GM/WM) + half GroupNorm (preserves absolute HU skull/CSF/blood)."""
    def __init__(self, ci, co):
        super().__init__()
        h1 = co // 2
        h2 = co - h1
        self.c_rel = nn.Conv3d(ci, h1, 3, padding=1, bias=False)
        self.n_rel = nn.InstanceNorm3d(h1, affine=True)
        self.c_abs = nn.Conv3d(ci, h2, 3, padding=1, bias=False)
        self.n_abs = nn.GroupNorm(_gn_groups(h2), h2)

    def forward(self, x):
        a = F.silu(self.n_rel(self.c_rel(x)), inplace=True)
        b = F.silu(self.n_abs(self.c_abs(x)), inplace=True)
        return torch.cat([a, b], dim=1)


def build_input_channels(m_2ch, physics_ch=False):
    """Build 3-ch (brain, wide, GM[10..50]) or 5-ch (+ subdural/CSF[-40..160] + bone/calvarium[150..1200]) CT physics tensor."""
    x3 = W9.add_gm_ch(m_2ch)
    if not physics_ch:
        return x3
    # m_2ch[:, 1] encodes wide CT window [-200, 1400] HU linearly in [0, 1] -> hu_wide = m1 * 1600 - 200
    hu_w = m_2ch[:, 1:2] * 1600.0 - 200.0
    ch_subdural = torch.clamp((hu_w + 40.0) / 200.0, 0.0, 1.0)     # [-40, 160] HU: CSF / sulci / edema / acute blood
    ch_bone = torch.clamp((hu_w - 150.0) / 1050.0, 0.0, 1.0)       # [150, 1200] HU: inner skull table / falx / calcification
    return torch.cat([x3, ch_subdural, ch_bone], dim=1)


class FrontierUNet3D(nn.Module):
    """True Full-Resolution No-s2d 5-Stage 3D U-Net with muP width scaling, multi-scale DS, & optional grad checkpointing."""

    def __init__(self, family="resenc", in_ch=3, n_cls=N_CLS, width_mult=1.0, use_mup=True, drop=0.0, qk_norm=False, grad_ckpt=False):
        super().__init__()
        self.family = family
        self.in_ch = int(in_ch)
        self.width_mult = float(width_mult)
        self.use_mup = bool(use_mup)
        self.qk_norm = bool(qk_norm or family == "unified_ms_attn")
        self.grad_ckpt = bool(grad_ckpt)
        self.readout_scale = (1.0 / max(self.width_mult, 0.25)) if use_mup else 1.0

        # Base channel pyramid at width=1.0: [32, 64, 128, 256, 384] (5 stages: 1x, 1/2, 1/4, 1/8, 1/16)
        base = [32, 64, 128, 256, 384]
        ch = [max(16, int(round(c * width_mult / 8.0)) * 8) for c in base]
        self.ch = ch

        # Full-resolution stride-1 stem (NO s2d 2x downsampling!)
        if family == "unified_ms_attn":
            self.stem = DualPhysicsStem3d(in_ch + 3, ch[0])
        else:
            self.stem = nn.Sequential(
                nn.Conv3d(in_ch + 3, ch[0], 3, padding=1, bias=False),
                nn.InstanceNorm3d(ch[0], affine=True),
                nn.SiLU(inplace=True),
            )

        use_ms_family = family in ("resenc_ms", "unified_ms_attn")
        use_attn_family = family in ("hybrid_attn", "unified_ms_attn")

        def make_stage(ci, co, n_blk, use_mir=False, use_attn=False, k_mnx=5, stage_drop=0.0, allow_ms=True):
            layers = []
            if ci != co:
                layers.append(ResConvBlock3d(ci, co, drop=stage_drop))
                n_blk = max(1, n_blk - 1)
            for _ in range(n_blk):
                if family == "mednext_full":
                    layers.append(MedNeXtBlock3d(co, expand=3 if co <= 192 else 2, k=k_mnx))
                elif use_ms_family and allow_ms:
                    layers.append(MultiScaleResBlock3d(co, co, drop=stage_drop))
                else:
                    layers.append(ResConvBlock3d(co, co, drop=stage_drop))
            if use_attn:
                layers.append(GlobalMHSA3d(co, n_heads=8, drop=stage_drop, qk_norm=self.qk_norm))
            if use_mir:
                layers.append(MirrorFusion3d(co))
            layers.append(SE3d(co))
            return nn.Sequential(*layers)

        d_add = 1 if family == "resenc_deep" else 0
        # Encoder (5 full stages: L0=1x, L1=1/2, L2=1/4, L3=1/8, L4=1/16)
        self.enc0 = make_stage(ch[0], ch[0], n_blk=2 + d_add, use_mir=False, use_attn=False, allow_ms=False)
        self.down1 = nn.Conv3d(ch[0], ch[1], 3, stride=2, padding=1, bias=False)
        self.enc1 = make_stage(ch[1], ch[1], n_blk=2 + d_add, use_mir=False, use_attn=False, allow_ms=True)
        self.down2 = nn.Conv3d(ch[1], ch[2], 3, stride=2, padding=1, bias=False)
        self.enc2 = make_stage(ch[2], ch[2], n_blk=2 + d_add, use_mir=True, use_attn=False, stage_drop=drop * 0.5, allow_ms=True)
        self.down3 = nn.Conv3d(ch[2], ch[3], 3, stride=2, padding=1, bias=False)
        self.enc3 = make_stage(ch[3], ch[3], n_blk=3 + d_add, use_mir=True, use_attn=use_attn_family, stage_drop=drop, allow_ms=True)
        self.down4 = nn.Conv3d(ch[3], ch[4], 3, stride=2, padding=1, bias=False)
        self.enc4 = make_stage(ch[4], ch[4], n_blk=3 + d_add, use_mir=True, use_attn=use_attn_family, stage_drop=drop, allow_ms=False)

        # Decoder (trilinear upsample + skip concat + full-res blocks)
        self.dec3 = make_stage(ch[4] + ch[3], ch[3], n_blk=2 + d_add, use_mir=True, use_attn=use_attn_family, stage_drop=drop * 0.5, allow_ms=True)
        self.dec2 = make_stage(ch[3] + ch[2], ch[2], n_blk=2 + d_add, use_mir=True, use_attn=False, allow_ms=True)
        self.dec1 = make_stage(ch[2] + ch[1], ch[1], n_blk=2 + d_add, use_mir=False, use_attn=False, allow_ms=True)
        self.dec0 = make_stage(ch[1] + ch[0], ch[0], n_blk=2 + d_add, use_mir=False, use_attn=False, allow_ms=False)

        # Readout & Deep Supervision heads (zero-initialized for exact muP!)
        self.out_head = nn.Conv3d(ch[0], n_cls, 1)
        self.wall_head = nn.Conv3d(ch[0], 2, 1)
        self.ds_heads = nn.ModuleDict({
            "ds1": nn.Conv3d(ch[1], n_cls, 1),
            "ds2": nn.Conv3d(ch[2], n_cls, 1),
            "ds3": nn.Conv3d(ch[3], n_cls, 1),
        })
        self._init_mup()

    def _init_mup(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, a=0.0, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        if self.use_mup:
            for head in [self.out_head, self.wall_head, *self.ds_heads.values()]:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def _run_stage(self, mod, t):
        if self.grad_ckpt and self.training:
            return ckpt_utils.checkpoint(mod, t, use_reentrant=False)
        return mod(t)

    def forward(self, x, return_extra=False):
        # Append 3D normalized coords at full-res stem
        x = torch.cat([x, V8.coord_channels(x)], dim=1)
        s0 = self._run_stage(self.enc0, self.stem(x))
        s1 = self._run_stage(self.enc1, self.down1(s0))
        s2 = self._run_stage(self.enc2, self.down2(s1))
        s3 = self._run_stage(self.enc3, self.down3(s2))
        b = self._run_stage(self.enc4, self.down4(s3))

        u3 = self._run_stage(self.dec3, torch.cat([F.interpolate(b, size=s3.shape[2:], mode="trilinear", align_corners=False), s3], dim=1))
        u2 = self._run_stage(self.dec2, torch.cat([F.interpolate(u3, size=s2.shape[2:], mode="trilinear", align_corners=False), s2], dim=1))
        u1 = self._run_stage(self.dec1, torch.cat([F.interpolate(u2, size=s1.shape[2:], mode="trilinear", align_corners=False), s1], dim=1))
        u0 = self._run_stage(self.dec0, torch.cat([F.interpolate(u1, size=s0.shape[2:], mode="trilinear", align_corners=False), s0], dim=1))

        logits = self.out_head(u0) * self.readout_scale
        if not return_extra:
            return logits
        extra = {
            "walls": self.wall_head(u0) * self.readout_scale,
            "ds1": self.ds_heads["ds1"](u1) * self.readout_scale,
            "ds2": self.ds_heads["ds2"](u2) * self.readout_scale,
            "ds3": self.ds_heads["ds3"](u3) * self.readout_scale,
            "bot": b,
        }
        return logits, extra


def build_affine_grid_res(B, out_shape, device, rng, aug=True):
    """GPU 3D affine grid from STORED (160,192,152) -> arbitrary `out_shape` covering exact MASTER world box!"""
    ox, oy, oz = out_shape
    mx, my, mz = W9.MASTER
    tx, ty, tz = W9.STORED
    thetas, flips = [], []
    for _ in range(B):
        flip = bool(aug and rng.random() < 0.5)
        flips.append(flip)
        if aug:
            yaw = math.radians(float(rng.uniform(-34.0, 34.0)))
            pitch = math.radians(float(rng.uniform(-18.0, 18.0)))
            roll = math.radians(float(rng.uniform(-16.0, 16.0)))
            sc = float(rng.uniform(0.90, 1.12))
            dx = float(rng.uniform(-10.0, 10.0))
            dy = float(rng.uniform(-10.0, 10.0))
            dz = float(rng.uniform(-12.0, 12.0))
        else:
            yaw = pitch = roll = dx = dy = dz = 0.0
            sc = 1.0
        cz, sz_ = math.cos(yaw), math.sin(yaw)
        cx, sx_ = math.cos(pitch), math.sin(pitch)
        cy, sy_ = math.cos(roll), math.sin(roll)
        Rz = np.array([[cz, -sz_, 0], [sz_, cz, 0], [0, 0, 1]], dtype=np.float32)
        Rx = np.array([[1, 0, 0], [0, cx, -sx_], [0, sx_, cx]], dtype=np.float32)
        Ry = np.array([[cy, 0, sy_], [0, 1, 0], [-sy_, 0, cy]], dtype=np.float32)
        R = (Rz @ Ry @ Rx) * sc
        if flip:
            R[:, 0] *= -1.0
        # Always span exact MASTER world box inside STORED regardless of output grid resolution!
        c_src = np.array([W9.MARGIN_LO[0] + mx / 2.0 + dx, W9.MARGIN_LO[1] + my / 2.0 + dy, W9.MARGIN_LO[2] + mz / 2.0 + dz], dtype=np.float32)
        S_in = np.diag([mx / 2.0, my / 2.0, mz / 2.0]).astype(np.float32)
        S_out = np.diag([2.0 / tx, 2.0 / ty, 2.0 / tz]).astype(np.float32)
        A_xyz = S_out @ R @ S_in
        t_xyz = (c_src * np.array([2.0 / tx, 2.0 / ty, 2.0 / tz], dtype=np.float32)) - 1.0
        P = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float32)
        th = np.concatenate([P @ A_xyz @ P, (P @ t_xyz)[:, None]], axis=1)
        thetas.append(th)
    theta = torch.from_numpy(np.stack(thetas, axis=0)).to(device)
    grid = F.affine_grid(theta, (B, 1, ox, oy, oz), align_corners=False)
    return grid, flips


def v10_loss(logits, cls_tgt, walls_tgt, extra, cls_w_t, sample_w, boundary_loss=False):
    """33-class CE (+ optional boundary-weighted focal CE) + Soft Dice + Direct M1/Eloquent Dice + Full-Res Sulcal Walls + 3-level DS."""
    ce_vox = F.cross_entropy(logits, cls_tgt, weight=cls_w_t, reduction="none")
    if boundary_loss:
        # Exact GPU 3x3x3 inter-gyral boundary map: 2.5x weight on sulcal/gyral boundaries + soft focal modulation (1-pt)^0.75!
        c_f = cls_tgt.unsqueeze(1).float()
        is_bnd = (F.max_pool3d(c_f, 3, stride=1, padding=1) != -F.max_pool3d(-c_f, 3, stride=1, padding=1)).squeeze(1).float()
        bnd_w = 1.0 + 1.5 * is_bnd
        with torch.no_grad():
            pt = torch.exp(-F.cross_entropy(logits.float(), cls_tgt, reduction="none")).clamp(1e-4, 1.0)
            foc_w = (1.0 - pt).pow(0.75)
        l_ce = (((ce_vox * bnd_w * foc_w).mean(dim=(1, 2, 3)) / (bnd_w.mean(dim=(1, 2, 3)) + 1e-6)) * sample_w).mean()
    else:
        l_ce = (ce_vox.mean(dim=(1, 2, 3)) * sample_w).mean()

    probs = F.softmax(logits.float(), dim=1)
    tgt_oh = F.one_hot(cls_tgt, N_CLS).permute(0, 4, 1, 2, 3).float()
    inter = (probs[:, 1:] * tgt_oh[:, 1:]).sum(dim=(2, 3, 4))
    denom = probs[:, 1:].sum(dim=(2, 3, 4)) + tgt_oh[:, 1:].sum(dim=(2, 3, 4)) + 1.0
    cw_fg = cls_w_t[1:] / cls_w_t[1:].sum()
    l_dice32 = (((1.0 - (2.0 * inter + 1.0) / denom) * cw_fg[None]).sum(dim=1) * sample_w).mean()

    pml, pmr = probs[:, 1] + probs[:, 3], probs[:, 2] + probs[:, 4]
    tml, tmr = tgt_oh[:, 1] + tgt_oh[:, 3], tgt_oh[:, 2] + tgt_oh[:, 4]
    dl = 1.0 - (2.0 * (pml * tml).sum((1, 2, 3)) + 1.0) / (pml.sum((1, 2, 3)) + tml.sum((1, 2, 3)) + 1.0)
    dr = 1.0 - (2.0 * (pmr * tmr).sum((1, 2, 3)) + 1.0) / (pmr.sum((1, 2, 3)) + tmr.sum((1, 2, 3)) + 1.0)
    l_m1 = (0.5 * (dl + dr) * sample_w).mean()
    loss = 0.65 * l_ce + 0.85 * l_dice32 + 0.90 * l_m1
    if boundary_loss:
        # Direct boundary-zone Dice on eloquent cortex (BA4=1,2, S1=5,6, Broca=13,14, Wernicke=15,16)
        elo_ids = [1, 2, 5, 6, 13, 14, 15, 16]
        ei = (probs[:, elo_ids] * tgt_oh[:, elo_ids]).sum(dim=(2, 3, 4))
        ed = probs[:, elo_ids].sum(dim=(2, 3, 4)) + tgt_oh[:, elo_ids].sum(dim=(2, 3, 4)) + 1.0
        l_elo = ((1.0 - (2.0 * ei + 1.0) / ed).mean(dim=1) * sample_w).mean()
        loss = loss + 0.35 * l_elo

    if "walls" in extra:
        wl = extra["walls"].float()
        pw = torch.tensor([12.0, 12.0], device=wl.device).view(1, 2, 1, 1, 1)
        l_wb = F.binary_cross_entropy_with_logits(wl, walls_tgt, pos_weight=pw)
        wp = torch.sigmoid(wl)
        wi = (wp * walls_tgt).sum((2, 3, 4))
        wd = wp.sum((2, 3, 4)) + walls_tgt.sum((2, 3, 4)) + 1.0
        loss = loss + 0.25 * (l_wb + (1.0 - (2.0 * wi + 1.0) / wd).mean())

    for k, wt in (("ds1", 0.20), ("ds2", 0.12), ("ds3", 0.06)):
        if k in extra:
            dl_ = extra[k]
            dt = F.interpolate(cls_tgt.unsqueeze(1).float(), size=dl_.shape[2:], mode="nearest").squeeze(1).long()
            loss = loss + wt * F.cross_entropy(dl_, dt, weight=cls_w_t)
    return loss


@torch.no_grad()
def evaluate_v10_val(net, val_items, out_shape, dev, flip_idx_gpu, use_tta=True, physics_ch=False):
    """Evaluate on exact canonical MASTER (128x160x96) ground truth so ALL resolutions compare apples-to-apples!"""
    net.eval()
    ox, oy, oz = W9.MARGIN_LO
    sx, sy, sz = W9.MASTER
    stats = defaultdict(list)
    cohort_m1 = defaultdict(list)
    need_resample = (tuple(out_shape) != tuple(W9.MASTER))

    for it in val_items:
        m_master = torch.from_numpy(it["m"][:, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32) / 255.0)[None].to(dev)
        cls_gt = torch.from_numpy(it["cls33"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.int64)).to(dev)
        m_in = F.interpolate(m_master, size=out_shape, mode="trilinear", align_corners=False) if need_resample else m_master
        x = build_input_channels(m_in, physics_ch=physics_ch)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            p1 = F.softmax(net(x, return_extra=False).float(), dim=1)
            if use_tta:
                pf = F.softmax(net(torch.flip(x, dims=[2]), return_extra=False).float(), dim=1)
                pf = torch.flip(pf, dims=[2])[:, flip_idx_gpu]
                probs = 0.5 * (p1 + pf)
            else:
                probs = p1
        if need_resample:
            probs = F.interpolate(probs, size=W9.MASTER, mode="trilinear", align_corners=False)
        probs = probs[0]
        pred = probs.argmax(dim=0)

        for c1, c2, cs1 in ((1, 3, 5), (2, 4, 6)):
            pm = (probs[c1] + probs[c2]) >= 0.5
            gm = (cls_gt == c1) | (cls_gt == c2)
            gs1 = cls_gt == cs1
            d = float((2.0 * (pm & gm).sum() + 1e-6) / (pm.sum() + gm.sum() + 1e-6))
            stats["m1_full"].append(d)
            stats["in_s1"].append(float((pm & gs1).sum() / max(int(pm.sum()), 1)))
            cohort_m1[it["dataset"]].append(d)
            cohort_m1[f"{it['dataset']}_{it['modality']}"].append(d)

        for name, ids in (("ba4_post", (1, 2)), ("s1", (5, 6)), ("broca", (13, 14)), ("wernicke", (15, 16)), ("insula", (19, 20)), ("deepgm", (25, 26)), ("latvent", (27, 28))):
            for cid in ids:
                pm, gm = (pred == cid), (cls_gt == cid)
                if gm.sum() > 20:
                    stats[name].append(float((2.0 * (pm & gm).sum() + 1e-6) / (pm.sum() + gm.sum() + 1e-6)))

        ds = []
        for cid in range(1, N_CLS):
            pm, gm = (pred == cid), (cls_gt == cid)
            if gm.sum() > 20:
                ds.append(float((2.0 * (pm & gm).sum() + 1e-6) / (pm.sum() + gm.sum() + 1e-6)))
        if ds:
            stats["macro32"].append(float(np.mean(ds)))

    out = {k: float(np.mean(v)) for k, v in stats.items() if v}
    out["m1_p10"] = float(np.percentile(stats["m1_full"], 10)) if stats["m1_full"] else 0.0
    out["m1_min"] = float(np.min(stats["m1_full"])) if stats["m1_full"] else 0.0
    out["by_cohort"] = {k: float(np.mean(v)) for k, v in sorted(cohort_m1.items())}
    co_vals = [v for k, v in out["by_cohort"].items() if "_" not in k]
    out["m1_cohort_balanced"] = float(np.mean(co_vals)) if co_vals else out.get("m1_full", 0.0)
    return out


def run_coord_check(args):
    """Quick mathematical muP coordinate check across widths 0.5x -> 3.0x (~500M) + VRAM check!"""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_ch = 5 if args.physics_ch else 3
    print(f"=== muP COORDINATE CHECK ({args.family}, in_ch={in_ch}, opt={args.opt}, lr={args.lr}, mup={args.mup}, grad_ckpt={args.grad_ckpt}) ===", flush=True)
    x = torch.randn(2, in_ch, 64, 80, 48, device=dev)
    y = torch.randint(0, N_CLS, (2, 64, 80, 48), device=dev)
    for wm in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        torch.manual_seed(0)
        net = FrontierUNet3D(family=args.family, in_ch=in_ch, n_cls=N_CLS, width_mult=wm, use_mup=args.mup, qk_norm=args.qk_norm, grad_ckpt=args.grad_ckpt).to(dev)
        opt = OPT10.build_v10_optimizer(net, args.opt, lr=args.lr, weight_decay=args.wd, width_mult=wm, use_mup=args.mup)
        n_p = sum(p.numel() for p in net.parameters())
        with torch.no_grad():
            o0 = net(x).float().clone()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = net(x)
                loss = F.cross_entropy(out, y)
            loss.backward()
            opt.step()
        with torch.no_grad():
            o1 = net(x).float()
            delta_rms = float((o1 - o0).pow(2).mean().sqrt().item())
        print(f"  width={wm:.1f}x params={n_p/1e6:6.2f}M ch={net.ch} | 3-step |Δlogits|_rms={delta_rms:.4f}", flush=True)
        del net, opt
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--real-npz-dir", default="")
    ap.add_argument("--synth-npz-dir", default="")
    ap.add_argument("--pseudo-npz-dir", default="", help="Optional zero-leak pseudo-labeled real CT npz dir (e.g. MBH-Seg 2025)")
    ap.add_argument("--pseudo-frac", type=float, default=0.0, help="Fraction of training epoch drawn from pseudo-labeled real CTs")
    ap.add_argument("--pseudo-weight", type=float, default=0.75, help="Sample quality weight for pseudo-labeled real CTs")
    ap.add_argument("--datasets", default="isles24,sunyatsen,synthrad2023")
    ap.add_argument("--family", choices=("resenc", "resenc_ms", "resenc_deep", "hybrid_attn", "unified_ms_attn", "mednext_full"), default="resenc")
    ap.add_argument("--qk-norm", action="store_true", help="Enable per-head QK LayerNorm inside GlobalMHSA3d for Muon stability")
    ap.add_argument("--physics-ch", action="store_true", help="Use 5-ch multi-window CT physics input (+subdural/CSF +calvarium bone)")
    ap.add_argument("--boundary-loss", action="store_true", help="Enable 3D boundary-weighted focal CE + eloquent cortex Dice loss")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable stage-level activation checkpointing for 350M-500M & native 1mm models")
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--res", default="128,160,96", help="Training/inference grid X,Y,Z (e.g. 128,160,96 or 160,192,128)")
    ap.add_argument("--opt", choices=("adamw", "muon", "normuon", "muon_pe", "soap"), default="adamw")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--mup", action="store_true", default=True)
    ap.add_argument("--no-mup", dest="mup", action="store_false")
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--synth-frac", type=float, default=0.35)
    ap.add_argument("--cohort-balance", action="store_true", help="Equalize real-cohort sampling (ISLES/SunYatSen/SR23)")
    ap.add_argument("--init-ckpt", default="", help="Optional checkpoint to warm-start weights from")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--warmup-epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--coord-check", action="store_true")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    if a.coord_check:
        run_coord_check(a)
        return

    out_shape = tuple(int(v) for v in a.res.split(","))
    ds_list = tuple(d.strip() for d in a.datasets.split(",") if d.strip())
    tr_entries = LG.load_split(a.manifest, datasets=ds_list, splits=("train",), caller="train_v10_frontier")
    va_entries = LG.load_split(a.manifest, datasets=ds_list, splits=("val",), caller="train_v10_frontier")
    LG.assert_disjoint(tr_entries, va_entries)

    tr_real = W9.load_cohort_items(tr_entries, a.real_npz_dir, is_synth=False)
    va_real = W9.load_cohort_items(va_entries, a.real_npz_dir, is_synth=False)
    tr_synth = []
    if a.synth_npz_dir and os.path.isdir(a.synth_npz_dir) and a.synth_frac > 0:
        mri_tr = LG.load_split(a.manifest, datasets=("mindboggle101", "ixi"), splits=("train",), caller="train_v10_synth")
        tr_synth = W9.load_cohort_items(mri_tr, a.synth_npz_dir, is_synth=True)
        # Also include any additional zero-leak screened synthetic CTs (e.g. NKI elderly) in synth_npz_dir!
        seen_ids = set(it.get("scan_id", "") for it in tr_synth)
        for fn in sorted(os.listdir(a.synth_npz_dir)):
            if fn.endswith(".npz") and fn.startswith("nki_elderly"):
                p = os.path.join(a.synth_npz_dir, fn)
                sid = fn[:-4]
                if sid in seen_ids:
                    continue
                d = np.load(p)
                tr_synth.append({
                    "scan_id": sid, "dataset": "nki_elderly_synth", "modality": "ct_synth",
                    "m": d["m"], "cls33": d["cls33"], "walls": d["walls"],
                    "quality": 0.90, "is_synth": True,
                })

    tr_pseudo = []
    if a.pseudo_npz_dir and os.path.isdir(a.pseudo_npz_dir) and a.pseudo_frac > 0:
        for fn in sorted(os.listdir(a.pseudo_npz_dir)):
            if not fn.endswith(".npz"):
                continue
            d = np.load(os.path.join(a.pseudo_npz_dir, fn))
            tr_pseudo.append({
                "scan_id": fn[:-4], "dataset": "mbhseg25_pseudo", "modality": "ct_real",
                "m": d["m"], "cls33": d["cls33"], "walls": d["walls"],
                "quality": float(a.pseudo_weight), "is_synth": False,
            })

    # Group real items by dataset for optional cohort-balanced sampling
    real_by_ds = defaultdict(list)
    for it in tr_real:
        real_by_ds[it["dataset"]].append(it)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    in_ch = 5 if a.physics_ch else 3
    net = FrontierUNet3D(family=a.family, in_ch=in_ch, n_cls=N_CLS, width_mult=a.width, use_mup=a.mup, drop=a.drop, qk_norm=a.qk_norm, grad_ckpt=a.grad_ckpt).to(dev)
    if a.init_ckpt and os.path.isfile(a.init_ckpt):
        ck = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
        net.load_state_dict(ck["state"], strict=False)
        print(f"Warm-started weights from {a.init_ckpt}", flush=True)
    ema = FrontierUNet3D(family=a.family, in_ch=in_ch, n_cls=N_CLS, width_mult=a.width, use_mup=a.mup, drop=0.0, qk_norm=a.qk_norm, grad_ckpt=False).to(dev)
    ema.load_state_dict(net.state_dict())
    n_params = sum(p.numel() for p in net.parameters())

    print(
        f"v11 SINGLE FRONTIER ZERO-LEAK: family={a.family} width={a.width}x ch={net.ch} params={n_params/1e6:.2f}M "
        f"res={out_shape} in_ch={in_ch} bnd={a.boundary_loss} ckpt={a.grad_ckpt} opt={a.opt} lr={a.lr} wd={a.wd} mup={a.mup} qkn={net.qk_norm} bs={a.batch}x{a.grad_accum} "
        f"synth_frac={a.synth_frac} pseudo_frac={a.pseudo_frac} coh_bal={a.cohort_balance} | "
        f"train_real={len(tr_real)} synth={len(tr_synth)} pseudo={len(tr_pseudo)} val={len(va_real)}",
        flush=True,
    )

    opt = OPT10.build_v10_optimizer(net, a.opt, lr=a.lr, weight_decay=a.wd, width_mult=a.width, use_mup=a.mup)
    # Cosine schedule with linear warmup (updates per epoch)
    def lr_lambda(ep_idx):
        if ep_idx < a.warmup_epochs:
            return float(ep_idx + 1) / float(max(a.warmup_epochs, 1))
        prog = float(ep_idx - a.warmup_epochs) / float(max(a.epochs - a.warmup_epochs, 1))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    cls_w_t = torch.tensor(W9.CLASS_WEIGHTS, dtype=torch.float32, device=dev)
    flip_idx_gpu = FLIP_IDX.to(dev)

    os.makedirs(a.out_dir, exist_ok=True)
    best_score = -1.0
    best_mac32 = -1.0
    t0 = time.time()
    n_real_ep = len(tr_real)
    real_frac = max(0.10, 1.0 - (a.synth_frac if tr_synth else 0.0) - (a.pseudo_frac if tr_pseudo else 0.0))
    n_synth_ep = min(len(tr_synth), int(round(n_real_ep * a.synth_frac / real_frac))) if (tr_synth and a.synth_frac > 0) else 0
    n_pseudo_ep = min(len(tr_pseudo), int(round(n_real_ep * a.pseudo_frac / real_frac))) if (tr_pseudo and a.pseudo_frac > 0) else 0

    for ep in range(1, a.epochs + 1):
        net.train()
        if a.cohort_balance and len(real_by_ds) > 1:
            per_ds = max(1, n_real_ep // len(real_by_ds))
            pool = []
            for dsk, lst in sorted(real_by_ds.items()):
                idxs = rng.choice(len(lst), size=per_ds, replace=(per_ds > len(lst)))
                pool.extend(lst[i] for i in idxs)
        else:
            pool = list(tr_real)
        if n_synth_ep > 0:
            s_idxs = rng.choice(len(tr_synth), size=n_synth_ep, replace=False)
            pool.extend(tr_synth[i] for i in s_idxs)
        if n_pseudo_ep > 0:
            p_idxs = rng.choice(len(tr_pseudo), size=n_pseudo_ep, replace=False)
            pool.extend(tr_pseudo[i] for i in p_idxs)
        rng.shuffle(pool)

        tot_loss, n_steps = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step_i, i0 in enumerate(range(0, len(pool) - a.batch + 1, a.batch), start=1):
            batch_items = pool[i0:i0 + a.batch]
            m_raw = torch.from_numpy(np.stack([it["m"] for it in batch_items])).to(dev, non_blocking=True).float() / 255.0
            c_raw = torch.from_numpy(np.stack([it["cls33"] for it in batch_items])).to(dev, non_blocking=True).unsqueeze(1).float()
            w_raw = torch.from_numpy(np.stack([it["walls"] for it in batch_items])).to(dev, non_blocking=True).float() / 255.0
            sw = torch.tensor([it["quality"] for it in batch_items], dtype=torch.float32, device=dev)

            grid, flips = build_affine_grid_res(len(batch_items), out_shape, dev, rng, aug=True)
            m_aug = F.grid_sample(m_raw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            c_aug = F.grid_sample(c_raw, grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(1).long()
            w_aug = F.grid_sample(w_raw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            for bi, fl in enumerate(flips):
                if fl:
                    c_aug[bi] = flip_idx_gpu[c_aug[bi]]
            m_aug = W9.augment_intensity_ct(m_aug, rng, is_synth=any(it["is_synth"] for it in batch_items))
            x = build_input_channels(m_aug, physics_ch=a.physics_ch)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits, extra = net(x, return_extra=True)
                loss = v10_loss(logits, c_aug, w_aug, extra, cls_w_t, sw, boundary_loss=a.boundary_loss) / float(a.grad_accum)
            loss.backward()

            if step_i % a.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                decay = min(0.996, (ep * 20.0) / (ep * 20.0 + 10.0))
                with torch.no_grad():
                    for pe, pn in zip(ema.parameters(), net.parameters()):
                        pe.mul_(decay).add_(pn, alpha=1.0 - decay)
                    for be, bn in zip(ema.buffers(), net.buffers()):
                        be.copy_(bn)
            tot_loss += float(loss.item()) * a.grad_accum
            n_steps += 1
        sched.step()

        if ep % a.eval_every == 0 or ep == a.epochs:
            val_m = evaluate_v10_val(ema, va_real, out_shape, dev, flip_idx_gpu, use_tta=True, physics_ch=a.physics_ch)
            score = val_m["m1_cohort_balanced"]
            co_str = " ".join(f"{k}={v:.4f}" for k, v in val_m["by_cohort"].items() if "_" not in k)
            print(
                f"ep {ep:3d}/{a.epochs} {time.time()-t0:5.0f}s loss={tot_loss/max(n_steps,1):.4f} | "
                f"VAL(TTA) M1={val_m['m1_full']:.4f} (bal={score:.4f} p10={val_m['m1_p10']:.4f}) "
                f"BA4={val_m.get('ba4_post',0):.4f} S1={val_m.get('s1',0):.4f} "
                f"Broca={val_m.get('broca',0):.4f} Wern={val_m.get('wernicke',0):.4f} "
                f"Vent={val_m.get('latvent',0):.4f} Mac32={val_m.get('macro32',0):.4f} | {co_str}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                torch.save({
                    "state": ema.state_dict(),
                    "family": a.family,
                    "in_ch": in_ch,
                    "physics_ch": a.physics_ch,
                    "boundary_loss": a.boundary_loss,
                    "width": a.width,
                    "res": out_shape,
                    "opt": a.opt,
                    "lr": a.lr,
                    "mup": a.mup,
                    "qk_norm": net.qk_norm,
                    "n_params": n_params,
                    "val_tta": val_m,
                    "ep": ep,
                }, os.path.join(a.out_dir, "v10_best.pt"))
                with open(os.path.join(a.out_dir, "val_metrics.json"), "w") as f:
                    json.dump({
                        "best_ep": ep,
                        "best_score": best_score,
                        "family": a.family,
                        "width": a.width,
                        "res": list(out_shape),
                        "opt": a.opt,
                        "lr": a.lr,
                        "batch": a.batch * a.grad_accum,
                        "synth_frac": a.synth_frac,
                        "pseudo_frac": a.pseudo_frac,
                        "cohort_balance": a.cohort_balance,
                        "n_params": n_params,
                        "val": val_m,
                    }, f, indent=2)
            mac32_cur = float(val_m.get("macro32", 0.0))
            if mac32_cur > best_mac32:
                best_mac32 = mac32_cur
                torch.save({
                    "state": ema.state_dict(),
                    "family": a.family,
                    "width": a.width,
                    "res": out_shape,
                    "opt": a.opt,
                    "lr": a.lr,
                    "mup": a.mup,
                    "qk_norm": a.qk_norm,
                    "n_params": n_params,
                    "val_tta": val_m,
                    "ep": ep,
                }, os.path.join(a.out_dir, "v10_best_mac32.pt"))

    # Also log single-view (no-TTA) score of best checkpoint for apples-to-apples comparison!
    best_ck = torch.load(os.path.join(a.out_dir, "v10_best.pt"), map_location=dev, weights_only=False)
    ema.load_state_dict(best_ck["state"])
    val_sv = evaluate_v10_val(ema, va_real, out_shape, dev, flip_idx_gpu, use_tta=False, physics_ch=a.physics_ch)
    print(f"FINAL BEST SINGLE-VIEW: bal={val_sv['m1_cohort_balanced']:.4f} p10={val_sv['m1_p10']:.4f} BA4={val_sv.get('ba4_post',0):.4f} Mac32={val_sv.get('macro32',0):.4f}", flush=True)
    with open(os.path.join(a.out_dir, "val_metrics.json")) as f:
        jm = json.load(f)
    jm["val_single_view"] = val_sv
    with open(os.path.join(a.out_dir, "val_metrics.json"), "w") as f:
        json.dump(jm, f, indent=2)
    print(f"DONE {time.time()-t0:.0f}s | best_val_tta={best_score:.4f} single_view={val_sv['m1_cohort_balanced']:.4f}", flush=True)


if __name__ == "__main__":
    main()
