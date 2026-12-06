#!/usr/bin/env python3
"""Train v8 3D motor-cortex (M1) segmentation networks with 3D Global Self-Attention (MHSA),
large-kernel MedNeXt teachers, 12-channel multi-gyrus + sulcal-wall auxiliary supervision,
8-subject paired NCCT<->CTA consistency (batch=16 on B200), calibrated KL distillation,
and 14-view geometric Multi-View TTA for OOF super-teachers.

Exports backward-compatible `M1U3` v3/v4 op-list files for Rust/WASM (`tools/mma/src/m1.rs`).
New opcode in v4:
  - `mhsa` (code 15): Pre-LayerNorm + 6-feature 3D coord positional projection `[x,y,z,x^2,y^2,z^2]`
                      + Multi-Head Self-Attention + Residual projection (0.018G at 4x5x3, 0.20G at 8x10x6).
  - `dw5`  (code 16): 5x5x5 depthwise conv (pad=2), used in `teacher_mednext_xl` (and optional student).
"""
import argparse
import glob
import json
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MASTER = (128, 160, 96)
MASTER_HALF = (64, 80, 48)
MARGIN_LO = (16, 16, 40)
MARGIN_HI = (16, 16, 16)
STORED = tuple(n + a + b for n, a, b in zip(MASTER, MARGIN_LO, MARGIN_HI))
STORED_HALF = tuple(n // 2 for n in STORED)
N_CLS = 5  # bg, M1 L, M1 R, S1 L, S1 R
AUX8_FLIP = [1, 0, 3, 2, 5, 4, 6, 7]
AUX12_FLIP = [1, 0, 3, 2, 5, 4, 6, 7, 9, 8, 10, 11]
ALWAYS_VAL = {"sub-stroke0188", "sub-stroke0189"}
RES_SLOT = 10
MIR_SLOT = 11

# Superset of v2/v3 opcodes (1..14 identical to train_m1_unet_v7.py & m1.rs)
OPCODES = {
    "conv": 1,
    "dw": 2,
    "pw": 3,
    "pool": 4,
    "save": 5,
    "upcat": 6,
    "add": 7,
    "coord": 8,
    "s2d": 9,
    "d2s": 10,
    "dw2": 11,
    "mirror_cat": 12,
    "se": 13,
    "upcat_tri": 14,
    "mhsa": 15,  # 3D Multi-Head Self-Attention: a=C, b=n_heads, act=0
    "dw5": 16,   # 5x5x5 depthwise conv (pad=2): a=C, b=C, act=act_code
}

ACT_NONE = 0
ACT_RELU = 1
ACT_LRELU = 2  # LeakyReLU(0.1)


def make_act(act_code):
    if act_code == ACT_RELU:
        return nn.ReLU(inplace=True)
    if act_code == ACT_LRELU:
        return nn.LeakyReLU(0.1, inplace=True)
    return nn.Identity()


def apply_act_fn(x, act_code):
    if act_code == ACT_RELU:
        return F.relu(x)
    if act_code == ACT_LRELU:
        return F.leaky_relu(x, negative_slope=0.1)
    return x


def space_to_depth(x):
    b, c, nx, ny, nz = x.shape
    x = x.view(b, c, nx // 2, 2, ny // 2, 2, nz // 2, 2).permute(0, 1, 3, 5, 7, 2, 4, 6)
    return x.reshape(b, c * 8, nx // 2, ny // 2, nz // 2)


def depth_to_space(x):
    b, c8, nx, ny, nz = x.shape
    x = x.view(b, c8 // 8, 2, 2, 2, nx, ny, nz).permute(0, 1, 5, 2, 6, 3, 7, 4)
    return x.reshape(b, c8 // 8, nx * 2, ny * 2, nz * 2)


def coord_channels(x):
    _, _, nx, ny, nz = x.shape
    axes = [((torch.arange(n, device=x.device, dtype=torch.float32) + 0.5) / n * 2.0 - 1.0) for n in (nx, ny, nz)]
    g = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0)
    return g.unsqueeze(0).expand(x.shape[0], -1, -1, -1, -1).to(x.dtype)


def coord6_tokens(nx, ny, nz, device, dtype):
    """Return `[N, 6]` spatial coordinate features `[x, y, z, x^2, y^2, z^2]` in C-order `(X, Y, Z)`."""
    axes = [((torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n * 2.0 - 1.0) for n in (nx, ny, nz)]
    gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
    f = torch.stack([gx, gy, gz, gx * gx, gy * gy, gz * gz], dim=-1).reshape(nx * ny * nz, 6)
    return f.to(dtype)


class SEBlock3d(nn.Module):
    def __init__(self, c, mid, act_code):
        super().__init__()
        self.fc1 = nn.Linear(c, mid, bias=True)
        self.act = make_act(act_code)
        self.fc2 = nn.Linear(mid, c, bias=True)

    def forward(self, x):
        g = x.mean(dim=(2, 3, 4))
        g = torch.sigmoid(self.fc2(self.act(self.fc1(g))))
        return x * g[:, :, None, None, None]


class MHSA3d(nn.Module):
    """3D Global Multi-Head Self-Attention with Pre-LayerNorm, 6-feature 3D pos projection, and residual.

    Exact math mirrored in Rust (`m1.rs::mhsa_apply`):
      pos = pos_proj([x, y, z, x^2, y^2, z^2])        # [N, C]
      h   = LayerNorm(x_tok + pos)                    # eps=1e-5 over C
      Q,K,V = qkv(h)                                  # [B, H, N, D]
      attn  = softmax(Q @ K^T / sqrt(D), dim=-1)
      out   = out_proj(concat_heads(attn @ V))
      y     = x + out
    """
    def __init__(self, c, n_heads=8):
        super().__init__()
        assert c % n_heads == 0, f"c={c} not divisible by n_heads={n_heads}"
        self.c = c
        self.n_heads = n_heads
        self.head_dim = c // n_heads
        self.pos_proj = nn.Linear(6, c, bias=False)
        self.ln = nn.LayerNorm(c, eps=1e-5)
        self.qkv = nn.Linear(c, 3 * c, bias=True)
        self.out_proj = nn.Linear(c, c, bias=True)
        # Small init on output projection so residual block starts gently near identity
        nn.init.normal_(self.pos_proj.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x):
        b, c, nx, ny, nz = x.shape
        n = nx * ny * nz
        # [B, C, N] -> [B, N, C]
        tok = x.reshape(b, c, n).transpose(1, 2)
        pos = self.pos_proj(coord6_tokens(nx, ny, nz, x.device, x.dtype))  # [N, C]
        h = self.ln(tok + pos.unsqueeze(0))
        qkv = self.qkv(h).reshape(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each [B, H, N, D]
        out = F.scaled_dot_product_attention(q, k, v)  # [B, H, N, D]
        out = out.transpose(1, 2).reshape(b, n, c)
        y = tok + self.out_proj(out)
        return y.transpose(1, 2).reshape(b, c, nx, ny, nz)


# --------------------------------------------------------------------------------------
# Architectures
# --------------------------------------------------------------------------------------
def build_ops(arch="v8_hybrid_attn", in_ch=2, act_code=ACT_LRELU, use_mirror=True, use_se=True, use_tri=True, n_cls=N_CLS):
    ops = []
    taps = {}
    up_op = "upcat_tri" if use_tri else "upcat"

    def ds(cin, cout, dilated=False):
        r = (cin == cout)
        if r:
            ops.append(("save", RES_SLOT, 0, 0))
        ops.append(("dw2" if dilated else "dw", cin, cin, act_code))
        ops.append(("pw", cin, cout, act_code))
        if r:
            ops.append(("add", RES_SLOT, 0, 0))

    def inv_ds(c, expand=2, dilated=False, k5=False):
        """ConvNeXt / MedNeXt inverted-bottleneck residual block: dw -> pw(c->c*exp) -> pw(c*exp->c) + res."""
        ops.append(("save", RES_SLOT, 0, 0))
        dw_kind = "dw5" if k5 else ("dw2" if dilated else "dw")
        ops.append((dw_kind, c, c, act_code))
        ops.append(("pw", c, c * expand, act_code))
        ops.append(("pw", c * expand, c, act_code))
        ops.append(("add", RES_SLOT, 0, 0))

    def full_blk(cin, cout):
        r = (cin == cout)
        if r:
            ops.append(("save", RES_SLOT, 0, 0))
        ops.append(("conv", cin, cout, act_code))
        if r:
            ops.append(("add", RES_SLOT, 0, 0))

    def add_se(c):
        if use_se:
            ops.append(("se", c, max(8, c // 4), act_code))

    def add_mirror(c):
        if use_mirror:
            ops.append(("save", MIR_SLOT, 0, 0))
            ops.append(("mirror_cat", 0, 0, 0))
            ops.append(("pw", c * 2, c, act_code))
            ops.append(("add", MIR_SLOT, 0, 0))

    def add_mhsa(c, heads=8):
        ops.append(("mhsa", c, heads, 0))

    # Non-bottlenecked stem width: 2ch -> 16 (or 20), 3ch -> 24, 4ch -> 28
    stem_pw = 16 if in_ch <= 2 else (24 if in_ch == 3 else 28)

    if arch == "v8_hyb":
        # Ultra-fast SGEMM-friendly browser student (~21-24 GMACs, ZERO dw5, NO MHSA):
        # Upgrades v7_hybrid with wider c1=56 + non-bottlenecked 3ch/4ch physics stem + L0 dilated dw2 + 4-level Mirror+SE!
        c0, c1, c2, c3, c4 = 32, 56, 128, 224, 256
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, stem_pw, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", stem_pw + 3, c0, act_code))
        ds(c0, c0, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        ds(c0, c0, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "v8_mednext_fast":
        # Browser-fast (~21 GMACs, NO MHSA!) Pure 5x5x5 Large-Kernel MedNeXt UNet:
        # Wider channels at EVERY level (36, 72, 144, 256, 320) vs v7_hybrid (32, 48, 128, 224, 256),
        # with 5x5x5 continuous large-kernel inverted-bottleneck blocks at L0..L3 + full 3x3x3 at L4!
        c0, c1, c2, c3, c4 = 36, 72, 144, 256, 320
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, stem_pw, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", stem_pw + 3, c0, act_code))
        inv_ds(c0, expand=2, k5=True)
        ds(c0, c0, dilated=True)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        inv_ds(c1, expand=2, k5=True)
        inv_ds(c1, expand=2, k5=True)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        inv_ds(c2, expand=2, k5=True)
        inv_ds(c2, expand=2, k5=True)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        inv_ds(c3, expand=2, k5=True)
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        inv_ds(c3, expand=2, k5=True)
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        inv_ds(c2, expand=2, k5=True)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        inv_ds(c1, expand=2, k5=True)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        inv_ds(c0, expand=2, k5=True)
        ds(c0, c0, dilated=True)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "v8_mednext_hyb":
        # Browser-fast (~21.5 GMACs, NO MHSA!) Hybrid 5x5x5 Large-Kernel MedNeXt + Full-3D ResUNet:
        #   - L0 (64x80x48, c0=32): conv3 + 5x5x5 MedNeXt inv-bottleneck (continuous 11.5mm RF!) + dw2 + SE
        #   - L1 (32x40x24, c1=56): FULL 3x3x3 ResConv + 5x5x5 DW residual (+0.31G for 23mm RF!) + SE
        #   - L2 (16x20x12, c2=128): FULL 3x3x3 ResConv + Bilateral Mirror + SE
        #   - L3 (8x10x6,   c3=224): FULL 3x3x3 ResConv + Bilateral Mirror + SE
        #   - L4 (4x5x3,    c4=256): FULL 3x3x3 ResConv + Bilateral Mirror + SE
        c0, c1, c2, c3, c4 = 32, 56, 128, 224, 256
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, stem_pw, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", stem_pw + 3, c0, act_code))
        inv_ds(c0, expand=2, k5=True)
        ds(c0, c0, dilated=True)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        inv_ds(c1, expand=2, k5=True)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        inv_ds(c1, expand=2, k5=True)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        inv_ds(c0, expand=2, k5=True)
        ds(c0, c0, dilated=True)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "v8_wide_hyb":
        # Browser-fast (~23.8 GMACs, NO MHSA!) Wider Full-3D Hybrid UNet (c1=64, 2 ResBlocks at L2/L3):
        c0, c1, c2, c3, c4 = 32, 64, 128, 224, 256
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, stem_pw, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", stem_pw + 3, c0, act_code))
        ds(c0, c0, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        ds(c0, c0, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "teacher_mednext_v2":
        # Diverse Family B Super-Teacher (NO MHSA!): Pure 5x5x5 Large-Kernel MedNeXt 3x Inverted Bottleneck!
        c0, c1, c2, c3, c4 = 48, 96, 192, 320, 384
        st_w = 24 if in_ch <= 2 else (32 if in_ch == 3 else 36)
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, st_w, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", st_w + 3, c0, act_code))
        inv_ds(c0, expand=3, k5=True)
        inv_ds(c0, expand=3, k5=True)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        inv_ds(c1, expand=3, k5=True)
        inv_ds(c1, expand=3, k5=True)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        inv_ds(c2, expand=3, k5=True)
        inv_ds(c2, expand=3, k5=True)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        inv_ds(c3, expand=2, k5=True)
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        inv_ds(c3, expand=2, k5=True)
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        inv_ds(c2, expand=3, k5=True)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        inv_ds(c1, expand=3, k5=True)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        inv_ds(c0, expand=3, k5=True)
        inv_ds(c0, expand=2, dilated=True)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "teacher_multiscale_xl":
        # Diverse Family C Super-Teacher (NO MHSA!): Multi-Scale Full-3D + Large-Kernel 5x5x5 + Dilated ResUNet!
        # Designed for 4-ch physics input (brain + wide + bone/vessel + sharp GM/WM) with wide stem.
        c0, c1, c2, c3, c4 = 44, 88, 176, 304, 384
        st_w = 24 if in_ch <= 2 else (32 if in_ch == 3 else 36)
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, st_w, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", st_w + 3, c0, act_code))
        full_blk(c0, c0)
        inv_ds(c0, expand=2, k5=True)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        inv_ds(c1, expand=2, k5=True)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        ds(c2, c2, dilated=True)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        full_blk(c4, c4)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        ds(c2, c2, dilated=True)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        inv_ds(c1, expand=2, k5=True)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        full_blk(c0, c0)
        inv_ds(c0, expand=2, k5=True)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "v8_hybrid_attn":
        # Browser-fast (~21.5 GMACs) 4-level Hybrid 3D Transformer-ResUNet:
        #   - L0 (64x80x48, c0=32): conv3 + inv_ds(2x) + dilated dw2 + SE
        #   - L1 (32x40x24, c1=56): FULL 3x3x3 ResConv + SE
        #   - L2 (16x20x12, c2=128): FULL 3x3x3 ResConv + Bilateral Mirror + SE
        #   - L3 (8x10x6,   c3=224): FULL 3x3x3 ResConv + Global 3D MHSA (480 tok!) + Mirror + SE
        #   - L4 (4x5x3,    c4=256): FULL 3x3x3 ResConv + Global 3D MHSA (60 tok!)  + Mirror + SE
        c0, c1, c2, c3, c4 = 32, 56, 128, 224, 256
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, stem_pw, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", stem_pw + 3, c0, act_code))
        inv_ds(c0, expand=2, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        add_mhsa(c3, heads=8)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mhsa(c4, heads=8)
        add_mirror(c4)
        add_se(c4)

        # Decoder 3 (8x10x6)
        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mhsa(c3, heads=8)
        add_mirror(c3)
        add_se(c3)

        # Decoder 2 (16x20x12)
        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        # Decoder 1 (32x40x24)
        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        # Decoder 0 (64x80x48)
        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        inv_ds(c0, expand=2, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "v8_fast_attn":
        # Ultra-lean browser-fast (~17.8 GMACs — faster than v7_hybrid!) with MHSA + L0 inv_ds
        c0, c1, c2, c3, c4 = 32, 48, 128, 224, 256
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, stem_pw, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", stem_pw + 3, c0, act_code))
        inv_ds(c0, expand=2, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        add_mhsa(c3, heads=8)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mhsa(c4, heads=8)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mhsa(c3, heads=8)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        inv_ds(c0, expand=2, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "teacher_attn_xl":
        # Diverse Family B Super-Teacher (~82 GMACs): Full-3D ResUNet + Deep 3D MHSA Transformer at L3 & L4!
        c0, c1, c2, c3, c4 = 44, 88, 176, 304, 384
        st_w = 24 if in_ch <= 2 else 32
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, st_w, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", st_w + 3, c0, act_code))
        full_blk(c0, c0)
        full_blk(c0, c0)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        full_blk(c1, c1)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        add_mhsa(c3, heads=8)
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        add_mhsa(c4, heads=8)
        full_blk(c4, c4)
        add_mhsa(c4, heads=8)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mhsa(c3, heads=8)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        full_blk(c0, c0)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "teacher_mednext_xl":
        # Diverse Family C Super-Teacher (~55 GMACs): 5x5x5 Large-Kernel MedNeXt Inverted Bottleneck + MHSA!
        c0, c1, c2, c3, c4 = 48, 96, 192, 320, 384
        st_w = 24 if in_ch <= 2 else 32
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, st_w, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", st_w + 3, c0, act_code))
        inv_ds(c0, expand=3, k5=True)
        inv_ds(c0, expand=3, k5=True)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        inv_ds(c1, expand=3, k5=True)
        inv_ds(c1, expand=3, k5=True)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        inv_ds(c2, expand=3, k5=True)
        inv_ds(c2, expand=3, k5=True)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        inv_ds(c3, expand=2, k5=True)
        add_mhsa(c3, heads=8)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mhsa(c4, heads=8)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        inv_ds(c3, expand=2, k5=True)
        add_mhsa(c3, heads=8)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        inv_ds(c2, expand=3, k5=True)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        inv_ds(c1, expand=3, k5=True)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        inv_ds(c0, expand=3, k5=True)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "teacher_xxl":
        # Exact v7 teacher_xxl (102.9G) for completing folds 1..4 cleanly!
        c0, c1, c2, c3, c4 = 48, 96, 192, 320, 384
        st_w = 24 if in_ch <= 2 else 32
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, st_w, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", st_w + 3, c0, act_code))
        full_blk(c0, c0)
        full_blk(c0, c0)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        full_blk(c1, c1)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        full_blk(c0, c0)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    raise ValueError(f"Unknown arch: {arch}")


class M1NetV8(nn.Module):
    def __init__(self, ops, taps=None, drop_p=0.0, use_ds=True, n_aux=12):
        super().__init__()
        self.ops = list(ops)
        self.taps = dict(taps or {})
        self.drop_p = float(drop_p)
        layers = []
        depth = 0
        self.op_depth = []
        for i, (kind, a, b, act_code) in enumerate(self.ops):
            if kind == "pool":
                depth += 1
            elif kind in ("upcat", "upcat_tri"):
                depth = max(0, depth - 1)
            self.op_depth.append(depth)
            last = (i == len(self.ops) - 2)
            if kind == "conv":
                layers.append(nn.Sequential(nn.Conv3d(a, b, 3, padding=1, bias=False), nn.BatchNorm3d(b), make_act(act_code)))
            elif kind == "dw":
                layers.append(nn.Sequential(nn.Conv3d(a, a, 3, padding=1, groups=a, bias=False), nn.BatchNorm3d(a), make_act(act_code)))
            elif kind == "dw2":
                layers.append(nn.Sequential(nn.Conv3d(a, a, 3, padding=2, dilation=2, groups=a, bias=False), nn.BatchNorm3d(a), make_act(act_code)))
            elif kind == "dw5":
                layers.append(nn.Sequential(nn.Conv3d(a, a, 5, padding=2, groups=a, bias=False), nn.BatchNorm3d(a), make_act(act_code)))
            elif kind == "pw" and last:
                layers.append(nn.Conv3d(a, b, 1, bias=True))
            elif kind == "pw":
                layers.append(nn.Sequential(nn.Conv3d(a, b, 1, bias=False), nn.BatchNorm3d(b), make_act(act_code)))
            elif kind == "se":
                layers.append(SEBlock3d(a, b, act_code))
            elif kind == "mhsa":
                layers.append(MHSA3d(a, b))
            else:
                layers.append(nn.Identity())
        self.layers = nn.ModuleList(layers)
        self.drop3d = nn.Dropout3d(p=self.drop_p) if self.drop_p > 0 else None

        self.ds16_head = nn.Conv3d(self.taps["ds16"][1], N_CLS, 1) if (use_ds and "ds16" in self.taps) else None
        self.ds32_head = nn.Conv3d(self.taps["ds32"][1], N_CLS, 1) if (use_ds and "ds32" in self.taps) else None
        self.aux64_head = nn.Conv3d(self.taps["aux64"][1], n_aux, 1) if (n_aux > 0 and "aux64" in self.taps) else None

    def forward(self, x, return_aux=False):
        slots = {}
        extra = {}
        tap_idx = {v[0]: k for k, v in self.taps.items()}
        for i, ((kind, a, _b, act_code), layer) in enumerate(zip(self.ops, self.layers)):
            if kind in ("conv", "dw", "dw2", "dw5", "pw", "se", "mhsa"):
                x = layer(x)
                if self.training and self.drop3d is not None and kind in ("conv", "pw") and self.op_depth[i] >= 3 and i < len(self.ops) - 2:
                    x = self.drop3d(x)
            elif kind == "s2d":
                x = space_to_depth(x)
            elif kind == "d2s":
                x = depth_to_space(x)
            elif kind == "coord":
                x = torch.cat([x, coord_channels(x)], dim=1)
            elif kind == "pool":
                x = F.max_pool3d(x, 2)
            elif kind == "save":
                slots[a] = x
            elif kind == "add":
                x = x + slots.pop(a)
                if act_code > 0:
                    x = apply_act_fn(x, act_code)
            elif kind == "upcat":
                x = torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), slots.pop(a)], dim=1)
            elif kind == "upcat_tri":
                x = torch.cat([F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False), slots.pop(a)], dim=1)
            elif kind == "mirror_cat":
                x = torch.cat([x, x.flip(2)], dim=1)

            if return_aux and i in tap_idx:
                tag = tap_idx[i]
                if tag == "ds16" and self.ds16_head is not None:
                    extra["ds16"] = self.ds16_head(x)
                elif tag == "ds32" and self.ds32_head is not None:
                    extra["ds32"] = self.ds32_head(x)
                elif tag == "aux64" and self.aux64_head is not None:
                    extra["aux64"] = self.aux64_head(x)

        if return_aux:
            return x, extra
        return x


def fold(layer):
    if isinstance(layer, nn.Conv3d):
        return layer.weight.detach().float().cpu().numpy(), layer.bias.detach().float().cpu().numpy()
    conv, bn = layer[0], layer[1]
    w = conv.weight.detach().float()
    scale = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + bn.eps)
    b = bn.bias.detach().float() - bn.running_mean.detach().float() * scale
    return (w * scale.view(-1, 1, 1, 1, 1)).cpu().numpy(), b.cpu().numpy()


def export_m1bin(model: M1NetV8, out_path: str, in_ch: int, gm_ch: bool = False, n_cls: int = N_CLS, dims=MASTER):
    """Write M1U3 v3 (when no v4 ops/gm_ch) or v4 (with `mhsa`/`dw5` or `gm_ch` flag encoded in `in_ch` bit)."""
    model.eval()
    has_v4_ops = any(k in ("mhsa", "dw5") for k, _, _, _ in model.ops)
    ver = 4 if (has_v4_ops or gm_ch or n_cls != N_CLS or tuple(dims) != MASTER) else 3
    # In v4, encode `in_ch` cleanly (and if `gm_ch`, add a flags u32 right after in_ch: bit0 = gm_ch)
    n_params = 0
    with open(out_path, "wb") as fp:
        fp.write(b"M1U3")
        if ver == 3:
            fp.write(struct.pack("<7I", 3, dims[0], dims[1], dims[2], n_cls, len(model.ops), in_ch))
        else:
            flags = 1 if gm_ch else 0
            fp.write(struct.pack("<8I", 4, dims[0], dims[1], dims[2], n_cls, len(model.ops), in_ch, flags))
        for (kind, a, b, act_code), layer in zip(model.ops, model.layers):
            fp.write(struct.pack("<4I", OPCODES[kind], a, b, act_code))
            if kind in ("conv", "dw", "dw2", "dw5", "pw"):
                for t in fold(layer):
                    flat = np.ascontiguousarray(t, dtype=np.float16).ravel()
                    n_params += flat.size
                    fp.write(struct.pack("<I", flat.size))
                    fp.write(flat.tobytes())
            elif kind == "se":
                for t in (
                    layer.fc1.weight.detach().float().cpu().numpy(),
                    layer.fc1.bias.detach().float().cpu().numpy(),
                    layer.fc2.weight.detach().float().cpu().numpy(),
                    layer.fc2.bias.detach().float().cpu().numpy(),
                ):
                    flat = np.ascontiguousarray(t, dtype=np.float16).ravel()
                    n_params += flat.size
                    fp.write(struct.pack("<I", flat.size))
                    fp.write(flat.tobytes())
            elif kind == "mhsa":
                for t in (
                    layer.pos_proj.weight.detach().float().cpu().numpy(),
                    layer.ln.weight.detach().float().cpu().numpy(),
                    layer.ln.bias.detach().float().cpu().numpy(),
                    layer.qkv.weight.detach().float().cpu().numpy(),
                    layer.qkv.bias.detach().float().cpu().numpy(),
                    layer.out_proj.weight.detach().float().cpu().numpy(),
                    layer.out_proj.bias.detach().float().cpu().numpy(),
                ):
                    flat = np.ascontiguousarray(t, dtype=np.float16).ravel()
                    n_params += flat.size
                    fp.write(struct.pack("<I", flat.size))
                    fp.write(flat.tobytes())
    return n_params, os.path.getsize(out_path), ver


def count_macs(ops):
    vox = MASTER[0] * MASTER[1] * MASTER[2]
    macs = 0
    for kind, a, b, _ in ops:
        if kind == "s2d":
            vox //= 8
        elif kind == "d2s":
            vox *= 8
        elif kind == "pool":
            vox //= 8
        elif kind in ("upcat", "upcat_tri"):
            vox *= 8
        elif kind == "conv":
            macs += vox * a * b * 27
        elif kind in ("dw", "dw2"):
            macs += vox * a * 27
        elif kind == "dw5":
            macs += vox * a * 125
        elif kind == "pw":
            macs += vox * a * b
        elif kind == "se":
            macs += 2 * a * b + vox * a
        elif kind == "mhsa":
            # qkv (3*N*C^2) + attn (2*N^2*C) + out (N*C^2) + pos (6*N*C)
            macs += 4 * vox * a * a + 2 * vox * vox * a + 6 * vox * a
    return macs


# --------------------------------------------------------------------------------------
# Dataset, On-the-Fly GM/WM Channel, Paired World-Space Aug, 14-View Geometric TTA
# --------------------------------------------------------------------------------------
MIN_M1_IN_BOX = 0.5


def append_gm_channel(x):
    """Append sharp `[10, 50] HU` GM/WM/sulcal-CSF contrast window derived directly from `x[:, 0]` (`[0, 80] HU`)."""
    gm = ((x[:, 0:1] * 80.0 - 10.0) / 40.0).clamp(0.0, 1.0)
    return torch.cat([x, gm], dim=1)


def usable_paths(data_dir):
    paths = sorted(glob.glob(os.path.join(data_dir, "sub-stroke*.npz")))
    man = os.path.join(data_dir, "manifest.json")
    if not os.path.exists(man):
        return paths
    frac = {}
    for r in json.load(open(man)):
        for mod, info in r.get("scans", {}).items():
            if "m1_in_box" in info:
                frac[f"{r['sub']}_{mod}"] = min(info["m1_in_box"])
    return [p for p in paths if frac.get(os.path.basename(p)[:-4], 1.0) >= MIN_M1_IN_BOX]


def load_split(data_dir, seed, n_val_other=18, fold=None, n_folds=5, exclude_fold=None):
    paths = usable_paths(data_dir)
    subs = sorted({os.path.basename(p).split("_")[0] for p in paths})
    rng = np.random.RandomState(seed)
    if fold is not None:
        order = list(subs)
        rng.shuffle(order)
        val_subs = set(order[fold::n_folds])
        if exclude_fold is not None:
            drop = set(order[exclude_fold::n_folds])
            paths = [p for p in paths if os.path.basename(p).split("_")[0] not in drop]
    else:
        others = [s for s in subs if s not in ALWAYS_VAL]
        rng.shuffle(others)
        val_subs = set(ALWAYS_VAL) | set(others[:n_val_other])
    tr = [p for p in paths if os.path.basename(p).split("_")[0] not in val_subs]
    va = [p for p in paths if os.path.basename(p).split("_")[0] in val_subs]
    return tr, va, sorted(val_subs)


def load_to_device(paths, device, raw_ch=2, aux_dir=None, load_aux=True, soft_dir=None, soft_w=0.5, kd_dir=None):
    """Load volumes onto GPU as uint8. Optionally loads separate teacher probs `kd_p` (for KL distillation)
    and/or blends `soft_dir` into `y`, and loads 12-ch aux from `aux_dir` if provided."""
    n = len(paths)
    m = torch.empty((n, raw_ch) + STORED, dtype=torch.uint8, device=device)
    y = torch.empty((n, 4) + STORED, dtype=torch.uint8, device=device)
    lo_w = torch.empty((n, 3), dtype=torch.float32, device=device)
    hi_w = torch.empty((n, 3), dtype=torch.float32, device=device)
    aux = None
    kd_p = None
    n_soft = 0
    n_kd = 0
    (x0, y0, z0), (nx, ny, nz) = MARGIN_LO, MASTER
    for i, p in enumerate(paths):
        bn = os.path.basename(p)
        d = np.load(p)
        mi = d["m"][:raw_ch]
        yi = d["y"]
        if soft_dir:
            sp_ = os.path.join(soft_dir, bn)
            if os.path.exists(sp_):
                box = yi[:, x0:x0 + nx, y0:y0 + ny, z0:z0 + nz].astype(np.float32)
                box = (1.0 - soft_w) * box + soft_w * np.load(sp_)["p"].astype(np.float32)
                yi = yi.copy()
                yi[:, x0:x0 + nx, y0:y0 + ny, z0:z0 + nz] = np.round(box).astype(np.uint8)
                n_soft += 1
        if kd_dir:
            kp_ = os.path.join(kd_dir, bn)
            if kd_p is None:
                kd_p = torch.zeros((n, 4) + STORED, dtype=torch.uint8, device=device)
            if os.path.exists(kp_):
                # Fill stored volume with y in margin, exact OOF teacher prob in MASTER box
                kt = d["y"].copy()
                kt[:, x0:x0 + nx, y0:y0 + ny, z0:z0 + nz] = np.load(kp_)["p"]
                kd_p[i] = torch.from_numpy(kt).to(device)
                n_kd += 1
            else:
                kd_p[i] = torch.from_numpy(d["y"]).to(device)
        m[i] = torch.from_numpy(mi).to(device)
        y[i] = torch.from_numpy(yi).to(device)
        lo_w[i] = torch.from_numpy(d["lo_w"].astype(np.float32)).to(device)
        hi_w[i] = torch.from_numpy(d["hi_w"].astype(np.float32)).to(device)
        if load_aux:
            aux_arr = None
            if aux_dir and os.path.exists(os.path.join(aux_dir, bn)):
                aux_arr = np.load(os.path.join(aux_dir, bn))["aux"]
            elif "aux" in d:
                aux_arr = d["aux"]
            if aux_arr is not None:
                if aux is None:
                    aux = torch.empty((n, aux_arr.shape[0]) + STORED_HALF, dtype=torch.uint8, device=device)
                aux[i] = torch.from_numpy(aux_arr).to(device)
    if soft_dir:
        print(f"soft targets blended for {n_soft}/{n} volumes (w={soft_w})", flush=True)
    if kd_dir:
        print(f"KL distillation teacher loaded for {n_kd}/{n} volumes", flush=True)
    return m, y, aux, kd_p, lo_w, hi_w


def build_subject_pairs(paths):
    by_sub = {}
    for i, p in enumerate(paths):
        sub, mod = os.path.basename(p)[:-4].split("_", 1)
        by_sub.setdefault(sub, {})[mod] = i
    pairs = []
    for sub in sorted(by_sub):
        d = by_sub[sub]
        if "ncct" in d and "cta" in d:
            pairs.append((d["ncct"], d["cta"]))
        else:
            idx = next(iter(d.values()))
            pairs.append((idx, idx))
    return pairs


def center_crop(t):
    (x0, y0, z0), (nx, ny, nz) = MARGIN_LO, MASTER
    return t[..., x0:x0 + nx, y0:y0 + ny, z0:z0 + nz]


def gauss1d(sigma, device):
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), r


def blur_axis(x, sigma, axis):
    k, r = gauss1d(sigma, x.device)
    b, c = x.shape[:2]
    shape = [1, 1, 1, 1, 1]
    shape[2 + axis] = k.numel()
    pad = [0, 0, 0, 0, 0, 0]
    pad[2 * (2 - axis)] = r
    pad[2 * (2 - axis) + 1] = r
    xx = F.pad(x.reshape(b * c, 1, *x.shape[2:]), pad, mode="replicate")
    return F.conv3d(xx, k.view(shape)).reshape(x.shape)


def rot_mats(rx, ry, rz):
    zeros, ones = torch.zeros_like(rx), torch.ones_like(rx)

    def mat(rows):
        return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)

    Rx = mat([[ones, zeros, zeros], [zeros, rx.cos(), -rx.sin()], [zeros, rx.sin(), rx.cos()]])
    Ry = mat([[ry.cos(), zeros, ry.sin()], [zeros, ones, zeros], [-ry.sin(), zeros, ry.cos()]])
    Rz = mat([[rz.cos(), -rz.sin(), zeros], [rz.sin(), rz.cos(), zeros], [zeros, zeros, ones]])
    return Rz @ Ry @ Rx


ELASTIC_GRID = (6, 7, 5)


def make_grid(h_src, h_ref, mid_delta, A, t_mm, cp_mm, out_shape):
    dev, bsz = h_src.device, h_src.shape[0]
    f = torch.tensor([MASTER[a] / STORED[a] for a in range(3)], device=dev)
    c = torch.tensor([(2.0 * MARGIN_LO[a] + MASTER[a]) / STORED[a] - 1.0 for a in range(3)], device=dev)
    A3 = (f[None, :, None] / h_src[:, :, None]) * A * h_ref[:, None, :]
    t3 = c[None, :] + f[None, :] * (t_mm + mid_delta) / h_src
    theta = torch.zeros(bsz, 3, 4, device=dev)
    theta[:, :, :3] = A3.flip(1).flip(2)
    theta[:, :, 3] = t3.flip(1)
    grid = F.affine_grid(theta, (bsz, 1) + out_shape, align_corners=False)
    if cp_mm is not None:
        d = F.interpolate(cp_mm, size=out_shape, mode="trilinear", align_corners=True)
        d = d * (f[None, :] / h_src).view(bsz, 3, 1, 1, 1)
        grid = grid + d.permute(0, 2, 3, 4, 1).flip(-1)
    return grid


def make_master_inv_grid(h, A):
    """Exact inverse affine grid mapping `MASTER -> MASTER` to undo `make_grid(h, h, 0, A, 0, None, MASTER)`."""
    dev, bsz = h.device, h.shape[0]
    Ainv = torch.linalg.inv(A)
    A3 = (1.0 / h[:, :, None]) * Ainv * h[:, None, :]
    theta = torch.zeros(bsz, 3, 4, device=dev)
    theta[:, :, :3] = A3.flip(1).flip(2)
    return F.affine_grid(theta, (bsz, 1) + MASTER, align_corners=False)


def intensity_augment(x, h_ref, cut, cta_vessel_aug=True):
    dev = x.device
    bsz, raw_ch = x.shape[0], x.shape[1]

    def U(lo, hi, n=bsz):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    if torch.rand(()) < 0.30:
        x = blur_axis(x, float(U(0.5, 2.0, 1)), 2)
    if torch.rand(()) < 0.30:
        s = float(U(0.4, 1.0, 1))
        x = blur_axis(blur_axis(x, s, 0), s, 1)

    hu0 = x[:, 0] * 80.0
    sat = hu0 >= 79.5
    shift = U(-6.5, 6.5).view(-1, 1, 1, 1)
    scale = U(0.88, 1.12).view(-1, 1, 1, 1)
    sigma = (22.0 * torch.rand(bsz, device=dev) ** 2).view(-1, 1, 1, 1)
    noise = torch.randn_like(hu0) * sigma
    if torch.rand(()) < 0.5:
        noise = blur_axis(blur_axis(noise.unsqueeze(1), 0.7, 0), 0.7, 1).squeeze(1) * 2.0

    # Random parenchymal contrast boost (simulates CTA cortical perfusion variability on wide ch1)
    cta_boost = ((torch.rand(bsz, device=dev) < 0.25).float() * U(8.0, 32.0)).view(-1, 1, 1, 1)

    axes = [((torch.arange(n, device=dev, dtype=torch.float32) + 0.5) / n * 2.0 - 1.0) for n in MASTER]
    les = torch.zeros_like(hu0)
    chronic = torch.zeros_like(hu0)
    bright = torch.zeros_like(hu0)
    for i in range(bsz):
        if torch.rand(()) < 0.35:
            c = U(-0.75, 0.75, 3)
            rad = U(8, 36, 3) / h_ref[i]
            d2 = ((axes[0][:, None, None] - c[0]) / rad[0]) ** 2 + ((axes[1][None, :, None] - c[1]) / rad[1]) ** 2 \
                + ((axes[2][None, None, :] - c[2]) / rad[2]) ** 2
            w = torch.sigmoid((1.0 - d2.sqrt()) * 6.0)
            if torch.rand(()) < 0.30:
                chronic[i] = w
            else:
                les[i] = w * float(U(4, 16, 1))
        if cta_vessel_aug and torch.rand(()) < 0.30:
            for _ in range(int(torch.randint(1, 5, (1,)).item())):
                c = U(-0.75, 0.75, 3)
                radii = torch.tensor([float(U(1.5, 4.0, 1)), float(U(1.5, 4.0, 1)), float(U(10.0, 30.0, 1))], device=dev)
                radii = radii[torch.randperm(3, device=dev)] / h_ref[i]
                d2 = ((axes[0][:, None, None] - c[0]) / radii[0]) ** 2 + ((axes[1][None, :, None] - c[1]) / radii[1]) ** 2 \
                    + ((axes[2][None, None, :] - c[2]) / radii[2]) ** 2
                w = torch.sigmoid((1.0 - d2.sqrt()) * 5.0)
                bright[i] = bright[i] + w * float(U(40.0, 200.0, 1))

    tissue = ((hu0 > 14.0) & (hu0 < 66.0)).float()
    intracranial = (x[:, 1] < 0.92).float()
    bright_eff = bright * intracranial
    # Subtle gamma on GM-WM contrast
    hu0n = (hu0 - 33.0) * scale + 33.0 + shift - les * tissue + bright_eff
    hu0n = hu0n * (1.0 - chronic * tissue) + (8.0 + shift) * chronic * tissue
    hu0n = torch.where(sat, hu0, hu0n + noise).clamp(0.0, 80.0)
    d_hu = shift + cta_boost * tissue - les * tissue - chronic * tissue * 25.0 + bright_eff + noise
    x1 = (x[:, 1] + d_hu / 300.0).clamp(0.0, 1.0)
    chans = [hu0n / 80.0, x1]
    if raw_ch >= 3:
        bone_scale = U(0.95, 1.05).view(-1, 1, 1, 1)
        x2 = (x[:, 2] * bone_scale + (bright_eff + 0.5 * noise) / 1100.0).clamp(0.0, 1.0)
        chans.append(x2)
    x = torch.stack(chans, dim=1)
    for i in torch.nonzero(cut).flatten().tolist():
        n_pad = int(round(6.0 / (float(2.0 * h_ref[i, 2]) / MASTER[2])))
        x[i, :, :, :, MASTER[2] - n_pad:] = 0.0
    return x


def _aux_flip_perm(aux):
    return AUX12_FLIP if aux.shape[1] == 12 else AUX8_FLIP


def augment_paired(m_u8, y_u8, aux_u8, kd_u8, lo_w, hi_w, idx_a, idx_b, aug=1.0,
                   rot_deg=(22.0, 22.0, 36.0), elastic_mm=3.5, mix_prob=0.25, cta_vessel_aug=True, gm_ch=False, dev=None):
    dev = dev or lo_w.device
    P = idx_a.numel()
    swap = torch.rand(P, device=dev) < 0.5
    ref_idx = torch.where(swap, idx_b, idx_a)
    oth_idx = torch.where(swap, idx_a, idx_b)

    r_src = ref_idx.cpu() if m_u8.device.type == "cpu" else ref_idx
    o_src = oth_idx.cpu() if m_u8.device.type == "cpu" else oth_idx
    ma = m_u8[r_src].to(dev, non_blocking=True).float() / 255.0
    mb = m_u8[o_src].to(dev, non_blocking=True).float() / 255.0
    y = y_u8[r_src].to(dev, non_blocking=True).float() / 255.0
    aux = aux_u8[r_src].to(dev, non_blocking=True).float() / 255.0 if aux_u8 is not None else None
    kd_a = kd_u8[r_src].to(dev, non_blocking=True).float() / 255.0 if kd_u8 is not None else None
    kd_b = kd_u8[o_src].to(dev, non_blocking=True).float() / 255.0 if kd_u8 is not None else None

    lo_a, hi_a = lo_w[ref_idx], hi_w[ref_idx]
    lo_b, hi_b = lo_w[oth_idx], hi_w[oth_idx]
    h_a, h_b = 0.5 * (hi_a - lo_a), 0.5 * (hi_b - lo_b)
    mid_delta = 0.5 * (lo_a + hi_a) - 0.5 * (lo_b + hi_b)

    flip = torch.rand(P, device=dev) < 0.5
    if flip.any():
        ma[flip] = ma[flip].flip(2)
        mb[flip] = mb[flip].flip(2)
        y[flip] = y[flip].flip(2)[:, [1, 0, 3, 2]]
        if aux is not None:
            aux[flip] = aux[flip].flip(2)[:, _aux_flip_perm(aux)]
        if kd_a is not None:
            kd_a[flip] = kd_a[flip].flip(2)[:, [1, 0, 3, 2]]
            kd_b[flip] = kd_b[flip].flip(2)[:, [1, 0, 3, 2]]
        mid_delta = mid_delta.clone()
        mid_delta[flip, 0] = -mid_delta[flip, 0]

    def U(lo, hi, n=P):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    keep = (torch.rand(P, device=dev) < 0.12).float()
    amp = (1.0 - keep) * aug
    rx = torch.deg2rad(U(-rot_deg[0], rot_deg[0])) * amp
    ry = torch.deg2rad(U(-rot_deg[1], rot_deg[1])) * amp
    rz = torch.deg2rad(U(-rot_deg[2], rot_deg[2])) * amp
    iso = torch.exp(U(-0.10, 0.10) * amp)
    sc = torch.exp(torch.stack([U(-0.04, 0.04), U(-0.04, 0.04), U(-0.04, 0.04)], dim=-1) * amp[:, None]) * iso[:, None]
    A = rot_mats(rx, ry, rz) @ torch.diag_embed(sc)
    t_mm = torch.stack([U(-6, 6), U(-8, 8), U(-8, 8)], dim=-1) * amp[:, None]
    cut = (torch.rand(P, device=dev) < 0.12) & (amp > 0)
    t_mm[:, 2] -= cut.float() * U(8, 45)

    cp_mm = None
    if elastic_mm > 0 and aug > 0:
        sig = U(0, elastic_mm) * amp * (torch.rand(P, device=dev) < 0.7).float()
        cp_mm = torch.randn(P, 3, *ELASTIC_GRID, device=dev).clamp(-2.5, 2.5) * sig.view(-1, 1, 1, 1, 1)

    grid_a = make_grid(h_a, h_a, torch.zeros_like(mid_delta), A, t_mm, cp_mm, MASTER)
    grid_b = make_grid(h_b, h_a, mid_delta, A, t_mm, cp_mm, MASTER)

    xa = F.grid_sample(ma, grid_a, mode="bilinear", padding_mode="border", align_corners=False)
    xb = F.grid_sample(mb, grid_b, mode="bilinear", padding_mode="border", align_corners=False)
    y = F.grid_sample(y, grid_a, mode="bilinear", padding_mode="zeros", align_corners=False)
    if aux is not None:
        grid_aux = make_grid(h_a, h_a, torch.zeros_like(mid_delta), A, t_mm, cp_mm, MASTER_HALF)
        aux = F.grid_sample(aux, grid_aux, mode="bilinear", padding_mode="zeros", align_corners=False)
    kd_out = None
    if kd_a is not None:
        ka = F.grid_sample(kd_a, grid_a, mode="bilinear", padding_mode="zeros", align_corners=False)
        kb = F.grid_sample(kd_b, grid_b, mode="bilinear", padding_mode="zeros", align_corners=False)
        kd_out = (ka, kb)

    for i in torch.nonzero(cut).flatten().tolist():
        n_pad = int(round(6.0 / (float(2.0 * h_a[i, 2]) / MASTER[2])))
        y[i, :, :, :, MASTER[2] - n_pad:] = 0.0
        if aux is not None:
            aux[i, :, :, :, MASTER_HALF[2] - max(1, n_pad // 2):] = 0.0
        if kd_out is not None:
            kd_out[0][i, :, :, :, MASTER[2] - n_pad:] = 0.0
            kd_out[1][i, :, :, :, MASTER[2] - n_pad:] = 0.0

    if mix_prob > 0 and aug > 0:
        do_mix = torch.rand(P, device=dev) < mix_prob
        if do_mix.any():
            alpha = torch.rand(P, 1, 1, 1, 1, device=dev)
            xb = torch.where(do_mix.view(P, 1, 1, 1, 1), alpha * xa + (1.0 - alpha) * xb, xb)

    if aug > 0:
        xa = intensity_augment(xa, h_a, cut, cta_vessel_aug=cta_vessel_aug)
        xb = intensity_augment(xb, h_a, cut, cta_vessel_aug=cta_vessel_aug)
    if gm_ch:
        xa = append_gm_channel(xa)
        xb = append_gm_channel(xb)
    return xa, xb, y, aux, kd_out


def augment_single(m_u8, y_u8, aux_u8, kd_u8, lo_w, hi_w, idx, aug=1.0,
                   rot_deg=(22.0, 22.0, 36.0), elastic_mm=3.5, cta_vessel_aug=True, gm_ch=False, dev=None):
    dev = dev or lo_w.device
    bsz = idx.numel()
    i_src = idx.cpu() if m_u8.device.type == "cpu" else idx
    m = m_u8[i_src].to(dev, non_blocking=True).float() / 255.0
    y = y_u8[i_src].to(dev, non_blocking=True).float() / 255.0
    aux = aux_u8[i_src].to(dev, non_blocking=True).float() / 255.0 if aux_u8 is not None else None
    kd = kd_u8[i_src].to(dev, non_blocking=True).float() / 255.0 if kd_u8 is not None else None
    h = 0.5 * (hi_w[idx] - lo_w[idx])

    flip = torch.rand(bsz, device=dev) < 0.5
    if flip.any():
        m[flip] = m[flip].flip(2)
        y[flip] = y[flip].flip(2)[:, [1, 0, 3, 2]]
        if aux is not None:
            aux[flip] = aux[flip].flip(2)[:, _aux_flip_perm(aux)]
        if kd is not None:
            kd[flip] = kd[flip].flip(2)[:, [1, 0, 3, 2]]

    def U(lo, hi, n=bsz):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    keep = (torch.rand(bsz, device=dev) < 0.12).float()
    amp = (1.0 - keep) * aug
    rx = torch.deg2rad(U(-rot_deg[0], rot_deg[0])) * amp
    ry = torch.deg2rad(U(-rot_deg[1], rot_deg[1])) * amp
    rz = torch.deg2rad(U(-rot_deg[2], rot_deg[2])) * amp
    iso = torch.exp(U(-0.10, 0.10) * amp)
    sc = torch.exp(torch.stack([U(-0.04, 0.04), U(-0.04, 0.04), U(-0.04, 0.04)], dim=-1) * amp[:, None]) * iso[:, None]
    A = rot_mats(rx, ry, rz) @ torch.diag_embed(sc)
    t_mm = torch.stack([U(-6, 6), U(-8, 8), U(-8, 8)], dim=-1) * amp[:, None]
    cut = (torch.rand(bsz, device=dev) < 0.12) & (amp > 0)
    t_mm[:, 2] -= cut.float() * U(8, 45)

    cp_mm = None
    if elastic_mm > 0 and aug > 0:
        sig = U(0, elastic_mm) * amp * (torch.rand(bsz, device=dev) < 0.7).float()
        cp_mm = torch.randn(bsz, 3, *ELASTIC_GRID, device=dev).clamp(-2.5, 2.5) * sig.view(-1, 1, 1, 1, 1)

    z_delta = torch.zeros_like(h)
    grid = make_grid(h, h, z_delta, A, t_mm, cp_mm, MASTER)
    x = F.grid_sample(m, grid, mode="bilinear", padding_mode="border", align_corners=False)
    y = F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if aux is not None:
        grid_aux = make_grid(h, h, z_delta, A, t_mm, cp_mm, MASTER_HALF)
        aux = F.grid_sample(aux, grid_aux, mode="bilinear", padding_mode="zeros", align_corners=False)
    if kd is not None:
        kd = F.grid_sample(kd, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    for i in torch.nonzero(cut).flatten().tolist():
        n_pad = int(round(6.0 / (float(2.0 * h[i, 2]) / MASTER[2])))
        y[i, :, :, :, MASTER[2] - n_pad:] = 0.0
        if aux is not None:
            aux[i, :, :, :, MASTER_HALF[2] - max(1, n_pad // 2):] = 0.0
        if kd is not None:
            kd[i, :, :, :, MASTER[2] - n_pad:] = 0.0

    if aug > 0:
        x = intensity_augment(x, h, cut, cta_vessel_aug=cta_vessel_aug)
    if gm_ch:
        x = append_gm_channel(x)
    return x, y, aux, kd


# --------------------------------------------------------------------------------------
# Losses (Boundary CE + Sample/Batch Dice + Calibrated KL Distillation + Multi-Gyrus Aux)
# --------------------------------------------------------------------------------------
CLASS_W = (1.0, 1.0, 0.5, 0.5)


def targets_5(y4):
    bg = (1.0 - y4.sum(dim=1, keepdim=True)).clamp(0.0, 1.0)
    t = torch.cat([bg, y4], dim=1)
    return t / t.sum(dim=1, keepdim=True).clamp(min=1e-6)


def seg_loss(logits, y4, bnd_w=0.0):
    t = targets_5(y4)
    logp = F.log_softmax(logits.float(), dim=1)
    ce_map = -(t * logp).sum(dim=1)
    if bnd_w > 0.0:
        fg = y4.sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        dil = F.max_pool3d(fg, 5, stride=1, padding=2)
        ero = -F.max_pool3d(-fg, 5, stride=1, padding=2)
        shell = (dil - ero).squeeze(1)
        ce = (ce_map * (1.0 + bnd_w * shell)).mean()
    else:
        ce = ce_map.mean()
    p = logp.exp()
    w = torch.tensor(CLASS_W, device=logits.device)
    inter = (p[:, 1:] * t[:, 1:]).sum(dim=(2, 3, 4))
    den = p[:, 1:].sum(dim=(2, 3, 4)) + t[:, 1:].sum(dim=(2, 3, 4)) + 1.0
    loss_sd = ((1.0 - (2.0 * inter + 1.0) / den) * w).sum(dim=1).mean() / w.sum()
    b_inter = (p[:, 1:] * t[:, 1:]).sum(dim=(0, 2, 3, 4))
    b_den = p[:, 1:].sum(dim=(0, 2, 3, 4)) + t[:, 1:].sum(dim=(0, 2, 3, 4)) + 1.0
    loss_bd = ((1.0 - (2.0 * b_inter + 1.0) / b_den) * w).sum() / w.sum()
    return ce + 0.6 * loss_sd + 0.4 * loss_bd


def kd_loss(logits, p_teacher4, T=1.5, bnd_w=2.0):
    """Calibrated KL + boundary-weighted CE distillation from OOF super-teacher (no Dice volume inflation!)."""
    pt = targets_5(p_teacher4).clamp(min=1e-5)
    pt = pt / pt.sum(dim=1, keepdim=True)
    if T != 1.0:
        pt_T = F.softmax(torch.log(pt) / T, dim=1)
        logq_T = F.log_softmax(logits.float() / T, dim=1)
        kl_map = (pt_T * (torch.log(pt_T.clamp(min=1e-6)) - logq_T)).sum(dim=1) * (T * T)
    else:
        logq = F.log_softmax(logits.float(), dim=1)
        kl_map = (pt * (torch.log(pt) - logq)).sum(dim=1)
    if bnd_w > 0.0:
        fg = p_teacher4.sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        dil = F.max_pool3d(fg, 5, stride=1, padding=2)
        ero = -F.max_pool3d(-fg, 5, stride=1, padding=2)
        shell = (dil - ero).squeeze(1)
        return (kl_map * (1.0 + bnd_w * shell)).mean()
    return kl_map.mean()


def aux_loss(aux_logits, aux_gt):
    lg = aux_logits.float()
    gt = aux_gt.float()
    bce = F.binary_cross_entropy_with_logits(lg, gt)
    p = torch.sigmoid(lg)
    inter = (p * gt).sum(dim=(0, 2, 3, 4))
    den = p.sum(dim=(0, 2, 3, 4)) + gt.sum(dim=(0, 2, 3, 4)) + 1.0
    dice = (1.0 - (2.0 * inter + 1.0) / den).mean()
    return 0.5 * bce + 0.5 * dice


def cross_modal_consistency_loss(logits_a, logits_b):
    la, lb = logits_a.float(), logits_b.float()
    pa, pb = F.softmax(la, dim=1), F.softmax(lb, dim=1)
    lpa, lpb = F.log_softmax(la, dim=1), F.log_softmax(lb, dim=1)
    kl = 0.5 * (
        (pa.detach() * (lpa.detach() - lpb)).sum(dim=1).mean()
        + (pb.detach() * (lpb.detach() - lpa)).sum(dim=1).mean()
    )
    inter = (pa[:, 1:] * pb[:, 1:]).sum(dim=(2, 3, 4))
    den = pa[:, 1:].sum(dim=(2, 3, 4)) + pb[:, 1:].sum(dim=(2, 3, 4)) + 1.0
    d_cons = (1.0 - (2.0 * inter + 1.0) / den).mean()
    return kl + 0.5 * d_cons


# --------------------------------------------------------------------------------------
# Inference, 14-View Multi-View Geometric TTA, Evaluation, Stress Test & BN Calibration
# --------------------------------------------------------------------------------------
@torch.no_grad()
def predict(model, x, tta=False):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        p = F.softmax(model(x).float(), dim=1)
        if tta:
            pf = F.softmax(model(x.flip(2)).float(), dim=1).flip(2)[:, [0, 2, 1, 4, 3]]
            p = 0.5 * (p + pf)
    return p


MV_VIEWS = [
    # (rx_deg, ry_deg, rz_deg, iso_scale, weight)
    (0.0, 0.0, 0.0, 1.00, 2.0),
    (6.0, 0.0, 0.0, 1.00, 1.0),
    (-6.0, 0.0, 0.0, 1.00, 1.0),
    (0.0, 6.0, 0.0, 1.00, 1.0),
    (0.0, -6.0, 0.0, 1.00, 1.0),
    (0.0, 0.0, 8.0, 1.00, 1.0),
    (0.0, 0.0, -8.0, 1.00, 1.0),
    (0.0, 0.0, 0.0, 0.96, 0.75),
    (0.0, 0.0, 0.0, 1.04, 0.75),
]


@torch.no_grad()
def predict_multiview(model, m_stored_1, span_1, gm_ch=False):
    """18-view geometric TTA (9 rigid+scale poses x 2 L/R flips), exactly unwarped to canonical MASTER."""
    dev = m_stored_1.device
    m = m_stored_1.float() / 255.0
    h = 0.5 * span_1
    z0 = torch.zeros_like(h)
    acc = None
    w_tot = 0.0
    for rx_d, ry_d, rz_d, sc, wv in MV_VIEWS:
        if rx_d == 0.0 and ry_d == 0.0 and rz_d == 0.0 and sc == 1.0:
            x = center_crop(m)
            if gm_ch:
                x = append_gm_channel(x)
            p = predict(model, x.contiguous(memory_format=torch.channels_last_3d), tta=True)
        else:
            ang = [torch.deg2rad(torch.tensor([a], device=dev)) for a in (rx_d, ry_d, rz_d)]
            A = rot_mats(*ang) * sc
            grid_fwd = make_grid(h, h, z0, A, z0, None, MASTER)
            x = F.grid_sample(m, grid_fwd, mode="bilinear", padding_mode="border", align_corners=False)
            if gm_ch:
                x = append_gm_channel(x)
            p_rot = predict(model, x.contiguous(memory_format=torch.channels_last_3d), tta=True)
            grid_inv = make_master_inv_grid(h, A)
            p = F.grid_sample(p_rot, grid_inv, mode="bilinear", padding_mode="border", align_corners=False)
        acc = p * wv if acc is None else acc + p * wv
        w_tot += wv
    p_avg = acc / w_tot
    return p_avg / p_avg.sum(dim=1, keepdim=True).clamp(min=1e-6)


@torch.no_grad()
def calibrate_bn(ema_model, m_tr, y_tr, aux_tr, lo_tr, hi_tr, rot_deg, elastic_mm, batch_size, gm_ch=False, n_batches=50):
    ema_model.train()
    for mod in ema_model.modules():
        if isinstance(mod, nn.BatchNorm3d):
            mod.reset_running_stats()
            mod.momentum = None
    n = m_tr.shape[0]
    dev = lo_tr.device
    for _ in range(n_batches):
        idx = torch.randint(0, n, (batch_size,), device=dev)
        x, _, _, _ = augment_single(m_tr, y_tr, aux_tr, None, lo_tr, hi_tr, idx, 1.0, rot_deg, elastic_mm, cta_vessel_aug=True, gm_ch=gm_ch, dev=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            _ = ema_model(x.contiguous(memory_format=torch.channels_last_3d))
    ema_model.eval()


@torch.no_grad()
def evaluate(model, m_u8, y_u8, span, names, tta=False, mv_tta=False, gm_ch=False):
    model.eval()
    dev = span.device
    rows = []
    for i in range(m_u8.shape[0]):
        mi = m_u8[i:i + 1].to(dev, non_blocking=True)
        yi = y_u8[i:i + 1].to(dev, non_blocking=True)
        y = center_crop(yi).float() / 255.0
        if mv_tta:
            pr = predict_multiview(model, mi, span[i:i + 1], gm_ch=gm_ch)[0]
        else:
            x = center_crop(mi).float() / 255.0
            if gm_ch:
                x = append_gm_channel(x)
            pr = predict(model, x.contiguous(memory_format=torch.channels_last_3d), tta)[0]
        lab = pr.argmax(dim=0)
        gt = y[0] >= 0.5
        vox_mm = (span[i] / torch.tensor(MASTER, device=span.device)).cpu().numpy()
        row = {"name": names[i]}
        for c, key in enumerate(("L", "R")):
            pm, gm = lab == (c + 1), gt[c]
            s1 = gt[c + 2]
            n_p = int(pm.sum())
            row[f"dice_{key}"] = float(2.0 * (pm & gm).sum() / max(1, n_p + int(gm.sum())))
            row[f"in_s1_{key}"] = float((pm & s1).sum() / max(1, n_p))
            row[f"vol_ratio_{key}"] = float(n_p / max(1, int(gm.sum())))
            if n_p > 0 and gm.any():
                cp = torch.nonzero(pm).float().mean(0).cpu().numpy()
                cg = torch.nonzero(gm).float().mean(0).cpu().numpy()
                row[f"centroid_mm_{key}"] = float(np.linalg.norm((cp - cg) * vox_mm))
            else:
                row[f"centroid_mm_{key}"] = float("nan")
            row[f"dice_s1_{key}"] = float(2.0 * ((lab == (c + 3)) & s1).sum() / max(1, int((lab == (c + 3)).sum()) + int(s1.sum())))
        rows.append(row)
    return rows


STRESS = {
    "clean": (0, 0, 0, 0, 0, 0),
    "pitch+15": (15, 0, 0, 0, 0, 0),
    "pitch-15": (-15, 0, 0, 0, 0, 0),
    "roll+10": (0, 10, 0, 0, 0, 0),
    "roll+20": (0, 20, 0, 0, 0, 0),
    "yaw+12": (0, 0, 12, 0, 0, 0),
    "yaw+25": (0, 0, 25, 0, 0, 0),
    "yaw+35": (0, 0, 35, 0, 0, 0),
    "noise12": (0, 0, 0, 0, 12, 0),
    "noise20": (0, 0, 0, 0, 20, 0),
    "hu+4": (0, 0, 0, 0, 0, 4),
    "hu-4": (0, 0, 0, 0, 0, -4),
    "cut20": (0, 0, 0, 20, 0, 0),
    "cut40": (0, 0, 0, 40, 0, 0),
    "all": (10, 6, 8, 0, 10, 2),
}


@torch.no_grad()
def stress_test(model, m_u8, y_u8, span, tta=False, gm_ch=False):
    model.eval()
    dev = span.device
    gen = torch.Generator(device=dev).manual_seed(1234)
    raw_ch = m_u8.shape[1]
    out = {}
    for name, (px, py, pz, cut, noise, off) in STRESS.items():
        ds = []
        for i in range(m_u8.shape[0]):
            m = m_u8[i:i + 1].to(dev, non_blocking=True).float() / 255.0
            y = y_u8[i:i + 1].to(dev, non_blocking=True).float() / 255.0
            h = span[i:i + 1] / 2.0
            ang = [torch.deg2rad(torch.tensor([float(a)], device=dev)) for a in (px, py, pz)]
            t_mm = torch.tensor([[0.0, 0.0, -float(cut)]], device=dev)
            grid = make_grid(h, h, torch.zeros_like(h), rot_mats(*ang), t_mm, None, MASTER)
            x = F.grid_sample(m, grid, mode="bilinear", padding_mode="border", align_corners=False)
            y = F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            hu0 = x[:, 0] * 80.0
            sat = hu0 >= 79.5
            nz = torch.randn(hu0.shape, device=dev, generator=gen) * float(noise)
            x0 = torch.where(sat, hu0, hu0 + off + nz).clamp(0.0, 80.0) / 80.0
            x1 = (x[:, 1] + (off + nz) / 300.0).clamp(0.0, 1.0)
            chans = [x0, x1]
            if raw_ch >= 3:
                chans.append((x[:, 2] + (off + nz) / 1100.0).clamp(0.0, 1.0))
            x = torch.stack(chans, dim=1)
            if cut > 0:
                n_pad = int(round(6.0 / (float(span[i, 2]) / MASTER[2])))
                x[..., MASTER[2] - n_pad:] = 0.0
                y[..., MASTER[2] - n_pad:] = 0.0
            if gm_ch:
                x = append_gm_channel(x)
            lab = predict(model, x.contiguous(memory_format=torch.channels_last_3d), tta)[0].argmax(dim=0)
            gt = y[0] >= 0.5
            for c in range(2):
                if int(gt[c].sum()) >= 500:
                    pm = lab == (c + 1)
                    ds.append(float(2.0 * (pm & gt[c]).sum() / max(1, int(pm.sum()) + int(gt[c].sum()))))
        out[name] = float(np.mean(ds)) if ds else float("nan")
    return out


def summarize(rows):
    d = np.array([[r["dice_L"], r["dice_R"]] for r in rows])
    out = {
        "dice_mean": float(d.mean()),
        "dice_median": float(np.median(d)),
        "dice_p10": float(np.percentile(d, 10)),
        "dice_min": float(d.min()),
        "dice_L": float(d[:, 0].mean()),
        "dice_R": float(d[:, 1].mean()),
        "in_s1": float(np.mean([[r["in_s1_L"], r["in_s1_R"]] for r in rows])),
        "vol_ratio": float(np.mean([[r["vol_ratio_L"], r["vol_ratio_R"]] for r in rows])),
        "centroid_mm": float(np.nanmean([[r["centroid_mm_L"], r["centroid_mm_R"]] for r in rows])),
        "dice_s1": float(np.mean([[r["dice_s1_L"], r["dice_s1_R"]] for r in rows])),
    }
    for mod in ("ncct", "cta"):
        sel = [r for r in rows if f"_{mod}" in r["name"]]
        if sel:
            out[f"dice_{mod}"] = float(np.mean([[r["dice_L"], r["dice_R"]] for r in sel]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--aux-dir", default="", help="optional 12-ch aux folder (falls back to data-dir aux8)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arch", default="v8_mednext_hyb",
                    choices=["v8_hyb", "v8_mednext_fast", "v8_mednext_hyb", "v8_wide_hyb", "v8_hybrid_attn", "v8_fast_attn",
                             "teacher_mednext_v2", "teacher_multiscale_xl", "teacher_attn_xl", "teacher_mednext_xl", "teacher_xxl"])
    ap.add_argument("--raw-ch", type=int, default=2, help="raw channels loaded from npz (2=brain+wide, 3=+bone)")
    ap.add_argument("--gm-ch", action="store_true", help="append on-the-fly sharp [10,50] HU GM/WM/CSF channel")
    ap.add_argument("--act", default="lrelu", choices=["relu", "lrelu"])
    ap.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--se", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--tri-up", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ds-w", type=float, default=0.35)
    ap.add_argument("--aux-w", type=float, default=0.25)
    ap.add_argument("--cons-w", type=float, default=0.0, help="paired NCCT<->CTA consistency (use batch_size=16 for 8 unique subjects!)")
    ap.add_argument("--mix-prob", type=float, default=0.25)
    ap.add_argument("--bnd-w", type=float, default=2.0)
    ap.add_argument("--drop-p", type=float, default=0.06)
    ap.add_argument("--cta-vessel-aug", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--epochs", type=int, default=350)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--wd", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aug", type=float, default=1.0)
    ap.add_argument("--rot-deg", default="22,22,36")
    ap.add_argument("--elastic-mm", type=float, default=3.5)
    ap.add_argument("--train-all", action="store_true")
    ap.add_argument("--val-seed", type=int, default=42)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--exclude-fold", type=int)
    ap.add_argument("--save-val-probs", help="dir for OOF probabilities")
    ap.add_argument("--mv-tta", action="store_true", help="use 18-view geometric Multi-View TTA for OOF export & eval")
    ap.add_argument("--soft-dir", help="blend hard GT + OOF probs directly into y (v7 style)")
    ap.add_argument("--soft-w", type=float, default=0.5)
    ap.add_argument("--kd-dir", help="separate OOF super-teacher probs for calibrated KL distillation")
    ap.add_argument("--kd-w", type=float, default=1.5)
    ap.add_argument("--kd-T", type=float, default=1.5)
    ap.add_argument("--eval-only", help="path to existing m1_net.pt to skip training and run eval / MV-TTA OOF export")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    in_ch = args.raw_ch + (1 if args.gm_ch else 0)
    act_code = ACT_LRELU if args.act == "lrelu" else ACT_RELU
    ops, taps = build_ops(
        arch=args.arch, in_ch=in_ch, act_code=act_code,
        use_mirror=args.mirror, use_se=args.se, use_tri=args.tri_up,
    )

    tr_paths, va_paths, val_subs = load_split(
        args.data_dir, args.val_seed, fold=args.fold, n_folds=args.n_folds, exclude_fold=args.exclude_fold
    )
    if args.train_all:
        demo = lambda p_: os.path.basename(p_).split("_")[0] in ALWAYS_VAL  # noqa: E731
        both = tr_paths + va_paths
        tr_paths, va_paths = [p_ for p_ in both if not demo(p_)], [p_ for p_ in both if demo(p_)]
        val_subs = sorted(ALWAYS_VAL)

    t0 = time.time()
    aux_dir = args.aux_dir if (args.aux_dir and os.path.isdir(args.aux_dir)) else None
    # Auto-place large uint8 volume tensors in CPU RAM on <=32GB GPUs (e.g. 24GB L4) so big teachers never OOM!
    data_dev = dev
    if dev.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < 34 * (1024 ** 3):
        data_dev = torch.device("cpu")
        print(f"Auto CPU-cache enabled ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB VRAM)", flush=True)
    if args.eval_only:
        m_tr = y_tr = aux_tr = kd_tr = lo_tr = hi_tr = None
        n_aux = 0
    else:
        m_tr, y_tr, aux_tr, kd_tr, lo_tr, hi_tr = load_to_device(
            tr_paths, data_dev, args.raw_ch, aux_dir=aux_dir, load_aux=(args.aux_w > 0),
            soft_dir=args.soft_dir, soft_w=args.soft_w, kd_dir=args.kd_dir,
        )
        lo_tr, hi_tr = lo_tr.to(dev), hi_tr.to(dev)
        n_aux = int(aux_tr.shape[1]) if aux_tr is not None else 0
    m_va, y_va, _, _, lo_va, hi_va = load_to_device(va_paths, data_dev, args.raw_ch, load_aux=False)
    lo_va, hi_va = lo_va.to(dev), hi_va.to(dev)
    s_va = hi_va - lo_va
    va_names = [os.path.basename(p)[:-4] for p in va_paths]

    model = M1NetV8(ops, taps=taps, drop_p=args.drop_p, use_ds=(args.ds_w > 0), n_aux=n_aux).to(dev).to(memory_format=torch.channels_last_3d)
    n_params = sum(p.numel() for p in model.parameters())
    macs_g = count_macs(ops) / 1e9
    print(f"device={dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}) arch={args.arch} "
          f"raw_ch={args.raw_ch} gm_ch={args.gm_ch} in_ch={in_ch} n_aux={n_aux} ops={len(ops)} "
          f"params={n_params:,} MACs={macs_g:.2f}G", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.eval_only:
        ckpt = torch.load(args.eval_only, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["state"], strict=False)
        ema_model = model.eval()
        # Sanity check exact inverse warp on first validation GT
        y0_stored = y_va[0:1].to(dev).float() / 255.0
        y0 = center_crop(y0_stored)
        h0 = 0.5 * s_va[0:1]
        A_chk = rot_mats(torch.deg2rad(torch.tensor([6.0], device=dev)),
                         torch.deg2rad(torch.tensor([-6.0], device=dev)),
                         torch.deg2rad(torch.tensor([8.0], device=dev))) * 1.04
        y_rot = F.grid_sample(y0_stored, make_grid(h0, h0, torch.zeros_like(h0), A_chk, torch.zeros_like(h0), None, MASTER),
                              mode="bilinear", padding_mode="zeros", align_corners=False)
        y_back = F.grid_sample(y_rot, make_master_inv_grid(h0, A_chk), mode="bilinear", padding_mode="zeros", align_corners=False)
        d_chk = float(2.0 * ((y_back[0, 0] >= 0.5) & (y0[0, 0] >= 0.5)).sum() / max(1, int((y_back[0, 0] >= 0.5).sum()) + int((y0[0, 0] >= 0.5).sum())))
        print(f"Inverse-warp alignment check Dice={d_chk:.4f}", flush=True)
        assert d_chk > 0.94, f"Inverse warp misaligned! {d_chk}"
    else:
        pairs = build_subject_pairs(tr_paths)
        print(f"train {len(tr_paths)} vols ({len(pairs)} pairs), val {len(va_paths)} vols ({len(val_subs)} subs), "
              f"loaded in {time.time()-t0:.0f}s", flush=True)
        rot_deg = tuple(float(v) for v in args.rot_deg.split(","))
        ema_model = M1NetV8(ops, taps=taps, drop_p=0.0, use_ds=(args.ds_w > 0), n_aux=n_aux).to(dev).to(memory_format=torch.channels_last_3d)
        ema_model.load_state_dict(model.state_dict())
        ema_model.requires_grad_(False)

        decay, no_decay = [], []
        for _n, p_ in model.named_parameters():
            (decay if p_.ndim > 1 else no_decay).append(p_)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)

        use_paired = (args.cons_w > 0.0)
        pairs_per_batch = max(1, args.batch_size // 2)
        it_per_ep = max(1, len(pairs) // pairs_per_batch) if use_paired else max(1, len(tr_paths) // args.batch_size)
        total = args.epochs * it_per_ep
        warm = max(1, int(0.05 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda it: (it + 1) / warm if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm))) * 0.99 + 0.01
        )

        def compute_total_loss(logits, extra, y, aux, kd_p):
            loss = seg_loss(logits, y, bnd_w=args.bnd_w)
            if kd_p is not None and args.kd_w > 0:
                loss = loss + args.kd_w * kd_loss(logits, kd_p, T=args.kd_T, bnd_w=args.bnd_w)
            if args.ds_w > 0:
                t_ds = kd_p if (kd_p is not None and args.kd_w > 0) else y
                if "ds32" in extra:
                    y32 = F.avg_pool3d(t_ds, 4)
                    loss = loss + (args.ds_w * 0.67) * seg_loss(extra["ds32"], y32, bnd_w=0.0)
                if "ds16" in extra:
                    y16 = F.avg_pool3d(t_ds, 8)
                    loss = loss + (args.ds_w * 0.33) * seg_loss(extra["ds16"], y16, bnd_w=0.0)
            if args.aux_w > 0 and aux is not None and "aux64" in extra:
                loss = loss + args.aux_w * aux_loss(extra["aux64"], aux)
            return loss

        t0 = time.time()
        step_cnt = 0
        for ep in range(1, args.epochs + 1):
            model.train()
            tot = 0.0
            cons_scale = min(1.0, ep / max(1.0, 0.15 * args.epochs)) * args.cons_w
            perm = torch.randperm(len(pairs) if use_paired else len(tr_paths), device=dev)

            for bi in range(it_per_ep):
                opt.zero_grad(set_to_none=True)
                if use_paired:
                    p_ids = perm[bi * pairs_per_batch:(bi + 1) * pairs_per_batch].tolist()
                    idx_a = torch.tensor([pairs[k][0] for k in p_ids], device=dev, dtype=torch.long)
                    idx_b = torch.tensor([pairs[k][1] for k in p_ids], device=dev, dtype=torch.long)
                    with torch.no_grad():
                        xa, xb, y, aux, kd_pair = augment_paired(
                            m_tr, y_tr, aux_tr, kd_tr, lo_tr, hi_tr, idx_a, idx_b,
                            args.aug, rot_deg, args.elastic_mm, mix_prob=args.mix_prob,
                            cta_vessel_aug=args.cta_vessel_aug, gm_ch=args.gm_ch,
                        )
                    x_cat = torch.cat([xa, xb], dim=0).contiguous(memory_format=torch.channels_last_3d)
                    y_cat = torch.cat([y, y], dim=0)
                    aux_cat = torch.cat([aux, aux], dim=0) if aux is not None else None
                    kd_cat = torch.cat([kd_pair[0], kd_pair[1]], dim=0) if kd_pair is not None else None
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        logits, extra = model(x_cat, return_aux=True)
                    loss = compute_total_loss(logits, extra, y_cat, aux_cat, kd_cat)
                    if cons_scale > 0:
                        P = xa.shape[0]
                        loss = loss + cons_scale * cross_modal_consistency_loss(logits[:P], logits[P:])
                else:
                    idx = perm[bi * args.batch_size:(bi + 1) * args.batch_size]
                    with torch.no_grad():
                        x, y, aux, kd = augment_single(
                            m_tr, y_tr, aux_tr, kd_tr, lo_tr, hi_tr, idx,
                            args.aug, rot_deg, args.elastic_mm,
                            cta_vessel_aug=args.cta_vessel_aug, gm_ch=args.gm_ch,
                        )
                    x = x.contiguous(memory_format=torch.channels_last_3d)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        logits, extra = model(x, return_aux=True)
                    loss = compute_total_loss(logits, extra, y, aux, kd)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                step_cnt += 1
                d_ema = min(0.998, (1.0 + step_cnt) / (10.0 + step_cnt))
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.lerp_(pm, 1.0 - d_ema)
                    for be, bm in zip(ema_model.buffers(), model.buffers()):
                        if be.is_floating_point():
                            be.lerp_(bm, 1.0 - d_ema)
                        else:
                            be.copy_(bm)
                tot += float(loss.detach())

            if ep == 1 or ep % 25 == 0 or ep == args.epochs:
                s = summarize(evaluate(ema_model, m_va, y_va, s_va, va_names, gm_ch=args.gm_ch))
                print(f"ep {ep:4d}/{args.epochs} {time.time()-t0:6.0f}s loss={tot/it_per_ep:.4f} | val dice={s['dice_mean']:.4f} "
                      f"(med {s['dice_median']:.3f} p10 {s['dice_p10']:.3f} min {s['dice_min']:.3f}) ncct={s.get('dice_ncct', 0):.3f} "
                      f"cta={s.get('dice_cta', 0):.3f} in_s1={s['in_s1']:.3f} volR={s['vol_ratio']:.3f} cen={s['centroid_mm']:.1f}mm s1={s['dice_s1']:.3f}", flush=True)

        print("Calibrating EMA BatchNorm running stats on training batches...", flush=True)
        calibrate_bn(ema_model, m_tr, y_tr, aux_tr, lo_tr, hi_tr, rot_deg, args.elastic_mm,
                     min(args.batch_size, 12), gm_ch=args.gm_ch, n_batches=50)
        torch.save({"ops": ops, "taps": taps, "in_ch": in_ch, "raw_ch": args.raw_ch, "gm_ch": args.gm_ch,
                    "state": ema_model.state_dict(), "args": vars(args)},
                   os.path.join(args.out_dir, "m1_net.pt"))
        n_w, n_bytes, ver = export_m1bin(ema_model, os.path.join(args.out_dir, "m1_unet3d_f16.bin"), in_ch, gm_ch=args.gm_ch)
    if args.eval_only:
        n_w, n_bytes, ver = n_params, 0, 4

    rows = evaluate(ema_model, m_va, y_va, s_va, va_names, gm_ch=args.gm_ch)
    rows_tta = evaluate(ema_model, m_va, y_va, s_va, va_names, tta=True, gm_ch=args.gm_ch)
    rows_mv = evaluate(ema_model, m_va, y_va, s_va, va_names, mv_tta=True, gm_ch=args.gm_ch) if args.mv_tta else None

    if args.save_val_probs:
        os.makedirs(args.save_val_probs, exist_ok=True)
        ema_model.eval()
        for i, name in enumerate(va_names):
            mi = m_va[i:i + 1].to(dev, non_blocking=True)
            if args.mv_tta:
                pr = predict_multiview(ema_model, mi, s_va[i:i + 1], gm_ch=args.gm_ch)[0, 1:]
            else:
                x = center_crop(mi).float() / 255.0
                if args.gm_ch:
                    x = append_gm_channel(x)
                pr = predict(ema_model, x.contiguous(memory_format=torch.channels_last_3d), tta=True)[0, 1:]
            np.savez_compressed(os.path.join(args.save_val_probs, name + ".npz"),
                                p=(pr * 255.0).round().clamp(0, 255).byte().cpu().numpy())

    stress = stress_test(ema_model, m_va, y_va, s_va, gm_ch=args.gm_ch) if not args.eval_only else {}
    out = {
        "args": vars(args), "m1u3_version": ver, "params": n_w, "bytes": n_bytes, "macs_G": macs_g,
        "train_seconds": time.time() - t0, "val_subs": val_subs,
        "val": summarize(rows), "val_tta": summarize(rows_tta),
        "val_mv_tta": summarize(rows_mv) if rows_mv else None,
        "stress": stress, "rows": rows, "rows_tta": rows_tta,
    }
    if not args.eval_only:
        with open(os.path.join(args.out_dir, "metrics.json"), "w") as fp:
            json.dump(out, fp, indent=1)
    if stress:
        print("STRESS " + " ".join(f"{k}={v:.3f}" for k, v in stress.items()), flush=True)
    mv_str = f" | mv_tta {json.dumps(out['val_mv_tta'])}" if rows_mv else ""
    print(f"DONE {time.time()-t0:.0f}s | M1U3 v{ver} {n_bytes/1024:.0f} KB ({n_w:,} params, {macs_g:.2f}G MACs) | "
          f"val {json.dumps(out['val'])} | tta {json.dumps(out['val_tta'])}{mv_str}", flush=True)
    for r in rows:
        if any(k in r["name"] for k in ("0188", "0189")):
            print("  demo", r["name"], f"L={r['dice_L']:.3f} R={r['dice_R']:.3f} in_s1={r['in_s1_L']:.2f}/{r['in_s1_R']:.2f}", flush=True)


if __name__ == "__main__":
    main()
