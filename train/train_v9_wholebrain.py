#!/usr/bin/env python3
"""Train v9 33-class competitive whole-brain + M1_post(BA4) + sulcal-wall 3D U-Net (`M1U3` v4).

Key upgrades over v8:
  1. Zero-leakage governance via `leakage_guard.py`:
       - Trains strictly on `train` split (or `--oof-fold f` within `train` ONLY for zero-leak teachers)
       - Evaluates and selects checkpoints strictly on `val` split
       - NEVER touches `locked_test` during training/selection!
  2. Multi-cohort real 1mm T1w-labeled CT + synthetic MRI->CT scaling:
       - Real paired cohorts: Sun Yat-sen (dual CT-BRAIN + CT-BONE + 1mm T1w), SynthRAD2023 (3 Dutch centers + 1mm T1w), ISLES'24 (NCCT + CTA)
       - Optional TRAIN-only synthetic CTs from Mindboggle-101 (manual DKT) & IXI-T1 (581 healthy brains)
  3. 33-class mutually exclusive competitive softmax (`prepare_v9_multiclass.NUM_CLS_V9`):
       - Simultaneously predicts M1_post (BA4/Central-Sulcus motor bank), M1_ant (precentral crown),
         S1, SMA/SFG, Paracentral, cMFG, Broca, Wernicke, SPL, Insula, DeepGM, LatVent, WM, CSF, Brainstem/Cerebellum
       - Exact M1_full = P(M1_post) + P(M1_ant) for direct apples-to-apples comparison with v5/v7/v8
       - Training-only full-resolution Central Sulcus & Precentral Sulcus interface wall head (`walls`)
         + Deep Supervision (`ds16`, `ds32`), discarded on export (0 bytes / 0 FLOPs in WASM!).
  4. Exports standard `M1U3` v4 binary with `n_cls = 33` (and `gm_ch = 1`) for exact Rust/WASM execution.
"""
import argparse
import glob
import json
import math
import os
import struct
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leakage_guard as LG
import prepare_v9_multiclass as V9
import train_m1_unet_v8 as V8

MASTER = V8.MASTER
MARGIN_LO = V8.MARGIN_LO
MARGIN_HI = V8.MARGIN_HI
STORED = V8.STORED
N_CLS = V9.NUM_CLS_V9
FLIP_IDX = torch.tensor(V9.FLIP_V9, dtype=torch.long)

# Per-class loss weights emphasizing M1_post (BA4), M1_ant, S1, and surgical/eloquent structures
CLASS_WEIGHTS = [
    0.5,       # 0 BG
    4.5, 4.5,  # 1,2 M1_post (BA4 / Central-Sulcus bank)
    4.0, 4.0,  # 3,4 M1_ant (Anterior precentral crown)
    2.5, 2.5,  # 5,6 S1
    1.8, 1.8,  # 7,8 SMA_SFG
    1.8, 1.8,  # 9,10 Paracentral
    1.8, 1.8,  # 11,12 cMFG
    2.0, 2.0,  # 13,14 Broca
    2.0, 2.0,  # 15,16 Wernicke
    1.5, 1.5,  # 17,18 SPL
    1.8, 1.8,  # 19,20 Insula
    1.0, 1.0,  # 21,22 Frontal_Other
    1.0, 1.0,  # 23,24 TempOcc_Other
    1.6, 1.6,  # 25,26 DeepGM
    1.8, 1.8,  # 27,28 LatVent
    1.0, 1.0,  # 29,30 Cerebral_WM
    1.2,       # 31 CSF_MidVent
    1.0,       # 32 Brainstem_Cerebellum
]


class M1NetV9(nn.Module):
    """Wraps V8 M1U3 v4 op-list architecture for arbitrary N_CLS=33 + training-only full-res sulcal wall head."""
    def __init__(self, ops, taps=None, n_cls=N_CLS, use_ds=True, use_walls=True):
        super().__init__()
        self.ops = list(ops)
        self.taps = taps or {}
        self.n_cls = n_cls
        # Reuse V8 layer builder directly (100% parity with M1U3 v4!)
        self.core = V8.M1NetV8(ops, taps=taps, use_ds=False, n_aux=0)
        self.ds16_head = nn.Conv3d(self.taps["ds16"][1], n_cls, 1) if (use_ds and "ds16" in self.taps) else None
        self.ds32_head = nn.Conv3d(self.taps["ds32"][1], n_cls, 1) if (use_ds and "ds32" in self.taps) else None
        # Training-only full-resolution sulcal wall head (predicts CS_WALL + PCS_WALL via d2s from dec0!)
        self.wall_head = nn.Conv3d(self.taps["aux64"][1], 2 * 8, 1) if (use_walls and "aux64" in self.taps) else None

    def forward(self, x, return_extra=False):
        if not return_extra:
            return self.core(x, return_aux=False)
        # Execute core ops identically to M1NetV8 while capturing taps for DS & full-res sulcal walls
        saved = {}
        tapped = {}
        ds16_i = self.taps.get("ds16", (-1, 0))[0]
        ds32_i = self.taps.get("ds32", (-1, 0))[0]
        aux_i = self.taps.get("aux64", (-1, 0))[0]
        for i, (op, layer) in enumerate(zip(self.ops, self.core.layers)):
            kind, a, _b, act = op
            if kind in ("conv", "dw", "dw2", "dw5", "pw", "se", "mhsa"):
                x = layer(x)
            elif kind == "pool":
                x = F.max_pool3d(x, 2)
            elif kind == "save":
                saved[a] = x
            elif kind == "upcat":
                x = torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), saved.pop(a)], dim=1)
            elif kind == "upcat_tri":
                x = torch.cat([F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False), saved.pop(a)], dim=1)
            elif kind == "add":
                x = x + saved.pop(a)
                if act > 0:
                    x = V8.apply_act_fn(x, act)
            elif kind == "coord":
                x = torch.cat([x, V8.coord_channels(x)], dim=1)
            elif kind == "s2d":
                x = V8.space_to_depth(x)
            elif kind == "d2s":
                x = V8.depth_to_space(x)
            elif kind == "mirror_cat":
                x = torch.cat([x, torch.flip(x, dims=[2])], dim=1)
            if i == ds16_i:
                tapped["ds16"] = x
            if i == ds32_i:
                tapped["ds32"] = x
            if i == aux_i:
                tapped["aux64"] = x
        extra = {}
        if self.ds16_head is not None and "ds16" in tapped:
            extra["ds16"] = self.ds16_head(tapped["ds16"])
        if self.ds32_head is not None and "ds32" in tapped:
            extra["ds32"] = self.ds32_head(tapped["ds32"])
        if self.wall_head is not None and "aux64" in tapped:
            extra["walls"] = V8.depth_to_space(self.wall_head(tapped["aux64"]))
        return x, extra


def export_m1u3_v4_ncls(model_core, path, in_ch=3, gm_ch=True, n_cls=N_CLS):
    """Export M1NetV8 core to standard M1U3 v4 with arbitrary n_cls via canonical V8.export_m1bin."""
    _, sz, _ = V8.export_m1bin(model_core, path, in_ch=in_ch, gm_ch=gm_ch, n_cls=n_cls, dims=MASTER)
    return sz


def add_gm_ch(x):
    """Sharp [10, 50] HU GM/WM/sulcal 3rd channel matching Rust `sample_master_for_weights`."""
    gm = torch.clamp((x[:, 0:1] * 80.0 - 10.0) / 40.0, 0.0, 1.0)
    return torch.cat([x, gm], dim=1)


def load_cohort_items(entries, npz_dir, is_synth=False):
    items = []
    for e in entries:
        key = e["scan_id"].replace("::", "__").replace("/", "_")
        paths = glob.glob(os.path.join(npz_dir, f"synth_s*__{key}.npz")) if is_synth else [os.path.join(npz_dir, f"{key}.npz")]
        for p in sorted(paths):
            if not os.path.exists(p):
                continue
            z = np.load(p)
            items.append({
                "scan_id": e["scan_id"] if not is_synth else os.path.basename(p).replace(".npz", ""),
                "cluster_id": e["cluster_id"],
                "dataset": e["dataset"],
                "modality": e["modality"],
                "oof_fold": e["oof_fold"],
                "m": z["m"],             # uint8 [2, 160, 192, 152]
                "cls33": z["cls33"],     # uint8 [160, 192, 152]
                "walls": z["walls"],     # uint8 [2, 160, 192, 152]
                "quality": float(z["label_quality"]),
                "is_synth": is_synth,
            })
    return items


def build_affine_grid_3d(B, shape, device, rng, aug=True):
    """Fast GPU 3D rigid + isotropic scale + shift affine grid from STORED (160,192,152) -> MASTER (128,160,96)."""
    # Map normalized target coords u in [-1, 1] on MASTER -> normalized source coords on STORED
    sx, sy, sz = MASTER
    tx, ty, tz = STORED
    # Base mapping (identity crop centered on MASTER inside STORED)
    # In STORED: master spans [MARGIN_LO[a], MARGIN_LO[a] + MASTER[a])
    # torch grid_sample uses (z, y, x) order for 5D [B, C, D=X, H=Y, W=Z]!
    thetas = []
    flips = []
    for _ in range(B):
        flip = bool(aug and rng.random() < 0.5)
        flips.append(flip)
        if aug:
            yaw = math.radians(float(rng.uniform(-34.0, 34.0)))    # rot around Z
            pitch = math.radians(float(rng.uniform(-18.0, 18.0)))  # rot around X
            roll = math.radians(float(rng.uniform(-16.0, 16.0)))   # rot around Y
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

        # Center of MASTER inside STORED in voxel coords
        c_src = np.array([MARGIN_LO[0] + sx / 2.0 + dx, MARGIN_LO[1] + sy / 2.0 + dy, MARGIN_LO[2] + sz / 2.0 + dz], dtype=np.float32)
        # Target voxel offset from center: (u_x * sx/2, u_y * sy/2, u_z * sz/2)
        # Source norm coord: (src_vox / (t/2)) - 1
        S_in = np.diag([sx / 2.0, sy / 2.0, sz / 2.0]).astype(np.float32)
        S_out = np.diag([2.0 / tx, 2.0 / ty, 2.0 / tz]).astype(np.float32)
        A_xyz = S_out @ R @ S_in
        t_xyz = (c_src * np.array([2.0 / tx, 2.0 / ty, 2.0 / tz], dtype=np.float32)) - 1.0

        # grid_sample expects (W, H, D) = (Z, Y, X) ordering!
        P = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float32)
        A_zyx = P @ A_xyz @ P
        t_zyx = P @ t_xyz
        th = np.concatenate([A_zyx, t_zyx[:, None]], axis=1)  # [3, 4]
        thetas.append(th)

    theta = torch.from_numpy(np.stack(thetas, axis=0)).to(device)
    grid = F.affine_grid(theta, (B, 1, sx, sy, sz), align_corners=False)
    return grid, flips


def augment_intensity_ct(m, rng, is_synth=False):
    """CT intensity, kernel sharpness, CTA perfusion contrast, slab cutoff & noise augmentations on GPU."""
    B = m.shape[0]
    m = m.clone()
    for i in range(B):
        # Mild HU shift & gain
        if rng.random() < 0.85:
            sh = float(rng.uniform(-0.08, 0.08))
            ga = float(rng.uniform(0.88, 1.14))
            m[i, 0] = torch.clamp(m[i, 0] * ga + sh, 0.0, 1.0)
            m[i, 1] = torch.clamp(m[i, 1] * float(rng.uniform(0.92, 1.08)) + sh * 0.25, 0.0, 1.0)
        # Simulated CTA bright pial/parenchymal enhancement
        if rng.random() < (0.35 if is_synth else 0.20):
            boost = float(rng.uniform(0.04, 0.14))
            m[i, 0] = torch.clamp(m[i, 0] + boost * (m[i, 0] > 0.2).float(), 0.0, 1.0)
        # Gaussian CT quantum noise
        if rng.random() < 0.70:
            sig = float(rng.uniform(0.01, 0.065))
            m[i, 0] = torch.clamp(m[i, 0] + torch.randn_like(m[i, 0]) * sig, 0.0, 1.0)
            m[i, 1] = torch.clamp(m[i, 1] + torch.randn_like(m[i, 1]) * (sig * 0.35), 0.0, 1.0)
        # Occasional inferior slab cutoff (simulating thick/partial head CTs)
        if rng.random() < 0.12:
            cut_z = int(rng.integers(4, 24))
            m[i, :, :, :, :cut_z] = 0.0
    return m


def v9_composite_loss(logits, cls_tgt, walls_tgt, extra, cls_w_t, sample_w):
    """33-class weighted CE + Multi-class Soft Dice + Direct M1_full Dice + Full-Res Sulcal Wall Loss."""
    B = logits.shape[0]
    # 1. Per-sample quality-weighted 33-class CE
    ce_vox = F.cross_entropy(logits, cls_tgt, weight=cls_w_t, reduction="none")  # [B, X, Y, Z]
    l_ce = (ce_vox.mean(dim=(1, 2, 3)) * sample_w).mean()

    # 2. Multi-class soft Dice (foreground classes 1..32, weighted by CLASS_WEIGHTS)
    probs = F.softmax(logits.float(), dim=1)
    tgt_oh = F.one_hot(cls_tgt, N_CLS).permute(0, 4, 1, 2, 3).float()  # [B, C, X, Y, Z]
    inter = (probs[:, 1:] * tgt_oh[:, 1:]).sum(dim=(2, 3, 4))          # [B, 32]
    denom = probs[:, 1:].sum(dim=(2, 3, 4)) + tgt_oh[:, 1:].sum(dim=(2, 3, 4)) + 1.0
    dice_per_c = 1.0 - (2.0 * inter + 1.0) / denom                     # [B, 32]
    cw_fg = cls_w_t[1:] / cls_w_t[1:].sum()
    l_dice32 = ((dice_per_c * cw_fg[None]).sum(dim=1) * sample_w).mean()

    # 3. Direct merged M1_full (L = 1+3, R = 2+4) Dice loss — explicitly optimizes exact precentral gyrus!
    p_m1_l = probs[:, 1] + probs[:, 3]
    p_m1_r = probs[:, 2] + probs[:, 4]
    t_m1_l = tgt_oh[:, 1] + tgt_oh[:, 3]
    t_m1_r = tgt_oh[:, 2] + tgt_oh[:, 4]
    dm1_l = 1.0 - (2.0 * (p_m1_l * t_m1_l).sum(dim=(1, 2, 3)) + 1.0) / (p_m1_l.sum(dim=(1, 2, 3)) + t_m1_l.sum(dim=(1, 2, 3)) + 1.0)
    dm1_r = 1.0 - (2.0 * (p_m1_r * t_m1_r).sum(dim=(1, 2, 3)) + 1.0) / (p_m1_r.sum(dim=(1, 2, 3)) + t_m1_r.sum(dim=(1, 2, 3)) + 1.0)
    l_m1full = (0.5 * (dm1_l + dm1_r) * sample_w).mean()

    loss = 0.65 * l_ce + 0.85 * l_dice32 + 0.90 * l_m1full

    # 4. Full-res Central Sulcus + Precentral Sulcus interface wall loss
    if "walls" in extra:
        wl = extra["walls"].float()
        l_w_bce = F.binary_cross_entropy_with_logits(wl, walls_tgt, pos_weight=torch.tensor([12.0, 12.0], device=wl.device).view(1, 2, 1, 1, 1))
        wp = torch.sigmoid(wl)
        wi = (wp * walls_tgt).sum(dim=(2, 3, 4))
        wd = wp.sum(dim=(2, 3, 4)) + walls_tgt.sum(dim=(2, 3, 4)) + 1.0
        l_w_dice = (1.0 - (2.0 * wi + 1.0) / wd).mean()
        loss = loss + 0.25 * (l_w_bce + l_w_dice)

    # 5. Deep supervision (ds16, ds32)
    for k, wt in (("ds32", 0.15), ("ds16", 0.08)):
        if k in extra:
            dl = extra[k]
            dt = F.interpolate(cls_tgt.unsqueeze(1).float(), size=dl.shape[2:], mode="nearest").squeeze(1).long()
            loss = loss + wt * F.cross_entropy(dl, dt, weight=cls_w_t)
    return loss


@torch.no_grad()
def evaluate_val(net, val_items, dev, flip_idx_gpu):
    """Comprehensive per-cohort + per-structure evaluation strictly on VAL (never locked_test!)."""
    net.eval()
    ox, oy, oz = MARGIN_LO
    sx, sy, sz = MASTER
    stats = defaultdict(list)
    cohort_m1 = defaultdict(list)

    for it in val_items:
        m = torch.from_numpy(it["m"][:, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32) / 255.0)[None].to(dev)
        x = add_gm_ch(m)
        cls_gt = torch.from_numpy(it["cls33"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.int64)).to(dev)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = net(x, return_extra=False)
        probs = F.softmax(logits.float(), dim=1)[0]  # [33, X, Y, Z]
        pred = probs.argmax(dim=0)

        # Merged M1_full (L = 1|3, R = 2|4)
        for side, c1, c2, cs1 in [("L", 1, 3, 5), ("R", 2, 4, 6)]:
            pm = (probs[c1] + probs[c2]) >= 0.5
            gm = (cls_gt == c1) | (cls_gt == c2)
            gs1 = (cls_gt == cs1)
            d = float((2.0 * (pm & gm).sum() + 1e-6) / (pm.sum() + gm.sum() + 1e-6))
            s1_bleed = float((pm & gs1).sum() / max(int(pm.sum()), 1))
            stats["m1_full"].append(d)
            stats["in_s1"].append(s1_bleed)
            cohort_m1[f"{it['dataset']}_{it['modality']}"].append(d)
            cohort_m1[it["dataset"]].append(d)

        # Named key structures
        groups = {
            "ba4_post": [(1, 1), (2, 2)],
            "s1": [(5, 5), (6, 6)],
            "sma": [(7, 7), (8, 8)],
            "paracen": [(9, 9), (10, 10)],
            "broca": [(13, 13), (14, 14)],
            "wernicke": [(15, 15), (16, 16)],
            "insula": [(19, 19), (20, 20)],
            "deepgm": [(25, 25), (26, 26)],
            "latvent": [(27, 27), (28, 28)],
        }
        for name, pairs in groups.items():
            for c_id, _ in pairs:
                pm = pred == c_id
                gm = cls_gt == c_id
                if gm.sum() > 20:
                    stats[name].append(float((2.0 * (pm & gm).sum() + 1e-6) / (pm.sum() + gm.sum() + 1e-6)))

        # 32-class macro Dice
        ds = []
        for c_id in range(1, N_CLS):
            pm = pred == c_id
            gm = cls_gt == c_id
            if gm.sum() > 20:
                ds.append(float((2.0 * (pm & gm).sum() + 1e-6) / (pm.sum() + gm.sum() + 1e-6)))
        if ds:
            stats["macro32"].append(float(np.mean(ds)))

    out = {k: float(np.mean(v)) for k, v in stats.items() if v}
    out["m1_p10"] = float(np.percentile(stats["m1_full"], 10)) if stats["m1_full"] else 0.0
    out["m1_min"] = float(np.min(stats["m1_full"])) if stats["m1_full"] else 0.0
    out["by_cohort"] = {k: float(np.mean(v)) for k, v in sorted(cohort_m1.items())}
    # Selection objective: balanced across real 1mm T1w cohorts & ISLES'24 (never biased by single cohort!)
    co_vals = [v for k, v in out["by_cohort"].items() if "_" not in k]
    out["m1_cohort_balanced"] = float(np.mean(co_vals)) if co_vals else out.get("m1_full", 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--real-npz-dir", required=True)
    ap.add_argument("--synth-npz-dir", default="", help="Optional TRAIN-only synthetic CT npz dir")
    ap.add_argument("--datasets", default="isles24,sunyatsen,synthrad2023")
    ap.add_argument("--arch", default="v8_hyb")
    ap.add_argument("--oof-fold", type=int, default=-1, help="-1 = all TRAIN split (validated on VAL); 0..4 = nested OOF inside TRAIN only")
    ap.add_argument("--epochs", type=int, default=350)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--synth-frac", type=float, default=0.35, help="Fraction of each epoch sampled from TRAIN-only synthetic CTs")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    ds_list = tuple(d.strip() for d in a.datasets.split(",") if d.strip())
    all_tr = LG.load_split(a.manifest, datasets=ds_list, splits=("train",), caller="train_v9_wholebrain")
    all_va = LG.load_split(a.manifest, datasets=ds_list, splits=("val",), caller="train_v9_wholebrain")
    LG.assert_disjoint(all_tr, all_va)

    if a.oof_fold >= 0:
        tr_entries = [e for e in all_tr if e["oof_fold"] != a.oof_fold]
        va_entries = [e for e in all_tr if e["oof_fold"] == a.oof_fold]
        LG.assert_disjoint(tr_entries, va_entries)
        print(f"NESTED ZERO-LEAK OOF FOLD {a.oof_fold} (strictly inside TRAIN!)", flush=True)
    else:
        tr_entries, va_entries = all_tr, all_va
        print("STANDARD ZERO-LEAK TRAIN -> VAL (locked_test completely untouched!)", flush=True)

    tr_real = load_cohort_items(tr_entries, a.real_npz_dir, is_synth=False)
    va_real = load_cohort_items(va_entries, a.real_npz_dir, is_synth=False)
    tr_synth = []
    if a.synth_npz_dir and os.path.isdir(a.synth_npz_dir):
        mri_tr = LG.load_split(a.manifest, datasets=("mindboggle101", "ixi"), splits=("train",), caller="train_v9_wholebrain_synth")
        if a.oof_fold >= 0:
            mri_tr = [e for e in mri_tr if e["oof_fold"] != a.oof_fold]
        tr_synth = load_cohort_items(mri_tr, a.synth_npz_dir, is_synth=True)

    print(f"Loaded: train_real={len(tr_real)}, train_synth={len(tr_synth)}, val_real={len(va_real)}", flush=True)
    assert len(tr_real) > 0 and len(va_real) > 0, "Empty train or val set!"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ops, taps = V8.build_ops(arch=a.arch, in_ch=3, act_code=V8.ACT_LRELU, use_mirror=True, use_se=True, use_tri=True, n_cls=N_CLS)
    net = M1NetV9(ops, taps=taps, n_cls=N_CLS, use_ds=True, use_walls=True).to(dev)
    ema = M1NetV9(ops, taps=taps, n_cls=N_CLS, use_ds=False, use_walls=False).to(dev)
    ema.core.load_state_dict(net.core.state_dict())

    n_params = sum(p.numel() for p in net.core.parameters())
    print(f"Model {a.arch} (n_cls={N_CLS}, 3-ch gm_ch): {n_params:,} params", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    cls_w_t = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=dev)
    flip_idx_gpu = FLIP_IDX.to(dev)
    rng = np.random.default_rng(1337 + max(a.oof_fold, 0))

    os.makedirs(a.out_dir, exist_ok=True)
    best_score = -1.0
    t0 = time.time()

    # Balanced epoch sampling: every real volume once + synth_frac ratio of synthetic CTs
    n_synth_per_ep = int(round(len(tr_real) * a.synth_frac / max(1.0 - a.synth_frac, 0.1))) if tr_synth else 0
    n_synth_per_ep = min(n_synth_per_ep, len(tr_synth))

    for ep in range(1, a.epochs + 1):
        net.train()
        pool = list(tr_real)
        if n_synth_per_ep > 0:
            s_idxs = rng.choice(len(tr_synth), size=n_synth_per_ep, replace=False)
            pool.extend(tr_synth[i] for i in s_idxs)
        rng.shuffle(pool)

        tot_loss = 0.0
        n_steps = 0
        for i0 in range(0, len(pool) - a.batch + 1, a.batch):
            batch_items = pool[i0:i0 + a.batch]
            m_raw = torch.from_numpy(np.stack([it["m"] for it in batch_items])).to(dev, non_blocking=True).float() / 255.0
            c_raw = torch.from_numpy(np.stack([it["cls33"] for it in batch_items])).to(dev, non_blocking=True).unsqueeze(1).float()
            w_raw = torch.from_numpy(np.stack([it["walls"] for it in batch_items])).to(dev, non_blocking=True).float() / 255.0
            sw = torch.tensor([it["quality"] for it in batch_items], dtype=torch.float32, device=dev)

            grid, flips = build_affine_grid_3d(len(batch_items), MASTER, dev, rng, aug=True)
            m_aug = F.grid_sample(m_raw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            c_aug = F.grid_sample(c_raw, grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(1).long()
            w_aug = F.grid_sample(w_raw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

            for bi, fl in enumerate(flips):
                if fl:
                    c_aug[bi] = flip_idx_gpu[c_aug[bi]]
            m_aug = augment_intensity_ct(m_aug, rng, is_synth=any(it["is_synth"] for it in batch_items))
            x = add_gm_ch(m_aug)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits, extra = net(x, return_extra=True)
                loss = v9_composite_loss(logits, c_aug, w_aug, extra, cls_w_t, sw)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            # EMA update
            decay = min(0.996, (ep * 20.0) / (ep * 20.0 + 10.0))
            with torch.no_grad():
                for pe, pn in zip(ema.core.parameters(), net.core.parameters()):
                    pe.mul_(decay).add_(pn, alpha=1.0 - decay)
                for be, bn in zip(ema.core.buffers(), net.core.buffers()):
                    be.copy_(bn)

            tot_loss += float(loss.item())
            n_steps += 1
        sched.step()

        if ep % 15 == 0 or ep == a.epochs:
            val_m = evaluate_val(ema, va_real, dev, flip_idx_gpu)
            score = val_m["m1_cohort_balanced"]
            co_str = " ".join(f"{k}={v:.4f}" for k, v in val_m["by_cohort"].items() if "_" not in k)
            print(
                f"ep {ep:3d}/{a.epochs} {time.time()-t0:5.0f}s loss={tot_loss/max(n_steps,1):.4f} | "
                f"VAL M1={val_m['m1_full']:.4f} (bal={score:.4f} p10={val_m['m1_p10']:.4f}) "
                f"BA4={val_m.get('ba4_post',0):.4f} S1={val_m.get('s1',0):.4f} "
                f"Broca={val_m.get('broca',0):.4f} Wern={val_m.get('wernicke',0):.4f} "
                f"Vent={val_m.get('latvent',0):.4f} Mac32={val_m.get('macro32',0):.4f} | {co_str}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                torch.save({
                    "state": ema.core.state_dict(),
                    "ops": ops,
                    "taps": taps,
                    "n_cls": N_CLS,
                    "gm_ch": True,
                    "in_ch": 3,
                    "val": val_m,
                    "ep": ep,
                }, os.path.join(a.out_dir, "m1_v9_best.pt"))
                sz_b = export_m1u3_v4_ncls(ema.core, os.path.join(a.out_dir, "m1_v9_f16.bin"), in_ch=3, gm_ch=True, n_cls=N_CLS)
                with open(os.path.join(a.out_dir, "val_metrics.json"), "w") as f:
                    json.dump({"best_ep": ep, "best_score": best_score, "bin_bytes": sz_b, "val": val_m}, f, indent=2)

    print(f"DONE {time.time()-t0:.0f}s | best_val_balanced_M1={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
