#!/usr/bin/env python3
"""Frontier 3D U-Net Single-Teacher Distillation Lab (v12 33-class & PIGMENT-101 101-class -> Browser WASM / CPU-Only).

Strictly SINGLE-TEACHER (zero ensembles / zero model soup) & STRICT ZERO-LEAKAGE (VAL only; LOCKED_TEST never touched).

Implements orthogonal, cleanly toggleable SOTA distillation mechanisms for controlled scientific ablations:
  1. View Consistency (`--view-mode consistent` vs `clean_noisy`):
       Lucas Beyer et al., CVPR 2022 ("Knowledge Distillation: A Good Teacher Is Patient and Consistent").
       In `consistent` mode, BOTH frozen teacher and student receive the EXACT SAME augmented CT view
       (true function matching instead of inconsistent clean->noisy mismatch).
  2. Off-Manifold / Random-Input Function Matching (`--mixup-prob`, `--cutmix-prob`, `--ood-noise-prob`):
       - 3D Volume MixUp (lam ~ Beta(0.4, 0.4)) with 100% pure soft teacher function matching.
       - 3D Anatomical CutMix (consistent volume + cut-pasted labels).
       - Random-Input / OOD Noise Manifold Probing (Beyer random-input insight + 2025/2026 OOD/noise KD):
         smooth 3D spectral random fields inside skull mask, 3D block-scrambled + heavy noise/contrast warps,
         and 3-way noisy brain superpositions — passed identically to teacher & student with 100% soft KD!
  3. Logit Standardization (`--logit-std`):
       Sun et al., CVPR 2024 ("Logit Standardization in Knowledge Distillation").
       Per-voxel Z-score standardization across class dim before softmax eliminates massive teacher-student
       logit-scale mismatch (essential for 25x-117x compression: 229M/1.11B -> 9.5M browser WASM!).
  4. Channel-Wise Knowledge Distillation (`--cwd-w`):
       Shu et al., ICCV 2021 ("Channel-Wise Knowledge Distillation for Dense Prediction").
       Spatial softmax per foreground class channel at 2x pooled (64x80x48) grid gives EVERY tiny structure
       (Vent3, Vent4, Amygdala, Broca, thin gyri) equal spatial saliency weight regardless of background!
  5. Decoupled Knowledge Distillation (`--dkd-w`, `--dkd-beta`):
       Zhao et al., CVPR 2022 ("Decoupled Knowledge Distillation"), exact O(1)-memory closed-form Theorem 1
       split into TCKD + beta * NCKD (eliminates (1 - p_t) suppression of inter-gyral dark knowledge!).
  6. Multi-Scale Deep-Supervision Decoder CWD (`--ms-ds-w`):
       Aligns student intermediate decoder DS heads (1/4 & 1/8 res) with teacher DS heads (ds2 & ds3) via CWD.
       Zero extra parameters in exported M1U3 v4 weights!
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leakage_guard as LG
import optimizers_v10 as OPT10
import prepare_ham101_dataset as P101
import prepare_v9_multiclass as V9
import spectral_aug_3d as SPEC3D
import train_m1_unet_v8 as V8
import train_v9_wholebrain as W9
import train_v10_frontier as F10
import train_pigment101_frontier as P101T
import distill_pigment101_to_wasm as D101


# --------------------------------------------------------------------------------------
# Lazy-disk Dataset for v12 33-class (prevents host RAM OOM on 5,215 CTs)
# --------------------------------------------------------------------------------------
# Empirically verified 101-class HAM101 -> v9 33-class LUT (exact match to prepare_v9_multiclass.py)
HAM101_TO_V9_CLS33 = np.array([
    0, 1, 2, 3, 4, 5, 6, 27, 28, 27, 28, 31, 31, 31, 25, 26, 25, 26, 25, 26,
    25, 26, 25, 26, 25, 26, 25, 26, 25, 26, 32, 32, 32, 32, 32, 29, 30, 23, 24, 21,
    22, 11, 12, 23, 24, 23, 24, 23, 24, 15, 16, 23, 24, 21, 22, 23, 24, 21, 22, 23,
    24, 21, 22, 23, 24, 23, 24, 9, 10, 13, 14, 21, 22, 13, 14, 23, 24, 21, 22, 17,
    18, 21, 22, 21, 22, 7, 8, 17, 18, 15, 16, 15, 16, 21, 22, 23, 24, 23, 24, 19, 20,
], dtype=np.uint8)


class V12LazyPoolDataset(Dataset):
    def __init__(self, pool):
        self.pool = pool

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, idx):
        it = self.pool[idx]
        z = np.load(it["path"])
        m = np.array(z["m"], dtype=np.uint8)
        if "pigment101" in z.files:
            c101 = np.array(z["pigment101"], dtype=np.uint8)
            c = HAM101_TO_V9_CLS33[np.minimum(c101, 100)]
        else:
            c = np.array(z["cls33"], dtype=np.uint8)
        w = np.array(z["walls"], dtype=np.uint8)
        return m, c, w, np.float32(it["quality"]), bool(it["is_synth"])


def load_v12_lazy_items(entries, npz_dir, is_synth=False):
    items = []
    for e in entries:
        key = e["scan_id"].replace("::", "__").replace("/", "_")
        paths = glob.glob(os.path.join(npz_dir, f"synth_s*__{key}.npz")) if is_synth else [os.path.join(npz_dir, f"{key}.npz")]
        for p in sorted(paths):
            if not os.path.exists(p):
                continue
            items.append({
                "scan_id": e["scan_id"] if not is_synth else os.path.basename(p).replace(".npz", ""),
                "dataset": e["dataset"],
                "path": p,
                "quality": 0.90 if is_synth else 1.0,
                "is_synth": is_synth,
            })
    return items


def load_v12_nki_and_pseudo_lazy(synth_npz_dir, pseudo_npz_dir, seen_ids, pseudo_weight=0.80):
    nki_items = []
    if synth_npz_dir and os.path.isdir(synth_npz_dir):
        for fn in sorted(os.listdir(synth_npz_dir)):
            if fn.endswith(".npz") and fn.startswith("nki_elderly") and fn[:-4] not in seen_ids:
                nki_items.append({
                    "scan_id": fn[:-4],
                    "dataset": "nki_elderly_synth",
                    "path": os.path.join(synth_npz_dir, fn),
                    "quality": 0.90,
                    "is_synth": True,
                })
    pseudo_items = []
    if pseudo_npz_dir and os.path.isdir(pseudo_npz_dir):
        mb_fallback_dir = "data/v10_cache/mbhseg25_pseudo"
        for fn in sorted(os.listdir(pseudo_npz_dir)):
            if fn.endswith(".npz"):
                fp = os.path.join(pseudo_npz_dir, fn)
                if fn.startswith("mbhseg__"):
                    fb = os.path.join(mb_fallback_dir, fn)
                    if os.path.isfile(fb):
                        fp = fb
                    else:
                        continue
                pseudo_items.append({
                    "scan_id": fn[:-4],
                    "dataset": "mbhseg25_pseudo",
                    "path": fp,
                    "quality": float(pseudo_weight),
                    "is_synth": False,
                })
    return nki_items, pseudo_items


# --------------------------------------------------------------------------------------
# Teacher Loader (supports BOTH 33-class v12 and 101-class PIGMENT-101)
# --------------------------------------------------------------------------------------
def load_single_teacher(ckpt_path, n_cls, dev):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    in_ch = int(ck.get("in_ch", 5 if ck.get("physics_ch", False) else 3))
    phys = bool(ck.get("physics_ch", in_ch == 5))
    net = F10.FrontierUNet3D(
        family=ck["family"],
        in_ch=in_ch,
        n_cls=n_cls,
        width_mult=float(ck["width"]),
        use_mup=bool(ck.get("mup", True)),
        drop=0.0,
        qk_norm=bool(ck.get("qk_norm", False)),
        grad_ckpt=False,
    ).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    res = tuple(ck["res"])
    return net, res, phys, ck


# --------------------------------------------------------------------------------------
# SOTA Distillation Losses & Beyer Manifold Expansion / Random-Input Probing
# --------------------------------------------------------------------------------------
def standardize_logits(z, eps=1e-5):
    """Sun et al., CVPR 2024: per-voxel Z-score standardization across class dimension."""
    mu = z.mean(dim=1, keepdim=True)
    sd = z.std(dim=1, keepdim=True, unbiased=False).clamp_min(eps)
    return (z - mu) / sd


def cwd_loss_3d(s_logits, t_logits, T_cwd=2.0, pool_k=2):
    """Shu et al., ICCV 2021: Channel-Wise Knowledge Distillation (spatial softmax per foreground class)."""
    s_fg = s_logits[:, 1:].float()
    t_fg = t_logits[:, 1:].float()
    if pool_k > 1 and min(s_fg.shape[2:]) >= 32:
        s_fg = F.avg_pool3d(s_fg, pool_k)
        t_fg = F.avg_pool3d(t_fg, pool_k)
    s_flat = s_fg.flatten(2) / T_cwd  # [B, C-1, N]
    t_flat = t_fg.flatten(2) / T_cwd  # [B, C-1, N]
    log_ps = F.log_softmax(s_flat, dim=2)
    pt = F.softmax(t_flat, dim=2)
    kl_ch = F.kl_div(log_ps, pt, reduction="none").sum(dim=2)  # [B, C-1]
    return kl_ch.mean() * (T_cwd * T_cwd)


def dkd_loss_3d(s_z, t_z, T=2.0, alpha=1.0, beta=4.0, kd_w=None):
    """Zhao et al., CVPR 2022: Exact O(1)-memory closed-form Decoupled KD (TCKD + beta * NCKD)."""
    log_ps = F.log_softmax(s_z / T, dim=1)
    pt = F.softmax(t_z / T, dim=1)
    ps = log_ps.exp()
    kl_full = F.kl_div(log_ps, pt, reduction="none").sum(dim=1)  # [B, X, Y, Z]
    y_t = t_z.argmax(dim=1, keepdim=True)
    pt_t = pt.gather(1, y_t).squeeze(1).clamp(1e-6, 1.0 - 1e-6)
    ps_t = ps.gather(1, y_t).squeeze(1).clamp(1e-6, 1.0 - 1e-6)
    tckd = pt_t * (pt_t.log() - ps_t.log()) + (1.0 - pt_t) * ((1.0 - pt_t).log() - (1.0 - ps_t).log())
    nckd = (kl_full - tckd).clamp_min(0.0) / (1.0 - pt_t).clamp_min(0.08)
    dkd_vox = alpha * tckd + beta * nckd
    if kd_w is not None:
        dkd_vox = dkd_vox * kd_w
    return dkd_vox.mean() * (T * T)


def generate_ood_random_probe_3d(m_base, rng):
    """Generate randomized off-manifold 3D CT inputs for Beyer / random-input function-matching KD.

    Returns a batch of heavily randomized / synthetic 3D volumes in [0, 1] preserving intracranial scale
    so the frozen teacher produces rich, structured non-trivial probability fields everywhere.
    """
    B, C, X, Y, Z = m_base.shape
    dev = m_base.device
    out = m_base.clone()
    mode = int(rng.integers(0, 3))

    if mode == 0:
        # Mode A: Smooth multi-scale 3D random Perlin-like Gaussian fields gated by brain/head support
        # blended with weak anatomical anchor (lambda in [0.15, 0.55]) -> probes arbitrary brain textures!
        low = torch.randn((B, C, 16, 20, 12), device=dev)
        mid = torch.randn((B, C, 32, 40, 24), device=dev)
        field = 0.65 * F.interpolate(low, size=(X, Y, Z), mode="trilinear", align_corners=False) + \
                0.35 * F.interpolate(mid, size=(X, Y, Z), mode="trilinear", align_corners=False)
        field = torch.sigmoid(field * float(rng.uniform(0.8, 1.8)))
        support = (m_base[:, 0:1] > 0.02).float()
        lam = float(rng.uniform(0.15, 0.55))
        out = (lam * m_base + (1.0 - lam) * field) * support
        out = (out + torch.randn_like(out) * float(rng.uniform(0.02, 0.08))).clamp(0.0, 1.0)
    elif mode == 1:
        # Mode B: 3D Anatomical Block-Scramble + Heavy Noise & Random Gamma Warp
        # Breaks global shortcut memorization; forces student to match teacher's local+global attention!
        bx, by, bz = 16, 20, 12  # divides (128, 160, 96) evenly into 8x8x8 blocks!
        gx, gy, gz = X // bx, Y // by, Z // bz
        blocks = out.reshape(B, C, gx, bx, gy, by, gz, bz).permute(0, 2, 4, 6, 1, 3, 5, 7)
        flat_b = blocks.reshape(B, gx * gy * gz, C, bx, by, bz)
        # Swap 25%-50% of 3D patches randomly within each volume
        n_blk = gx * gy * gz
        n_swap = max(2, int(n_blk * float(rng.uniform(0.25, 0.50))))
        for bi in range(B):
            src = rng.choice(n_blk, size=n_swap, replace=False)
            dst = src.copy()
            rng.shuffle(dst)
            flat_b[bi, src] = flat_b[bi, dst]
        out = flat_b.reshape(B, gx, gy, gz, C, bx, by, bz).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(B, C, X, Y, Z)
        gamma = float(rng.uniform(0.55, 1.75))
        sigma = float(rng.uniform(0.05, 0.16))
        out = (out.clamp(1e-4, 1.0).pow(gamma) + torch.randn_like(out) * sigma).clamp(0.0, 1.0)
    else:
        # Mode C: Random 3-Way Convex Brain Superposition + Heavy Noise + Random Slab Dropout
        w1, w2, w3 = rng.dirichlet([0.7, 0.7, 0.7])
        out = float(w1) * m_base + float(w2) * m_base.roll(1, dims=0) + float(w3) * m_base.roll(2, dims=0)
        sigma = float(rng.uniform(0.04, 0.14))
        out = (out + torch.randn_like(out) * sigma).clamp(0.0, 1.0)
        if rng.random() < 0.5:
            z0 = int(rng.integers(0, Z - 20))
            z1 = min(Z, z0 + int(rng.integers(8, 24)))
            out[:, :, :, :, z0:z1] = 0.0
    return out


def apply_3d_cutmix(m_in, c_aug, w_aug, rng):
    """3D Anatomical CutMix transplanting a 25%-55% box from rolled neighbor into volume & labels."""
    B, _, X, Y, Z = m_in.shape
    if B < 2:
        return m_in, c_aug, w_aug
    rx = int(X * float(rng.uniform(0.25, 0.55)))
    ry = int(Y * float(rng.uniform(0.25, 0.55)))
    rz = int(Z * float(rng.uniform(0.25, 0.55)))
    x0 = int(rng.integers(0, max(1, X - rx + 1)))
    y0 = int(rng.integers(0, max(1, Y - ry + 1)))
    z0 = int(rng.integers(0, max(1, Z - rz + 1)))
    m_out = m_in.clone()
    c_out = c_aug.clone()
    w_out = w_aug.clone()
    m_out[:, :, x0:x0+rx, y0:y0+ry, z0:z0+rz] = m_in.roll(1, dims=0)[:, :, x0:x0+rx, y0:y0+ry, z0:z0+rz]
    c_out[:, x0:x0+rx, y0:y0+ry, z0:z0+rz] = c_aug.roll(1, dims=0)[:, x0:x0+rx, y0:y0+ry, z0:z0+rz]
    w_out[:, :, x0:x0+rx, y0:y0+ry, z0:z0+rz] = w_aug.roll(1, dims=0)[:, :, x0:x0+rx, y0:y0+ry, z0:z0+rz]
    return m_out, c_out, w_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cls", type=int, choices=(33, 101), required=True)
    ap.add_argument("--manifest", default="data/v9_splits/manifest.json")
    ap.add_argument("--real-npz-dir", default="data/v9_cache/real_paired")
    ap.add_argument("--synth-npz-dir", default="data/v12_cache/synth_ct_v3")
    ap.add_argument("--pseudo-npz-dir", default="")
    ap.add_argument("--lbl-real-dir", default="data/pigment101_cache/real_paired")
    ap.add_argument("--lbl-mri-dir", default="data/pigment101_cache/mri_only")
    ap.add_argument("--lbl-nki-dir", default="data/pigment101_cache/nki_mri_only")
    ap.add_argument("--pseudo-raw-m-dir", default="data/v10_cache/mbhseg25_raw_m")
    ap.add_argument("--datasets", default="isles24,sunyatsen,synthrad2023")
    ap.add_argument("--teacher", required=True, help="Path to ONE single standalone FrontierUNet3D checkpoint")
    ap.add_argument("--arch", choices=("v8_hybrid_attn", "v8_hyb", "frontier_cpu_14m"), default="v8_hybrid_attn")
    ap.add_argument("--init-ckpt", default="", help="Optional student core warm-start checkpoint")
    ap.add_argument("--opt", choices=("muon", "normuon", "adamw"), default="muon")
    ap.add_argument("--lr", type=float, default=0.006)
    ap.add_argument("--soft-w", type=float, default=0.55)
    ap.add_argument("--temp", type=float, default=1.5)
    # Orthogonal SOTA Distillation Ablation Knobs
    ap.add_argument("--view-mode", choices=("clean_noisy", "consistent"), default="clean_noisy",
                    help="Beyer et al. CVPR'22: consistent=teacher&student see EXACT SAME augmented CT")
    ap.add_argument("--mixup-prob", type=float, default=0.0, help="3D Volume MixUp prob (100% pure soft KD)")
    ap.add_argument("--cutmix-prob", type=float, default=0.0, help="3D Anatomical CutMix prob (consistent input+GT)")
    ap.add_argument("--ood-noise-prob", type=float, default=0.0, help="Random-input / OOD noise probe prob (100% pure soft KD)")
    ap.add_argument("--logit-std", action="store_true", help="Sun et al. CVPR'24 Logit Standardization before KL/DKD")
    ap.add_argument("--cwd-w", type=float, default=0.0, help="Shu et al. ICCV'21 Channel-Wise KD weight")
    ap.add_argument("--cwd-temp", type=float, default=2.0, help="Temperature for Channel-Wise KD")
    ap.add_argument("--dkd-w", type=float, default=0.0, help="Zhao et al. CVPR'22 Decoupled KD weight (replaces raw KL when >0)")
    ap.add_argument("--dkd-beta", type=float, default=4.0, help="DKD non-target dark knowledge multiplier beta")
    ap.add_argument("--ms-ds-w", type=float, default=0.0, help="Multi-Scale Deep-Supervision decoder CWD weight (ds32<-ds2, ds16<-ds3)")
    ap.add_argument("--freeze-ood-bn", action="store_true", help="Freeze BatchNorm running stats on MixUp/OOD-noise batches so synthetic noise never pollutes eval BN stats!")
    ap.add_argument("--spectral-aug-epochs", type=int, default=80, help="CryoDINO spectral aug for first N epochs (0=off)")
    ap.add_argument("--synth-frac", type=float, default=0.35)
    ap.add_argument("--pseudo-frac", type=float, default=0.30)
    ap.add_argument("--pseudo-weight", type=float, default=0.80)
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=6001)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    n_cls = int(a.n_cls)
    is_101 = (n_cls == 101)
    if not a.pseudo_npz_dir:
        a.pseudo_npz_dir = "data/pigment101_cache/mbhseg25_pseudo" if is_101 else "data/v10_cache/mbhseg25_pseudo"

    ds_list = tuple(d.strip() for d in a.datasets.split(",") if d.strip())
    tr_entries = LG.load_split(a.manifest, datasets=ds_list, splits=("train",), caller="distill_frontier_lab")
    va_entries = LG.load_split(a.manifest, datasets=ds_list, splits=("val",), caller="distill_frontier_lab")
    LG.assert_disjoint(tr_entries, va_entries)

    t_load = time.time()
    if is_101:
        tr_real = P101T.load_real_pigment101_items(tr_entries, a.real_npz_dir, a.lbl_real_dir, lazy=True)
        va_real = P101T.load_real_pigment101_items(va_entries, a.real_npz_dir, a.lbl_real_dir, lazy=False)
        tr_synth = P101T.load_synth_pigment101_items(a.manifest, a.synth_npz_dir, a.lbl_mri_dir, a.lbl_nki_dir, lazy=True) if (a.synth_npz_dir and a.synth_frac > 0) else []
        tr_pseudo = P101T.load_pseudo_pigment101_items(a.pseudo_npz_dir, a.pseudo_weight, raw_m_dir=a.pseudo_raw_m_dir, lazy=True) if (a.pseudo_npz_dir and a.pseudo_frac > 0) else []
        flip_idx = P101T.FLIP_IDX
        cls_weights = P101T.CLASS_WEIGHTS_PIGMENT101
    else:
        tr_real = load_v12_lazy_items(tr_entries, a.real_npz_dir, is_synth=False)
        va_real = W9.load_cohort_items(va_entries, a.real_npz_dir, is_synth=False)
        tr_synth = []
        if a.synth_npz_dir and os.path.isdir(a.synth_npz_dir) and a.synth_frac > 0:
            mri_tr = LG.load_split(a.manifest, datasets=("mindboggle101", "ixi"), splits=("train",), caller="distill_lab_v12_synth")
            tr_synth = load_v12_lazy_items(mri_tr, a.synth_npz_dir, is_synth=True)
            seen = set(it["scan_id"] for it in tr_synth)
            nki_it, _ = load_v12_nki_and_pseudo_lazy(a.synth_npz_dir, "", seen, a.pseudo_weight)
            tr_synth.extend(nki_it)
        tr_pseudo = []
        if a.pseudo_npz_dir and os.path.isdir(a.pseudo_npz_dir) and a.pseudo_frac > 0:
            _, tr_pseudo = load_v12_nki_and_pseudo_lazy("", a.pseudo_npz_dir, set(), a.pseudo_weight)
        flip_idx = W9.FLIP_IDX
        cls_weights = W9.CLASS_WEIGHTS

    real_by_ds = defaultdict(list)
    for it in tr_real:
        real_by_ds[it["dataset"]].append(it)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    teacher, t_res, t_phys, t_meta = load_single_teacher(a.teacher, n_cls, dev)
    t_need_res = (tuple(t_res) != tuple(W9.MASTER))
    need_t_extra = (a.ms_ds_w > 0.0)

    is_frontier_cpu = (a.arch == "frontier_cpu_14m")
    if is_frontier_cpu:
        ops, taps = None, None
        net = F10.FrontierUNet3D(family="resenc_ms", in_ch=5, n_cls=n_cls, width_mult=0.5, use_mup=True, drop=0.03, qk_norm=False, grad_ckpt=False).to(dev)
        if a.init_ckpt and os.path.isfile(a.init_ckpt):
            ick = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
            sd = {k: v for k, v in ick["state"].items() if k in net.state_dict() and v.shape == net.state_dict()[k].shape}
            net.load_state_dict(sd, strict=False)
            print(f"Warm-started frontier_cpu_14m ({len(sd)}/{len(net.state_dict())} tensors) from {a.init_ckpt}", flush=True)
        ema = F10.FrontierUNet3D(family="resenc_ms", in_ch=5, n_cls=n_cls, width_mult=0.5, use_mup=True, drop=0.0, qk_norm=False, grad_ckpt=False).to(dev)
        ema.load_state_dict(net.state_dict())
        n_student_params = sum(p.numel() for p in net.parameters())
    else:
        ops, taps = V8.build_ops(arch=a.arch, in_ch=3, act_code=V8.ACT_LRELU, use_mirror=True, use_se=True, use_tri=True, n_cls=n_cls)
        net = W9.M1NetV9(ops, taps=taps, n_cls=n_cls, use_ds=True, use_walls=True).to(dev)
        if a.init_ckpt and os.path.isfile(a.init_ckpt):
            ick = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
            net.core.load_state_dict(ick["state"])
            print(f"Warm-started student core from {a.init_ckpt}", flush=True)
        ema = W9.M1NetV9(ops, taps=taps, n_cls=n_cls, use_ds=False, use_walls=False).to(dev)
        ema.core.load_state_dict(net.core.state_dict())
        n_student_params = sum(p.numel() for p in net.core.parameters())

    print(
        f"FRONTIER KD LAB (n_cls={n_cls}, {time.time()-t_load:.1f}s): "
        f"teacher={os.path.basename(os.path.dirname(a.teacher))}/{os.path.basename(a.teacher)} "
        f"[{t_meta['family']} w={t_meta['width']}x res={t_res} {t_meta.get('n_params',0)/1e6:.1f}M] -> "
        f"student={a.arch} ({n_student_params/1e6:.2f}M) | "
        f"real={len(tr_real)} synth={len(tr_synth)} pseudo={len(tr_pseudo)} val={len(va_real)}\n"
        f"  ABLATION CONFIG: view={a.view_mode} mixup={a.mixup_prob} cutmix={a.cutmix_prob} ood_noise={a.ood_noise_prob} "
        f"logit_std={a.logit_std} cwd_w={a.cwd_w}(T={a.cwd_temp}) dkd_w={a.dkd_w}(b={a.dkd_beta}) ms_ds_w={a.ms_ds_w} "
        f"soft_w={a.soft_w} T={a.temp} spec_ep={a.spectral_aug_epochs} opt={a.opt} lr={a.lr} ep={a.epochs} seed={a.seed}",
        flush=True,
    )

    if a.opt in ("muon", "normuon"):
        opt = OPT10.build_v10_optimizer(net, a.opt, lr=a.lr, weight_decay=(0.01 if is_frontier_cpu else 2e-4), width_mult=(0.5 if is_frontier_cpu else 1.0), use_mup=is_frontier_cpu)
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=2e-4)

    wu = 4 if a.init_ckpt else 8
    def lr_lam(e):
        if e < wu:
            return float(e + 1) / float(wu)
        p = float(e - wu) / float(max(a.epochs - wu, 1))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)

    cls_w_t = torch.tensor(cls_weights, dtype=torch.float32, device=dev)
    hier_map_t = torch.tensor(P101T.HIER10_MAP, dtype=torch.long, device=dev) if is_101 else None
    cw_fg = cls_w_t[1:] / cls_w_t[1:].sum()
    flip_idx_gpu = flip_idx.to(dev)
    os.makedirs(a.out_dir, exist_ok=True)
    best_score = -1.0
    t0 = time.time()

    n_real_ep = len(tr_real)
    real_frac = max(0.10, 1.0 - (a.synth_frac if tr_synth else 0.0) - (a.pseudo_frac if tr_pseudo else 0.0))
    n_synth_ep = min(len(tr_synth), int(round(n_real_ep * a.synth_frac / real_frac))) if (tr_synth and a.synth_frac > 0) else 0
    n_pseudo_ep = min(len(tr_pseudo), int(round(n_real_ep * a.pseudo_frac / real_frac))) if (tr_pseudo and a.pseudo_frac > 0) else 0
    T = float(a.temp)

    if (not is_101) and a.init_ckpt:
        val0 = F10.evaluate_v10_val(ema, va_real, W9.MASTER, dev, flip_idx_gpu, use_tta=False, physics_ch=True) if is_frontier_cpu else W9.evaluate_val(ema, va_real, dev, flip_idx_gpu)
        best_score = val0["m1_cohort_balanced"]
        co0 = " ".join(f"{k}={v:.4f}" for k, v in val0["by_cohort"].items() if "_" not in k)
        print(f"ep   0/{a.epochs}     0s (init) | VAL M1={val0['m1_full']:.4f} (bal={best_score:.4f} p10={val0['m1_p10']:.4f}) BA4={val0.get('ba4_post',0):.4f} Mac32={val0.get('macro32',0):.4f} | {co0}", flush=True)

    for ep in range(1, a.epochs + 1):
        net.train()
        per_ds = max(1, n_real_ep // max(len(real_by_ds), 1))
        pool = []
        for _, lst in sorted(real_by_ds.items()):
            idxs = rng.choice(len(lst), size=per_ds, replace=(per_ds > len(lst)))
            pool.extend(lst[i] for i in idxs)
        if n_synth_ep > 0:
            pool.extend(tr_synth[i] for i in rng.choice(len(tr_synth), size=n_synth_ep, replace=False))
        if n_pseudo_ep > 0:
            pool.extend(tr_pseudo[i] for i in rng.choice(len(tr_pseudo), size=n_pseudo_ep, replace=False))
        rng.shuffle(pool)

        ds_obj = P101T.PigmentPoolDataset(pool) if is_101 else V12LazyPoolDataset(pool)
        loader = DataLoader(
            ds_obj,
            batch_size=a.batch,
            shuffle=False,
            drop_last=True,
            num_workers=max(1, a.num_workers),
            pin_memory=(dev.type == "cuda"),
            prefetch_factor=2,
        )

        tot_loss, n_steps, n_ood, n_mix, n_cut = 0.0, 0, 0, 0, 0
        for m_b, c_b, w_b, sw_b, synth_b in loader:
            m_raw = m_b.to(dev, non_blocking=True).float() / 255.0
            c_raw = c_b.to(dev, non_blocking=True).unsqueeze(1).float()
            w_raw = w_b.to(dev, non_blocking=True).float() / 255.0
            sw = sw_b.to(dev, non_blocking=True).float()
            has_synth = bool(synth_b.any().item())

            grid, flips = W9.build_affine_grid_3d(m_raw.shape[0], W9.MASTER, dev, rng, aug=True)
            m_clean = F.grid_sample(m_raw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            c_aug = F.grid_sample(c_raw, grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(1).long()
            w_aug = F.grid_sample(w_raw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            for bi, fl in enumerate(flips):
                if fl:
                    c_aug[bi] = flip_idx_gpu[c_aug[bi]]

            # Intensity + optional CryoDINO spectral perturbation
            m_pert = W9.augment_intensity_ct(m_clean, rng, is_synth=has_synth)
            if a.spectral_aug_epochs > 0 and ep <= a.spectral_aug_epochs:
                m_pert = SPEC3D.spectral_radial_perturb_3d(m_pert, rng, prob=0.4, gain_range=(0.80, 1.25))

            # Decide consistent view vs clean_noisy + Beyer MixUp / CutMix / Random-Input OOD probing
            is_pure_soft = False
            u = float(rng.random())
            if a.ood_noise_prob > 0.0 and u < a.ood_noise_prob:
                # Random-Input / OOD Noise Manifold Probing (BOTH teacher & student see exact same OOD probe!)
                m_t_base = generate_ood_random_probe_3d(m_clean, rng)
                m_s_base = m_t_base
                is_pure_soft = True
                n_ood += 1
            elif a.mixup_prob > 0.0 and u < (a.ood_noise_prob + a.mixup_prob) and m_clean.shape[0] >= 2:
                # 3D Volume MixUp (Beyer CVPR'22 Function Matching: BOTH teacher & student see exact same blend!)
                lam = float(rng.beta(0.4, 0.4))
                base_src = m_pert if a.view_mode == "consistent" else m_clean
                m_mix = lam * base_src + (1.0 - lam) * base_src.roll(1, dims=0)
                m_t_base = m_mix
                m_s_base = m_mix if a.view_mode == "consistent" else (lam * m_pert + (1.0 - lam) * m_pert.roll(1, dims=0))
                is_pure_soft = True
                n_mix += 1
            elif a.cutmix_prob > 0.0 and u < (a.ood_noise_prob + a.mixup_prob + a.cutmix_prob) and m_clean.shape[0] >= 2:
                # 3D Anatomical CutMix (exact labels + consistent chimeric CT!)
                if a.view_mode == "consistent":
                    m_cm, c_aug, w_aug = apply_3d_cutmix(m_pert, c_aug, w_aug, rng)
                    m_t_base = m_cm
                    m_s_base = m_cm
                else:
                    m_cm, c_aug, w_aug = apply_3d_cutmix(m_clean, c_aug, w_aug, rng)
                    m_t_base = m_cm
                    m_s_base = W9.augment_intensity_ct(m_cm, rng, is_synth=has_synth)
                n_cut += 1
            else:
                if a.view_mode == "consistent":
                    m_t_base = m_pert
                    m_s_base = m_pert
                else:
                    m_t_base = m_clean
                    m_s_base = m_pert

            # Frozen single teacher forward pass
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                m_t = F.interpolate(m_t_base, size=t_res, mode="trilinear", align_corners=False) if t_need_res else m_t_base
                x_t = F10.build_input_channels(m_t, physics_ch=t_phys)
                if need_t_extra:
                    t_logits, t_extra = teacher(x_t, return_extra=True)
                else:
                    t_logits = teacher(x_t, return_extra=False)
                    t_extra = None
                t_logits = t_logits.float()
                if t_need_res:
                    t_logits = F.interpolate(t_logits, size=W9.MASTER, mode="trilinear", align_corners=False)
                t_probs_1 = F.softmax(t_logits, dim=1)
                t_z = standardize_logits(t_logits) if a.logit_std else t_logits
                t_probs_T = F.softmax(t_z / T, dim=1)
                y_teacher = t_logits.argmax(dim=1)
                kd_w = torch.where((y_teacher >= 1) & (y_teacher <= 6), 2.5, torch.where(y_teacher > 0, 1.5, 0.25))

            x_student = F10.build_input_channels(m_s_base, physics_ch=is_frontier_cpu)

            opt.zero_grad(set_to_none=True)
            # Freeze BatchNorm running_mean/running_var updates on pure-OOD / MixUp batches so synthetic noise never pollutes eval BN stats!
            bn_saved = []
            if a.freeze_ood_bn and is_pure_soft:
                for m_mod in net.modules():
                    if isinstance(m_mod, (torch.nn.BatchNorm3d, torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
                        bn_saved.append((m_mod, m_mod.momentum))
                        m_mod.momentum = 0.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits_s, extra = net(x_student, return_extra=True)
                if bn_saved:
                    for m_mod, old_mom in bn_saved:
                        m_mod.momentum = old_mom
                ls_f = logits_s.float()
                s_z = standardize_logits(ls_f) if a.logit_std else ls_f

                # 1. Voxel-wise KD: either DKD (Zhao CVPR'22) or standard KL (with optional Sun CVPR'24 Logit Std)
                if a.dkd_w > 0.0:
                    l_vox_kd = dkd_loss_3d(s_z, t_z, T=T, alpha=1.0, beta=a.dkd_beta, kd_w=kd_w)
                else:
                    log_ps_T = F.log_softmax(s_z / T, dim=1)
                    kl_vox = F.kl_div(log_ps_T, t_probs_T, reduction="none").sum(dim=1)
                    l_vox_kd = (kl_vox * kd_w).mean() * (T * T)

                # 2. Calibrated foreground Soft Dice matching against teacher probs
                ps_1 = F.softmax(ls_f, dim=1)
                inter = (ps_1[:, 1:] * t_probs_1[:, 1:]).sum(dim=(2, 3, 4))
                den = ps_1[:, 1:].sum(dim=(2, 3, 4)) + t_probs_1[:, 1:].sum(dim=(2, 3, 4)) + 1.0
                l_sdice = ((1.0 - (2.0 * inter + 1.0) / den) * cw_fg[None]).sum(dim=1).mean()

                pml, pmr = ps_1[:, 1] + ps_1[:, 3], ps_1[:, 2] + ps_1[:, 4]
                tml, tmr = t_probs_1[:, 1] + t_probs_1[:, 3], t_probs_1[:, 2] + t_probs_1[:, 4]
                dl = 1.0 - (2.0 * (pml * tml).sum((1, 2, 3)) + 1.0) / (pml.sum((1, 2, 3)) + tml.sum((1, 2, 3)) + 1.0)
                dr = 1.0 - (2.0 * (pmr * tmr).sum((1, 2, 3)) + 1.0) / (pmr.sum((1, 2, 3)) + tmr.sum((1, 2, 3)) + 1.0)

                if is_101:
                    l_soft = (a.dkd_w if a.dkd_w > 0.0 else 0.45) * l_vox_kd + 0.85 * l_sdice + 0.55 * (0.5 * (dl + dr)).mean()
                else:
                    l_soft = (a.dkd_w if a.dkd_w > 0.0 else 0.45) * l_vox_kd + 0.65 * l_sdice + 0.80 * (0.5 * (dl + dr)).mean()

                # 3. Optional Channel-Wise KD (Shu ICCV'21: spatial softmax per foreground class)
                if a.cwd_w > 0.0:
                    l_soft = l_soft + a.cwd_w * cwd_loss_3d(s_z, t_z, T_cwd=a.cwd_temp, pool_k=2)

                # 4. Optional Multi-Scale Deep-Supervision Decoder CWD (zero inference overhead!)
                if a.ms_ds_w > 0.0 and t_extra is not None:
                    l_ms = 0.0
                    n_ms = 0
                    # Student ds32 (1/4) <- Teacher ds2 (1/4)
                    s_d4 = extra.get("ds32", extra.get("ds2"))
                    if s_d4 is not None and "ds2" in t_extra:
                        td4 = t_extra["ds2"].float()
                        if td4.shape[2:] != s_d4.shape[2:]:
                            td4 = F.interpolate(td4, size=s_d4.shape[2:], mode="trilinear", align_corners=False)
                        l_ms = l_ms + cwd_loss_3d(s_d4, td4, T_cwd=a.cwd_temp, pool_k=1)
                        n_ms += 1
                    # Student ds16 (1/8) <- Teacher ds3 (1/8)
                    s_d8 = extra.get("ds16", extra.get("ds3"))
                    if s_d8 is not None and "ds3" in t_extra:
                        td8 = t_extra["ds3"].float()
                        if td8.shape[2:] != s_d8.shape[2:]:
                            td8 = F.interpolate(td8, size=s_d8.shape[2:], mode="trilinear", align_corners=False)
                        l_ms = l_ms + cwd_loss_3d(s_d8, td8, T_cwd=a.cwd_temp, pool_k=1)
                        n_ms += 1
                    if n_ms > 0:
                        l_soft = l_soft + a.ms_ds_w * (l_ms / float(n_ms))

                if is_pure_soft:
                    # Pure Beyer / Random-Input teacher function matching (zero invalid hard labels!)
                    loss = l_soft
                else:
                    if is_101:
                        l_hard = P101T.pigment101_loss(
                            logits_s, c_aug, w_aug, extra, cls_w_t, sw,
                            boundary_loss=False, hier_loss=True, hier_map_t=hier_map_t,
                        )
                    else:
                        l_hard = W9.v9_composite_loss(logits_s, c_aug, w_aug, extra, cls_w_t, sw)
                    loss = (1.0 - a.soft_w) * l_hard + a.soft_w * l_soft

            if not torch.isfinite(loss) or loss.item() > 35.0:
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

            decay = 0.992 if a.init_ckpt else min(0.996, (ep * 20.0) / (ep * 20.0 + 10.0))
            ema_mod = ema if is_frontier_cpu else ema.core
            src_mod = net if is_frontier_cpu else net.core
            with torch.no_grad():
                for pe, pn in zip(ema_mod.parameters(), src_mod.parameters()):
                    pe.mul_(decay).add_(pn, alpha=1.0 - decay)
                for be, bn in zip(ema_mod.buffers(), src_mod.buffers()):
                    be.copy_(bn)
            tot_loss += float(loss.item())
            n_steps += 1
        sched.step()

        if ep % a.eval_every == 0 or ep == a.epochs:
            if is_101:
                val_m = D101.evaluate_wasm_student_val(ema, va_real, dev, flip_idx_gpu, use_tta=False, physics_ch=is_frontier_cpu)
                score = val_m["mac100_cohort_balanced"]
                m1_bal = val_m["m1_cohort_balanced"]
                g = val_m["groups"]
                co_str = " ".join(f"{k}={v:.4f}" for k, v in val_m["by_cohort_mac100"].items())
                print(
                    f"ep {ep:3d}/{a.epochs} {time.time()-t0:5.0f}s loss={tot_loss/max(n_steps,1):.4f} "
                    f"(m={n_mix}/c={n_cut}/o={n_ood}) | "
                    f"VAL(SV) Mac100={score:.4f} (all={val_m['mac100_mean_class']:.4f} p10={val_m['mac100_p10']:.4f}) "
                    f"M1={m1_bal:.4f} BA4={g['BA4']:.4f} S1={g['S1']:.4f} "
                    f"V3={g['Vent3']:.4f} V4={g['Vent4']:.4f} BS={g['Brainstem']:.4f} "
                    f"Broca={g['Broca']:.4f} Wern={g['Wernicke']:.4f} | {co_str}",
                    flush=True,
                )
                if score > best_score:
                    best_score = score
                    if is_frontier_cpu:
                        p_out = os.path.join(a.out_dir, "pigment101_cpu14m_f16.pt")
                        torch.save({
                            "state": {k: (v.to(torch.float16) if torch.is_floating_point(v) else v) for k, v in ema.state_dict().items()},
                            "model_name": "PIGMENT-101-CPU-14M",
                            "family": "resenc_ms", "width": 0.5, "res": W9.MASTER,
                            "in_ch": 5, "physics_ch": True, "n_cls": n_cls, "mup": True, "qk_norm": False,
                            "n_params": n_student_params, "val_sv": val_m, "ep": ep, "distilled_from": a.teacher,
                        }, p_out)
                        sz_b = os.path.getsize(p_out)
                    else:
                        torch.save({
                            "state": ema.core.state_dict(), "ops": ops, "taps": taps,
                            "n_cls": n_cls, "gm_ch": True, "in_ch": 3,
                            "val_sv": val_m, "ep": ep, "distilled_from": a.teacher,
                        }, os.path.join(a.out_dir, "pigment101_wasm_best.pt"))
                        sz_b = W9.export_m1u3_v4_ncls(ema.core, os.path.join(a.out_dir, "pigment101_wasm_f16.bin"), in_ch=3, gm_ch=True, n_cls=n_cls)
                    with open(os.path.join(a.out_dir, "val_metrics.json"), "w") as f:
                        json.dump({
                            "best_ep": ep, "best_mac100_sv": best_score, "m1_sv": m1_bal,
                            "bin_bytes": sz_b, "teacher": a.teacher, "config": vars(a), "val_sv": val_m,
                        }, f, indent=2)
            else:
                val_m = (
                    F10.evaluate_v10_val(ema, va_real, W9.MASTER, dev, flip_idx_gpu, use_tta=False, physics_ch=True)
                    if is_frontier_cpu
                    else W9.evaluate_val(ema, va_real, dev, flip_idx_gpu)
                )
                score = val_m["m1_cohort_balanced"]
                co_str = " ".join(f"{k}={v:.4f}" for k, v in val_m["by_cohort"].items() if "_" not in k)
                print(
                    f"ep {ep:3d}/{a.epochs} {time.time()-t0:5.0f}s loss={tot_loss/max(n_steps,1):.4f} "
                    f"(m={n_mix}/c={n_cut}/o={n_ood}) | "
                    f"VAL M1={val_m['m1_full']:.4f} (bal={score:.4f} p10={val_m['m1_p10']:.4f}) "
                    f"BA4={val_m.get('ba4_post',0):.4f} S1={val_m.get('s1',0):.4f} "
                    f"Broca={val_m.get('broca',0):.4f} Wern={val_m.get('wernicke',0):.4f} "
                    f"Vent={val_m.get('latvent',0):.4f} Mac32={val_m.get('macro32',0):.4f} | {co_str}",
                    flush=True,
                )
                if score > best_score:
                    best_score = score
                    if is_frontier_cpu:
                        p_out = os.path.join(a.out_dir, "pigment33_cpu14m_f16.pt")
                        torch.save({
                            "state": {k: (v.to(torch.float16) if torch.is_floating_point(v) else v) for k, v in ema.state_dict().items()},
                            "model_name": "PIGMENT-33-CPU-14M",
                            "family": "resenc_ms", "width": 0.5, "res": W9.MASTER,
                            "in_ch": 5, "physics_ch": True, "n_cls": n_cls, "mup": True, "qk_norm": False,
                            "n_params": n_student_params, "val": val_m, "ep": ep, "distilled_from": a.teacher,
                        }, p_out)
                        sz_b = os.path.getsize(p_out)
                    else:
                        torch.save({
                            "state": ema.core.state_dict(), "ops": ops, "taps": taps,
                            "n_cls": n_cls, "gm_ch": True, "in_ch": 3,
                            "val": val_m, "ep": ep, "distilled_from": a.teacher,
                        }, os.path.join(a.out_dir, "m1_v12_best.pt"))
                        sz_b = W9.export_m1u3_v4_ncls(ema.core, os.path.join(a.out_dir, "m1_v12_f16.bin"), in_ch=3, gm_ch=True, n_cls=n_cls)
                    with open(os.path.join(a.out_dir, "val_metrics.json"), "w") as f:
                        json.dump({
                            "best_ep": ep, "best_val_bal": best_score, "macro32": val_m.get("macro32", 0.0),
                            "bin_bytes": sz_b, "teacher": a.teacher, "config": vars(a), "val": val_m,
                        }, f, indent=2)

    print(f"DISTILL_FRONTIER_LAB_DONE {time.time()-t0:.0f}s | n_cls={n_cls} best_val={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
