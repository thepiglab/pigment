#!/usr/bin/env python3
"""PIGMENT-101 (UF PIG Lab Head CT Full-Brain Segmentation): 101-Class Whole-Brain Atlas Trainer (Zero-Leakage).

Applies ALL winning recipes discovered in v10/v11 to full 101-class brain anatomy (1 BG + 100 structures):
  - All 4 ventricles separated (LatVent L/R, InfLatVent L/R, 3rd Ventricle, 4th Ventricle, Subarachnoid CSF)
  - All 16 subcortical deep gray nuclei separated L/R (Thalamus, Caudate, Putamen, Pallidum, Hippocampus,
    Amygdala, Accumbens, VentralDC)
  - Brainstem + Cerebellum WM/Cortex L/R + Cerebral WM L/R
  - M1_post (BA4) + M1_ant + S1 solid gyral crowns (exact IDs 1..6 matching Rust/WASM m1.rs!)
  - All 64 remaining Desikan-Killiany cortical gyri individually separated L/R

Architecture & Training:
  - FrontierUNet3D (`unified_ms_attn` default): DualPhysicsStem + 5-ch CT Physics + Multi-Scale 3D ResEnc
    + QK-Norm Global 3D MHSA + Bilateral Mirror Fusion + SE + Multi-Scale Deep Supervision
  - Exact muP width scaling (`0.5x` 14M -> `3.0x` 514M) with built-in `--coord-check`
  - Frontier Optimizers (`muon` Muon3D Newton-Schulz, `soap`, `adamw`) via `optimizers_v10.py`
  - Exact memory-efficient 101-class Soft Dice via `gather` + out-of-place `scatter_add` (ZERO 101-ch one_hot!)
  - 3D boundary-weighted focal CE + clinical landmark Dice + sulcal wall supervision
  - Strictly zero-leak: trains on immutable TRAIN (`466` real + `2,826` 3-style MRI2CT-v2 + optional MBH-Seg pseudo),
    selects strictly on immutable VAL (`107` real paired scans); LOCKED_TEST is NEVER accessed!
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
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leakage_guard as LG
import optimizers_v10 as OPT10
import prepare_ham101_dataset as P101
import spectral_aug_3d as SPEC3D
import train_v9_wholebrain as W9
import train_v10_frontier as F10

N_CLS = P101.NUM_CLS_HAM101
CLASS_NAMES = P101.CLASS_NAMES_HAM101
PIGMENT_GROUPS = P101.HAM_GROUPS
FLIP_IDX = torch.tensor(P101.FLIP_HAM101, dtype=torch.long)


def build_pigment101_class_weights():
    w = [1.20] * N_CLS
    w[0] = 0.15  # BG
    # M1 / BA4 / S1
    w[1] = w[2] = 2.80   # M1_post (BA4)
    w[3] = w[4] = 2.20   # M1_ant
    w[5] = w[6] = 2.00   # S1
    # All 4 Ventricles + CSF
    w[7] = w[8] = 1.50   # LatVent L/R
    w[9] = w[10] = 2.20  # InfLatVent L/R (tiny temporal horns)
    w[11] = 2.50         # Third Ventricle (tiny midline)
    w[12] = 2.40         # Fourth Ventricle (posterior fossa)
    w[13] = 1.10         # Subarachnoid CSF
    # Deep Gray Matter Nuclei (16)
    for c in range(14, 22):
        w[c] = 1.65      # Thalamus, Caudate, Putamen, Pallidum
    w[22] = w[23] = 2.00 # Hippocampus
    w[24] = w[25] = 2.20 # Amygdala (tiny)
    w[26] = w[27] = 2.00 # Accumbens (tiny)
    w[28] = w[29] = 1.55 # VentralDC
    # Brainstem & Cerebellum & WM
    w[30] = 1.65         # Brainstem
    for c in (31, 32, 33, 34):
        w[c] = 1.25      # Cerebellum WM & Cortex
    w[35] = w[36] = 0.90 # Cerebral WM
    # Eloquent cortical landmarks
    for c in (69, 70, 73, 74):
        w[c] = 1.75      # Broca (ParsOpercularis + ParsTriangularis)
    for c in (49, 50, 89, 90, 91, 92):
        w[c] = 1.60      # Wernicke (STG + Supramarginal + InferiorParietal)
    for c in (75, 76, 97, 98, 99, 100):
        w[c] = 1.60      # V1 Visual, A1 Heschl, Insula
    return w


CLASS_WEIGHTS_PIGMENT101 = build_pigment101_class_weights()
LANDMARK_CIDS = [1, 2, 5, 6, 11, 12, 14, 15, 22, 23, 24, 25, 30, 69, 70, 73, 74, 89, 90, 99, 100]
LANDMARK_FG_IDX = [c - 1 for c in LANDMARK_CIDS]

# Deterministic 101 -> 10 anatomical super-compartment map for zero-cost Hierarchical Marginal Dice!
# 0=BG, 1=Sensorimotor(M1+S1), 2=All4Ventricles, 3=CSF, 4=All16DeepGM, 5=Brainstem, 6=Cerebellum,
# 7=CerebralWM, 8=Frontal+Insula Cortex, 9=Temp+Pariet+Occip Cortex
_FRONTAL_INSULA_CIDS = {39, 40, 41, 42, 57, 58, 61, 62, 67, 68, 69, 70, 71, 72, 73, 74, 81, 82, 83, 84, 85, 86, 93, 94, 99, 100}


def _build_hier10_map():
    m = [0] * N_CLS
    for c in range(1, 7):
        m[c] = 1
    for c in range(7, 13):
        m[c] = 2
    m[13] = 3
    for c in range(14, 30):
        m[c] = 4
    m[30] = 5
    for c in range(31, 35):
        m[c] = 6
    for c in (35, 36):
        m[c] = 7
    for c in range(37, N_CLS):
        m[c] = 8 if c in _FRONTAL_INSULA_CIDS else 9
    return m


HIER10_MAP = _build_hier10_map()
N_HIER10 = 10


def pigment101_loss(logits, cls_tgt, walls_tgt, extra, cls_w_t, sample_w, boundary_loss=True, hier_loss=False, hier_map_t=None):
    """Memory-efficient 101-class CE + Exact Scatter Soft Dice + M1 + Optional Hierarchical Marginal Dice + Walls + DS.

    ZERO dense `[B, 101, X, Y, Z]` one-hot allocation -> fits 160^3 & Native 1.0 mm comfortably!
    When `hier_loss=True`, uses un-dampened boundary CE (NO focal dampening starvation!) + 10-compartment
    hierarchical marginal probability Soft Dice via zero-cost scatter aggregation!
    """
    logits_f = logits.float()
    ce_vox = F.cross_entropy(logits_f, cls_tgt, weight=cls_w_t, reduction="none")
    if hier_loss:
        # Un-dampened boundary-weighted CE (no focal starvation!)
        c_f = cls_tgt.unsqueeze(1).float()
        is_bnd = (F.max_pool3d(c_f, 3, stride=1, padding=1) != -F.max_pool3d(-c_f, 3, stride=1, padding=1)).squeeze(1).float()
        bnd_w = 1.0 + 0.8 * is_bnd
        l_ce = (((ce_vox * bnd_w).mean(dim=(1, 2, 3)) / (bnd_w.mean(dim=(1, 2, 3)) + 1e-6)) * sample_w).mean()
    elif boundary_loss:
        c_f = cls_tgt.unsqueeze(1).float()
        is_bnd = (F.max_pool3d(c_f, 3, stride=1, padding=1) != -F.max_pool3d(-c_f, 3, stride=1, padding=1)).squeeze(1).float()
        bnd_w = 1.0 + 1.5 * is_bnd
        with torch.no_grad():
            pt = torch.exp(-F.cross_entropy(logits_f, cls_tgt, reduction="none")).clamp(1e-4, 1.0)
            foc_w = (1.0 - pt).pow(0.75)
        l_ce = (((ce_vox * bnd_w * foc_w).mean(dim=(1, 2, 3)) / (bnd_w.mean(dim=(1, 2, 3)) + 1e-6)) * sample_w).mean()
    else:
        l_ce = (ce_vox.mean(dim=(1, 2, 3)) * sample_w).mean()

    probs = F.softmax(logits_f, dim=1)
    B, C = probs.shape[0], probs.shape[1]
    cls_flat = cls_tgt.reshape(B, -1)
    p_gt = probs.gather(1, cls_tgt.unsqueeze(1)).squeeze(1).reshape(B, -1)
    inter = torch.zeros((B, C), device=probs.device, dtype=torch.float32).scatter_add(1, cls_flat, p_gt)
    with torch.no_grad():
        tgt_sum = torch.zeros((B, C), device=probs.device, dtype=torch.float32).scatter_add(1, cls_flat, torch.ones_like(p_gt))
    pred_sum = probs.sum(dim=(2, 3, 4))

    dice_fg = (2.0 * inter[:, 1:] + 1.0) / (pred_sum[:, 1:] + tgt_sum[:, 1:] + 1.0)
    cw_fg = cls_w_t[1:] / cls_w_t[1:].sum()
    l_dice100 = (((1.0 - dice_fg) * cw_fg[None]).sum(dim=1) * sample_w).mean()

    pml = probs[:, 1] + probs[:, 3]
    pmr = probs[:, 2] + probs[:, 4]
    tml = ((cls_tgt == 1) | (cls_tgt == 3)).float()
    tmr = ((cls_tgt == 2) | (cls_tgt == 4)).float()
    dl = 1.0 - (2.0 * (pml * tml).sum((1, 2, 3)) + 1.0) / (pml.sum((1, 2, 3)) + tml.sum((1, 2, 3)) + 1.0)
    dr = 1.0 - (2.0 * (pmr * tmr).sum((1, 2, 3)) + 1.0) / (pmr.sum((1, 2, 3)) + tmr.sum((1, 2, 3)) + 1.0)
    l_m1 = (0.5 * (dl + dr) * sample_w).mean()

    loss = (0.75 if hier_loss else 0.65) * l_ce + 1.10 * l_dice100 + 0.55 * l_m1
    if boundary_loss or hier_loss:
        l_lm = ((1.0 - dice_fg[:, LANDMARK_FG_IDX]).mean(dim=1) * sample_w).mean()
        loss = loss + 0.35 * l_lm

    if hier_loss and hier_map_t is not None:
        # Exact zero-param 10-compartment marginal probability Soft Dice (prevents cross-compartment bleeding!)
        # Aggregate [B, 101, N] -> [B, 10, N] directly via scatter_add along dim=1 (memory-light!)
        p_flat = probs.reshape(B, C, -1)
        idx_h = hier_map_t.view(1, C, 1).expand(B, C, p_flat.shape[2])
        p_h10 = torch.zeros((B, N_HIER10, p_flat.shape[2]), device=probs.device, dtype=torch.float32).scatter_add(1, idx_h, p_flat)
        h_tgt = hier_map_t[cls_flat]
        p_hgt = p_h10.gather(1, h_tgt.unsqueeze(1)).squeeze(1)
        h_inter = torch.zeros((B, N_HIER10), device=probs.device, dtype=torch.float32).scatter_add(1, h_tgt, p_hgt)
        with torch.no_grad():
            h_tsum = torch.zeros((B, N_HIER10), device=probs.device, dtype=torch.float32).scatter_add(1, h_tgt, torch.ones_like(p_hgt))
        h_psum = p_h10.sum(dim=2)
        h_dice = (2.0 * h_inter[:, 1:] + 1.0) / (h_psum[:, 1:] + h_tsum[:, 1:] + 1.0)
        l_hier = ((1.0 - h_dice).mean(dim=1) * sample_w).mean()
        loss = loss + 0.35 * l_hier

    if "walls" in extra and walls_tgt is not None:
        wl = extra["walls"].float()
        pw = torch.tensor([12.0, 12.0], device=wl.device).view(1, 2, 1, 1, 1)
        l_wb = F.binary_cross_entropy_with_logits(wl, walls_tgt, pos_weight=pw)
        wp = torch.sigmoid(wl)
        wi = (wp * walls_tgt).sum((2, 3, 4))
        wd = wp.sum((2, 3, 4)) + walls_tgt.sum((2, 3, 4)) + 1.0
        loss = loss + 0.20 * (l_wb + (1.0 - (2.0 * wi + 1.0) / wd).mean())

    for k, wt in (("ds1", 0.20), ("ds2", 0.12), ("ds3", 0.06)):
        if k in extra:
            dl_ = extra[k].float()
            dt = F.interpolate(cls_tgt.unsqueeze(1).float(), size=dl_.shape[2:], mode="nearest").squeeze(1).long()
            loss = loss + wt * F.cross_entropy(dl_, dt, weight=cls_w_t)
    return loss


def _load_lbl101(npz_path):
    h = np.load(npz_path)
    return h["pigment101"] if "pigment101" in h else h["ham101"]


def load_real_pigment101_items(entries, real_npz_dir, lbl_real_dir, lazy=False):
    items = []
    missing = 0
    for e in entries:
        key = e["scan_id"].replace("::", "__").replace("/", "_")
        p_ct = os.path.join(real_npz_dir, f"{key}.npz")
        p_lb = os.path.join(lbl_real_dir, f"{key}.npz")
        if not (os.path.exists(p_ct) and os.path.exists(p_lb)):
            missing += 1
            continue
        if lazy:
            items.append({
                "scan_id": e["scan_id"],
                "dataset": e["dataset"],
                "modality": e.get("modality", "ct"),
                "p_ct": p_ct,
                "p_walls": p_ct,
                "p_lb": p_lb,
                "quality": 1.0,
                "is_synth": False,
                "lazy": True,
            })
        else:
            d = np.load(p_ct)
            q = float(d["quality"]) if "quality" in d else 1.0
            items.append({
                "scan_id": e["scan_id"],
                "dataset": e["dataset"],
                "modality": e.get("modality", "ct"),
                "m": d["m"],
                "walls": d["walls"],
                "lbl101": _load_lbl101(p_lb),
                "quality": q,
                "is_synth": False,
                "lazy": False,
            })
    if missing:
        print(f"  [warn] load_real_pigment101_items: skipped {missing} missing items", flush=True)
    return items


def load_synth_pigment101_items(manifest, synth_npz_dir, lbl_mri_dir, lbl_nki_dir, lazy=False):
    """Load all zero-leak 3-style MRI2CT-v2/v3 CTs paired with RAM-shared or lazy-disk PIGMENT-101 labels."""
    mri_tr = LG.load_split(manifest, datasets=("mindboggle101", "ixi"), splits=("train",), caller="train_pigment101_synth")
    allowed_mri = set(e["scan_id"].replace("::", "__").replace("/", "_") for e in mri_tr)

    lbl_shared = {}
    walls_shared = {}
    items = []
    for fn in sorted(os.listdir(synth_npz_dir)):
        if not fn.endswith(".npz"):
            continue
        stem = fn[:-4]
        if stem.startswith("synth_s"):
            parts = stem.split("__", 1)
            if len(parts) != 2:
                continue
            base = parts[1]
            if base not in allowed_mri:
                continue
            p_lb = os.path.join(lbl_mri_dir, f"{base}.npz")
            ds_name = "mri_synth_v2"
        elif stem.startswith("nki_elderly__s"):
            parts = stem.split("__", 2)
            if len(parts) != 3:
                continue
            base = f"nki_elderly__{parts[2]}"
            p_lb = os.path.join(lbl_nki_dir, f"{base}.npz")
            ds_name = "nki_elderly_synth"
        else:
            continue

        if not os.path.exists(p_lb):
            continue
        p_ct = os.path.join(synth_npz_dir, fn)
        if lazy:
            items.append({
                "scan_id": stem,
                "dataset": ds_name,
                "modality": "ct_synth",
                "p_ct": p_ct,
                "p_walls": p_ct,
                "p_lb": p_lb,
                "quality": 0.90,
                "is_synth": True,
                "lazy": True,
            })
        else:
            d = np.load(p_ct)
            if base not in lbl_shared:
                lbl_shared[base] = _load_lbl101(p_lb)
                walls_shared[base] = d["walls"]
            items.append({
                "scan_id": stem,
                "dataset": ds_name,
                "modality": "ct_synth",
                "m": d["m"],
                "walls": walls_shared[base],
                "lbl101": lbl_shared[base],
                "quality": 0.90,
                "is_synth": True,
                "lazy": False,
            })
    return items


def load_pseudo_pigment101_items(pseudo_npz_dir, pseudo_weight=0.75, raw_m_dir="", lazy=False):
    items = []
    if not (pseudo_npz_dir and os.path.isdir(pseudo_npz_dir)):
        return items
    for fn in sorted(os.listdir(pseudo_npz_dir)):
        if not fn.endswith(".npz"):
            continue
        p_ps = os.path.join(pseudo_npz_dir, fn)
        p_raw = os.path.join(raw_m_dir, fn) if raw_m_dir else ""
        if lazy:
            p_ct = p_raw if (p_raw and os.path.exists(p_raw)) else p_ps
            items.append({
                "scan_id": fn[:-4],
                "dataset": "mbhseg25_pseudo",
                "modality": "ct_real",
                "p_ct": p_ct,
                "p_walls": p_ps,
                "p_lb": p_ps,
                "quality": float(pseudo_weight),
                "is_synth": False,
                "lazy": True,
            })
        else:
            d = np.load(p_ps)
            key_l = "pigment101" if "pigment101" in d else ("ham101" if "ham101" in d else None)
            if key_l is None:
                continue
            if "m" in d:
                m_arr = d["m"]
            elif p_raw and os.path.exists(p_raw):
                m_arr = np.load(p_raw)["m"]
            else:
                continue
            q = float(d["label_quality"]) * float(pseudo_weight) if "label_quality" in d else float(pseudo_weight)
            items.append({
                "scan_id": fn[:-4],
                "dataset": "mbhseg25_pseudo",
                "modality": "ct_real",
                "m": m_arr,
                "walls": d["walls"],
                "lbl101": d[key_l],
                "quality": q,
                "is_synth": False,
                "lazy": False,
            })
    return items


def _materialize_item(it):
    if not it.get("lazy", False):
        return it["m"], it["lbl101"], it["walls"], float(it["quality"]), bool(it["is_synth"])
    d_ct = np.load(it["p_ct"])
    m_arr = d_ct["m"]
    q = float(it["quality"])
    if it["p_walls"] == it["p_ct"]:
        w_arr = d_ct["walls"]
        if not it["is_synth"] and "quality" in d_ct:
            q = float(d_ct["quality"])
    else:
        d_w = np.load(it["p_walls"])
        w_arr = d_w["walls"]
        if "label_quality" in d_w:
            q = float(d_w["label_quality"]) * q
    lbl_arr = _load_lbl101(it["p_lb"])
    return m_arr, lbl_arr, w_arr, q, bool(it["is_synth"])


class PigmentPoolDataset(Dataset):
    """Lightweight worker-prefetched dataset supporting both in-RAM and zero-RAM --lazy-disk modes."""
    def __init__(self, pool):
        self.pool = pool

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, idx):
        m_arr, lbl_arr, w_arr, q, is_s = _materialize_item(self.pool[idx])
        return (
            torch.from_numpy(np.ascontiguousarray(m_arr)),
            torch.from_numpy(np.ascontiguousarray(lbl_arr)),
            torch.from_numpy(np.ascontiguousarray(w_arr)),
            q,
            is_s,
        )


@torch.no_grad()
def evaluate_pigment101_val(net, val_items, out_shape, dev, flip_idx_gpu, use_tta=True, physics_ch=True):
    """Evaluate all 100 foreground structures on exact canonical MASTER (128x160x96) ground truth."""
    net.eval()
    ox, oy, oz = W9.MARGIN_LO
    sx, sy, sz = W9.MASTER
    need_resample = (tuple(out_shape) != tuple(W9.MASTER))

    per_cls = defaultdict(list)
    scan_mac100 = []
    cohort_mac100 = defaultdict(list)
    cohort_m1 = defaultdict(list)
    m1_list = []

    for it in val_items:
        m_master = torch.from_numpy(it["m"][:, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32) / 255.0)[None].to(dev)
        gt = torch.from_numpy(it["lbl101"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.int64)).to(dev)
        m_in = F.interpolate(m_master, size=out_shape, mode="trilinear", align_corners=False) if need_resample else m_master
        x = F10.build_input_channels(m_in, physics_ch=physics_ch)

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

        for c1, c2 in ((1, 3), (2, 4)):
            pm = (probs[c1] + probs[c2]) >= 0.5
            gm = (gt == c1) | (gt == c2)
            d = float((2.0 * (pm & gm).sum() + 1e-6) / (pm.sum() + gm.sum() + 1e-6))
            m1_list.append(d)
            cohort_m1[it["dataset"]].append(d)

        pred_f = pred.reshape(-1)
        gt_f = gt.reshape(-1)
        gt_cnt = torch.bincount(gt_f, minlength=N_CLS).float()
        pr_cnt = torch.bincount(pred_f, minlength=N_CLS).float()
        match_cnt = torch.bincount(gt_f[pred_f == gt_f], minlength=N_CLS).float()
        dice_vec = (2.0 * match_cnt + 1e-6) / (pr_cnt + gt_cnt + 1e-6)

        gt_np = gt_cnt.cpu().numpy()
        d_np = dice_vec.cpu().numpy()
        scan_ds = []
        for cid in range(1, N_CLS):
            if gt_np[cid] > 10:
                val_d = float(d_np[cid])
                per_cls[cid].append(val_d)
                scan_ds.append(val_d)
        if scan_ds:
            smac = float(np.mean(scan_ds))
            scan_mac100.append(smac)
            cohort_mac100[it["dataset"]].append(smac)

    per_class_named = {
        CLASS_NAMES[cid]: float(np.mean(vals))
        for cid, vals in sorted(per_cls.items()) if vals
    }
    groups = {}
    for gname, cids in PIGMENT_GROUPS.items():
        if gname == "M1_full":
            groups[gname] = float(np.mean(m1_list)) if m1_list else 0.0
        else:
            gvals = [v for cid in cids for v in per_cls.get(cid, [])]
            groups[gname] = float(np.mean(gvals)) if gvals else 0.0

    by_cohort_m1 = {k: float(np.mean(v)) for k, v in sorted(cohort_m1.items())}
    by_cohort_mac100 = {k: float(np.mean(v)) for k, v in sorted(cohort_mac100.items())}
    m1_bal = float(np.mean(list(by_cohort_m1.values()))) if by_cohort_m1 else 0.0
    mac100_bal = float(np.mean(list(by_cohort_mac100.values()))) if by_cohort_mac100 else 0.0
    mac100_all = float(np.mean(list(per_class_named.values()))) if per_class_named else 0.0

    return {
        "mac100_cohort_balanced": mac100_bal,
        "mac100_mean_class": mac100_all,
        "mac100_scan_mean": float(np.mean(scan_mac100)) if scan_mac100 else 0.0,
        "mac100_p10": float(np.percentile(scan_mac100, 10)) if scan_mac100 else 0.0,
        "m1_cohort_balanced": m1_bal,
        "m1_full": float(np.mean(m1_list)) if m1_list else 0.0,
        "m1_p10": float(np.percentile(m1_list, 10)) if m1_list else 0.0,
        "groups": groups,
        "by_cohort_mac100": by_cohort_mac100,
        "by_cohort_m1": by_cohort_m1,
        "per_class": per_class_named,
    }


def run_coord_check(args):
    """Verify exact O(1) muP coordinate check & memory-efficient scatter Dice gradient parity on 101 classes!"""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_ch = 5 if args.physics_ch else 3
    print(f"=== PIGMENT-101 muP COORDINATE CHECK ({args.family}, n_cls={N_CLS}, in_ch={in_ch}, opt={args.opt}, lr={args.lr}, mup={args.mup}) ===", flush=True)

    logits_t = torch.randn(2, N_CLS, 16, 16, 16, device=dev, requires_grad=True)
    y_t = torch.randint(0, N_CLS, (2, 16, 16, 16), device=dev)
    p = F.softmax(logits_t, dim=1)
    y_oh = F.one_hot(y_t, N_CLS).permute(0, 4, 1, 2, 3).float()
    d_ref = (2.0 * (p[:, 1:] * y_oh[:, 1:]).sum((2, 3, 4)) + 1.0) / (p[:, 1:].sum((2, 3, 4)) + y_oh[:, 1:].sum((2, 3, 4)) + 1.0)
    cls_flat = y_t.reshape(2, -1)
    p_gt = p.gather(1, y_t.unsqueeze(1)).squeeze(1).reshape(2, -1)
    inter = torch.zeros((2, N_CLS), device=dev).scatter_add(1, cls_flat, p_gt)
    tsum = torch.zeros((2, N_CLS), device=dev).scatter_add(1, cls_flat, torch.ones_like(p_gt))
    d_fast = (2.0 * inter[:, 1:] + 1.0) / (p.sum((2, 3, 4))[:, 1:] + tsum[:, 1:] + 1.0)
    max_diff = float((d_ref - d_fast).abs().max().item())
    g1 = torch.autograd.grad(d_ref.mean(), logits_t, retain_graph=True)[0]
    g2 = torch.autograd.grad(d_fast.mean(), logits_t)[0]
    g_diff = float((g1 - g2).abs().max().item())
    print(f"  [Scatter-Dice Parity] max_val_diff={max_diff:.2e} max_grad_diff={g_diff:.2e}", flush=True)
    assert max_diff < 1e-5 and g_diff < 1e-5

    x = torch.randn(2, in_ch, 64, 80, 48, device=dev)
    y = torch.randint(0, N_CLS, (2, 64, 80, 48), device=dev)
    widths = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.25) if getattr(args, "coord_check_1b", False) else (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    for wm in widths:
        torch.manual_seed(0)
        net = F10.FrontierUNet3D(
            family=args.family, in_ch=in_ch, n_cls=N_CLS, width_mult=wm,
            use_mup=args.mup, qk_norm=args.qk_norm, grad_ckpt=args.grad_ckpt,
        ).to(dev)
        opt = OPT10.build_v10_optimizer(net, args.opt, lr=args.lr, weight_decay=args.wd, width_mult=wm, use_mup=args.mup)
        n_p = sum(p.numel() for p in net.parameters())
        with torch.no_grad():
            o0 = net(x).float().clone()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = F.cross_entropy(net(x), y)
            loss.backward()
            opt.step()
        with torch.no_grad():
            o1 = net(x).float()
            delta_rms = float((o1 - o0).pow(2).mean().sqrt().item())
        print(f"  width={wm:.1f}x params={n_p/1e6:6.2f}M ch={net.ch} | 3-step |dLogits|_rms={delta_rms:.4f}", flush=True)
        del net, opt
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="")
    ap.add_argument("--real-npz-dir", default="")
    ap.add_argument("--lbl-real-dir", default="")
    ap.add_argument("--synth-npz-dir", default="")
    ap.add_argument("--lbl-mri-dir", default="")
    ap.add_argument("--lbl-nki-dir", default="")
    ap.add_argument("--pseudo-npz-dir", default="")
    ap.add_argument("--pseudo-raw-m-dir", default="")
    ap.add_argument("--pseudo-frac", type=float, default=0.0)
    ap.add_argument("--pseudo-weight", type=float, default=0.75)
    ap.add_argument("--lazy-disk", action="store_true", help="Zero-RAM lazy disk loading via DataLoader workers (essential for multi-GPU DDP / 1B)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--no-m1-ckpt", action="store_true", help="Skip saving duplicate pigment101_best_m1.pt (halves disk usage)")
    ap.add_argument("--save-bf16-ckpt", action="store_true", help="Save checkpoint weights in bfloat16 (halves disk for 514M/1B models)")
    ap.add_argument("--resume", action="store_true", help="Auto-resume from pigment101_last.pt in --out-dir if present")
    ap.add_argument("--coord-check-1b", action="store_true", help="Include width=4.25x (~1.03B) in --coord-check")
    ap.add_argument("--datasets", default="isles24,sunyatsen,synthrad2023")
    ap.add_argument("--family", choices=("resenc", "resenc_ms", "resenc_deep", "hybrid_attn", "unified_ms_attn"), default="unified_ms_attn")
    ap.add_argument("--qk-norm", action="store_true", default=True)
    ap.add_argument("--physics-ch", action="store_true", default=True)
    ap.add_argument("--no-physics-ch", dest="physics_ch", action="store_false")
    ap.add_argument("--boundary-loss", action="store_true", default=True)
    ap.add_argument("--no-boundary-loss", dest="boundary_loss", action="store_false")
    ap.add_argument("--hier-loss", action="store_true", help="Un-dampened boundary CE + 10-compartment hierarchical marginal Dice")
    ap.add_argument("--spectral-aug", action="store_true", help="CryoDINO-style phase-preserving 3D radial Fourier CT MTF augmentation")
    ap.add_argument("--koleo-w", type=float, default=0.0, help="CryoDINO KoLeo bottleneck token uniformity loss weight (e.g. 0.05)")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--res", default="128,160,96")
    ap.add_argument("--opt", choices=("adamw", "muon", "normuon", "muon_pe", "soap"), default="muon")
    ap.add_argument("--lr", type=float, default=0.008)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--mup", action="store_true", default=True)
    ap.add_argument("--no-mup", dest="mup", action="store_false")
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--synth-frac", type=float, default=0.40)
    ap.add_argument("--cohort-balance", action="store_true", default=True)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--warmup-epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=3001)
    ap.add_argument("--coord-check", action="store_true")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    if a.coord_check:
        run_coord_check(a)
        return

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    is_main = (rank == 0)

    out_shape = tuple(int(v) for v in a.res.split(","))
    ds_list = tuple(d.strip() for d in a.datasets.split(",") if d.strip())
    tr_entries = LG.load_split(a.manifest, datasets=ds_list, splits=("train",), caller="train_pigment101_frontier")
    va_entries = LG.load_split(a.manifest, datasets=ds_list, splits=("val",), caller="train_pigment101_frontier")
    LG.assert_disjoint(tr_entries, va_entries)

    t_load = time.time()
    tr_real = load_real_pigment101_items(tr_entries, a.real_npz_dir, a.lbl_real_dir, lazy=a.lazy_disk)
    va_real = load_real_pigment101_items(va_entries, a.real_npz_dir, a.lbl_real_dir, lazy=False) if is_main else []
    tr_synth = load_synth_pigment101_items(a.manifest, a.synth_npz_dir, a.lbl_mri_dir, a.lbl_nki_dir, lazy=a.lazy_disk) if (a.synth_npz_dir and a.synth_frac > 0) else []
    tr_pseudo = load_pseudo_pigment101_items(a.pseudo_npz_dir, a.pseudo_weight, raw_m_dir=a.pseudo_raw_m_dir, lazy=a.lazy_disk) if (a.pseudo_npz_dir and a.pseudo_frac > 0) else []
    if is_main:
        print(f"Loaded PIGMENT-101 zero-leak caches (lazy={a.lazy_disk}, world={world_size}) in {time.time()-t_load:.1f}s: real_tr={len(tr_real)} synth_tr={len(tr_synth)} pseudo_tr={len(tr_pseudo)} val={len(va_real)}", flush=True)

    real_by_ds = defaultdict(list)
    for it in tr_real:
        real_by_ds[it["dataset"]].append(it)

    dev = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed + rank)
    np.random.seed(a.seed + rank)
    rng = np.random.default_rng(a.seed + rank)

    in_ch = 5 if a.physics_ch else 3
    raw_net = F10.FrontierUNet3D(
        family=a.family, in_ch=in_ch, n_cls=N_CLS, width_mult=a.width,
        use_mup=a.mup, drop=a.drop, qk_norm=a.qk_norm, grad_ckpt=a.grad_ckpt,
    ).to(dev)
    if a.init_ckpt and os.path.isfile(a.init_ckpt):
        ck = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
        sd = {k: v for k, v in ck["state"].items() if k in raw_net.state_dict() and v.shape == raw_net.state_dict()[k].shape}
        raw_net.load_state_dict(sd, strict=False)
        if is_main:
            print(f"Warm-started {len(sd)}/{len(raw_net.state_dict())} matching tensors from {a.init_ckpt}", flush=True)

    ema = None
    if is_main:
        ema = F10.FrontierUNet3D(
            family=a.family, in_ch=in_ch, n_cls=N_CLS, width_mult=a.width,
            use_mup=a.mup, drop=0.0, qk_norm=a.qk_norm, grad_ckpt=False,
        ).to(dev)
        ema.load_state_dict(raw_net.state_dict())
    n_params = sum(p.numel() for p in raw_net.parameters())

    # Note: use_reentrant=False grad checkpointing works directly with standard DDP + no_sync() (static_graph=True breaks no_sync in PyTorch 2.8!)
    net = DDP(raw_net, device_ids=[local_rank], find_unused_parameters=False, static_graph=False) if is_ddp else raw_net

    if is_main:
        print(
            f"PIGMENT-101 ZERO-LEAK FRONTIER: family={a.family} width={a.width}x ch={raw_net.ch} params={n_params/1e6:.2f}M "
            f"n_cls={N_CLS} res={out_shape} in_ch={in_ch} bnd={a.boundary_loss} hier={a.hier_loss} spec={a.spectral_aug} koleo={a.koleo_w} "
            f"ckpt={a.grad_ckpt} opt={a.opt} lr={a.lr} wd={a.wd} mup={a.mup} qkn={raw_net.qk_norm} "
            f"bs={a.batch}x{a.grad_accum}x{world_size} lazy={a.lazy_disk} synth_frac={a.synth_frac} pseudo_frac={a.pseudo_frac} seed={a.seed}",
            flush=True,
        )

    opt = OPT10.build_v10_optimizer(raw_net, a.opt, lr=a.lr, weight_decay=a.wd, width_mult=a.width, use_mup=a.mup)

    def lr_lambda(ep_idx):
        if ep_idx < a.warmup_epochs:
            return float(ep_idx + 1) / float(max(a.warmup_epochs, 1))
        prog = float(ep_idx - a.warmup_epochs) / float(max(a.epochs - a.warmup_epochs, 1))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    cls_w_t = torch.tensor(CLASS_WEIGHTS_PIGMENT101, dtype=torch.float32, device=dev)
    hier_map_t = torch.tensor(HIER10_MAP, dtype=torch.long, device=dev) if a.hier_loss else None
    flip_idx_gpu = FLIP_IDX.to(dev)

    if is_main:
        os.makedirs(a.out_dir, exist_ok=True)
    if is_ddp:
        dist.barrier()

    start_ep = 1
    best_mac100 = -1.0
    best_m1 = -1.0
    resume_path = os.path.join(a.out_dir, "pigment101_last.pt")
    if a.resume and os.path.isfile(resume_path):
        ck_r = torch.load(resume_path, map_location=dev, weights_only=False)
        raw_net.load_state_dict(ck_r["net_state"])
        if is_main and ema is not None and "ema_state" in ck_r:
            ema.load_state_dict(ck_r["ema_state"])
        opt.load_state_dict(ck_r["opt_state"])
        sched.load_state_dict(ck_r["sched_state"])
        start_ep = int(ck_r["ep"]) + 1
        best_mac100 = float(ck_r.get("best_mac100", -1.0))
        best_m1 = float(ck_r.get("best_m1", -1.0))
        if is_main:
            print(f"Resumed PIGMENT-101 from ep {start_ep - 1} (best_mac100={best_mac100:.4f})", flush=True)

    t0 = time.time()
    n_real_ep = len(tr_real)
    real_frac = max(0.10, 1.0 - (a.synth_frac if tr_synth else 0.0) - (a.pseudo_frac if tr_pseudo else 0.0))
    n_synth_ep = min(len(tr_synth), int(round(n_real_ep * a.synth_frac / real_frac))) if (tr_synth and a.synth_frac > 0) else 0
    n_pseudo_ep = min(len(tr_pseudo), int(round(n_real_ep * a.pseudo_frac / real_frac))) if (tr_pseudo and a.pseudo_frac > 0) else 0

    def _pack_state(sd_in):
        if not a.save_bf16_ckpt:
            return sd_in
        return {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in sd_in.items()}

    for ep in range(start_ep, a.epochs + 1):
        net.train()
        pool_rng = np.random.default_rng(a.seed * 1009 + ep)
        if a.cohort_balance and len(real_by_ds) > 1:
            per_ds = max(1, n_real_ep // len(real_by_ds))
            pool = []
            for dsk, lst in sorted(real_by_ds.items()):
                idxs = pool_rng.choice(len(lst), size=per_ds, replace=(per_ds > len(lst)))
                pool.extend(lst[i] for i in idxs)
        else:
            pool = list(tr_real)
        if n_synth_ep > 0:
            s_idxs = pool_rng.choice(len(tr_synth), size=n_synth_ep, replace=False)
            pool.extend(tr_synth[i] for i in s_idxs)
        if n_pseudo_ep > 0:
            p_idxs = pool_rng.choice(len(tr_pseudo), size=n_pseudo_ep, replace=False)
            pool.extend(tr_pseudo[i] for i in p_idxs)
        pool_rng.shuffle(pool)
        if is_ddp:
            # Equalize pool length across ranks so DDP never deadlocks on uneven last step
            n_per_rank = (len(pool) // (world_size * a.batch)) * a.batch
            pool_rank = pool[rank * n_per_rank:(rank + 1) * n_per_rank]
        else:
            pool_rank = pool

        tot_loss, n_steps, n_skip = 0.0, 0, 0
        opt.zero_grad(set_to_none=True)

        if a.lazy_disk:
            loader = DataLoader(
                PigmentPoolDataset(pool_rank),
                batch_size=a.batch,
                shuffle=False,
                drop_last=True,
                num_workers=max(1, a.num_workers),
                pin_memory=(dev.type == "cuda"),
                prefetch_factor=2,
            )
            batch_iter = loader
        else:
            def _ram_iter():
                for i0 in range(0, len(pool_rank) - a.batch + 1, a.batch):
                    bi = pool_rank[i0:i0 + a.batch]
                    yield (
                        torch.from_numpy(np.stack([it["m"] for it in bi])),
                        torch.from_numpy(np.stack([it["lbl101"] for it in bi])),
                        torch.from_numpy(np.stack([it["walls"] for it in bi])),
                        torch.tensor([it["quality"] for it in bi], dtype=torch.float32),
                        torch.tensor([bool(it["is_synth"]) for it in bi], dtype=torch.bool),
                    )
            batch_iter = _ram_iter()

        for step_i, (m_b, c_b, w_b, sw_b, synth_b) in enumerate(batch_iter, start=1):
            m_raw = m_b.to(dev, non_blocking=True).float() / 255.0
            c_raw = c_b.to(dev, non_blocking=True).unsqueeze(1).float()
            w_raw = w_b.to(dev, non_blocking=True).float() / 255.0
            sw = sw_b.to(dev, non_blocking=True).float()
            has_synth = bool(synth_b.any().item())

            grid, flips = F10.build_affine_grid_res(m_raw.shape[0], out_shape, dev, rng, aug=True)
            m_aug = F.grid_sample(m_raw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            c_aug = F.grid_sample(c_raw, grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(1).long()
            w_aug = F.grid_sample(w_raw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            for bi_idx, fl in enumerate(flips):
                if fl:
                    c_aug[bi_idx] = flip_idx_gpu[c_aug[bi_idx]]
            m_aug = W9.augment_intensity_ct(m_aug, rng, is_synth=has_synth)
            if a.spectral_aug:
                m_aug = SPEC3D.spectral_radial_perturb_3d(m_aug, rng, prob=0.5, gain_range=(0.75, 1.35))
            x = F10.build_input_channels(m_aug, physics_ch=a.physics_ch)

            do_sync = (not is_ddp) or (step_i % a.grad_accum == 0)
            sync_ctx = (lambda: net.no_sync()) if (is_ddp and not do_sync) else (lambda: torch.enable_grad())
            with sync_ctx():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    logits, extra = net(x, return_extra=True)
                    loss_full = pigment101_loss(logits, c_aug, w_aug, extra, cls_w_t, sw, boundary_loss=a.boundary_loss, hier_loss=a.hier_loss, hier_map_t=hier_map_t)
                    if a.koleo_w > 0.0 and "bot" in extra:
                        loss_full = loss_full + a.koleo_w * SPEC3D.koleo_loss_3d(extra["bot"])
                    loss = loss_full / float(a.grad_accum)

                lv = float(loss_full.detach().item())
                bad = torch.tensor([0 if (math.isfinite(lv) and lv < 25.0) else 1], device=dev, dtype=torch.int32)
                if is_ddp:
                    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
                if int(bad.item()) > 0:
                    opt.zero_grad(set_to_none=True)
                    n_skip += 1
                    continue
                loss.backward()

            if step_i % a.grad_accum == 0:
                gn = torch.nn.utils.clip_grad_norm_(raw_net.parameters(), 2.0)
                gn_ok = torch.tensor([1 if torch.isfinite(gn) else 0], device=dev, dtype=torch.int32)
                if is_ddp:
                    dist.all_reduce(gn_ok, op=dist.ReduceOp.MIN)
                if int(gn_ok.item()) > 0:
                    opt.step()
                    if is_main and ema is not None:
                        decay = min(0.996, (ep * 20.0) / (ep * 20.0 + 10.0))
                        with torch.no_grad():
                            for pe, pn in zip(ema.parameters(), raw_net.parameters()):
                                pe.mul_(decay).add_(pn, alpha=1.0 - decay)
                            for be, bn in zip(ema.buffers(), raw_net.buffers()):
                                be.copy_(bn)
                else:
                    n_skip += 1
                opt.zero_grad(set_to_none=True)
            tot_loss += lv
            n_steps += 1
        sched.step()

        if ep % a.eval_every == 0 or ep == a.epochs:
            if is_main:
                val_m = evaluate_pigment101_val(ema, va_real, out_shape, dev, flip_idx_gpu, use_tta=True, physics_ch=a.physics_ch)
                mac100 = val_m["mac100_cohort_balanced"]
                m1_bal = val_m["m1_cohort_balanced"]
                g = val_m["groups"]
                co_str = " ".join(f"{k}={v:.4f}" for k, v in val_m["by_cohort_mac100"].items())
                skip_s = f" skip={n_skip}" if n_skip else ""
                print(
                    f"ep {ep:3d}/{a.epochs} {time.time()-t0:5.0f}s loss={tot_loss/max(n_steps,1):.4f}{skip_s} | "
                    f"VAL(TTA) Mac100={mac100:.4f} (all={val_m['mac100_mean_class']:.4f} p10={val_m['mac100_p10']:.4f}) "
                    f"M1={m1_bal:.4f} BA4={g['BA4']:.4f} S1={g['S1']:.4f} "
                    f"VLat={g['LatVent']:.4f} V3={g['Vent3']:.4f} V4={g['Vent4']:.4f} "
                    f"Thal={g['Thal']:.4f} Hip={g['Hippo']:.4f} Amyg={g['Amyg']:.4f} "
                    f"BS={g['Brainstem']:.4f} Cb={g['Cerebellum']:.4f} "
                    f"Broca={g['Broca']:.4f} Wern={g['Wernicke']:.4f} | {co_str}",
                    flush=True,
                )
                ckpt_payload = {
                    "state": _pack_state(ema.state_dict()),
                    "model_name": "PIGMENT-101",
                    "n_cls": N_CLS,
                    "family": a.family,
                    "in_ch": in_ch,
                    "physics_ch": a.physics_ch,
                    "boundary_loss": a.boundary_loss,
                    "hier_loss": a.hier_loss,
                    "spectral_aug": a.spectral_aug,
                    "koleo_w": a.koleo_w,
                    "width": a.width,
                    "res": out_shape,
                    "opt": a.opt,
                    "lr": a.lr,
                    "mup": a.mup,
                    "qk_norm": raw_net.qk_norm,
                    "n_params": n_params,
                    "val_tta": val_m,
                    "ep": ep,
                }
                if mac100 > best_mac100:
                    best_mac100 = mac100
                    torch.save(ckpt_payload, os.path.join(a.out_dir, "pigment101_best_mac100.pt"))
                    with open(os.path.join(a.out_dir, "val_metrics.json"), "w") as f:
                        json.dump({
                            "model_name": "PIGMENT-101",
                            "best_ep": ep,
                            "best_mac100": best_mac100,
                            "m1_at_best_mac100": m1_bal,
                            "family": a.family,
                            "width": a.width,
                            "res": list(out_shape),
                            "opt": a.opt,
                            "lr": a.lr,
                            "batch": a.batch * a.grad_accum * world_size,
                            "synth_frac": a.synth_frac,
                            "pseudo_frac": a.pseudo_frac,
                            "n_params": n_params,
                            "val": val_m,
                        }, f, indent=2)
                if (not a.no_m1_ckpt) and m1_bal > best_m1:
                    best_m1 = m1_bal
                    torch.save(ckpt_payload, os.path.join(a.out_dir, "pigment101_best_m1.pt"))
                if a.resume:
                    torch.save({
                        "ep": ep,
                        "best_mac100": best_mac100,
                        "best_m1": best_m1,
                        "net_state": raw_net.state_dict(),
                        "ema_state": ema.state_dict(),
                        "opt_state": opt.state_dict(),
                        "sched_state": sched.state_dict(),
                    }, resume_path)
            if is_ddp:
                dist.barrier()

    if is_main:
        best_ck = torch.load(os.path.join(a.out_dir, "pigment101_best_mac100.pt"), map_location=dev, weights_only=False)
        ema.load_state_dict(best_ck["state"])
        val_sv = evaluate_pigment101_val(ema, va_real, out_shape, dev, flip_idx_gpu, use_tta=False, physics_ch=a.physics_ch)
        print(f"FINAL BEST SINGLE-VIEW: Mac100={val_sv['mac100_cohort_balanced']:.4f} M1={val_sv['m1_cohort_balanced']:.4f} V3={val_sv['groups']['Vent3']:.4f} V4={val_sv['groups']['Vent4']:.4f}", flush=True)
        with open(os.path.join(a.out_dir, "val_metrics.json")) as f:
            jm = json.load(f)
        jm["val_single_view"] = val_sv
        with open(os.path.join(a.out_dir, "val_metrics.json"), "w") as f:
            json.dump(jm, f, indent=2)
        print(f"DONE PIGMENT-101 {time.time()-t0:.0f}s | best_val_mac100={best_mac100:.4f} best_m1={best_m1:.4f}", flush=True)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
