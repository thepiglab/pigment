#!/usr/bin/env python3
"""PIGMENT-101 Single-Teacher Clinical CT Pseudo-Labeler for MBH-Seg 2025 (1,923 Zero-Leak CTs).

Strictly SINGLE-TEACHER (NO ensemble / NO model soup!), running our #1 VAL-selected standalone
PIGMENT-101 model with deterministic multi-view geometric TTA (2-view L/R flip or 6-view affine)
over the biometrically zero-leak cached clinical head CTs (`data/v10_cache/mbhseg25_raw_m/`).

Disk-optimal design:
  - Saves ONLY `pigment101` (uint8, STORED 160x192x152), `walls` (uint8, 2x160x192x152),
    `label_quality` (float32), and `m1_conf` (float32) — reusing `m` directly from
    `data/v10_cache/mbhseg25_raw_m/` (< 350 MB total on disk for all ~1,900 CTs!).
  - Supports `--shard-idx / --num-shards` for parallel multi-GPU throughput (~3-5 min total).
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_ham101_dataset as P101
import train_v9_wholebrain as W9
import train_v10_frontier as F10

N_CLS = P101.NUM_CLS_HAM101
FLIP_IDX = torch.tensor(P101.FLIP_HAM101, dtype=torch.long)

# Anterior frontal gyri adjacent to Precentral Sulcus (for exact 3D PCS wall extraction in 101-class IDs):
# SFG L/R (85,86), CaudalMFG L/R (41,42), RostralMFG L/R (83,84), ParsOpercularis L/R (69,70), ParsTriangularis L/R (73,74)
ANT_FRONTAL_CIDS = (41, 42, 69, 70, 73, 74, 83, 84, 85, 86)


def make_views(n_views=2):
    views = [(0.0, 0.0, 1.0, False), (0.0, 0.0, 1.0, True)]
    if n_views >= 6:
        views.extend([
            (6.0, 0.0, 1.0, False),
            (-6.0, 0.0, 1.0, True),
            (0.0, 5.0, 0.97, False),
            (0.0, -5.0, 1.03, True),
        ])
    return views[:n_views]


def _affine_theta_3d(yaw_deg, pitch_deg, sc, flip_x, src_shape, dst_shape, dev):
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cz, sz_ = math.cos(yaw), math.sin(yaw)
    cx, sx_ = math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cz, -sz_, 0], [sz_, cz, 0], [0, 0, 1]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cx, -sx_], [0, sx_, cx]], dtype=np.float32)
    R = (Rz @ Rx) * float(sc)
    if flip_x:
        R[:, 0] *= -1.0

    mx, my, mz = W9.MASTER
    tx, ty, tz = src_shape
    c_src = np.array([W9.MARGIN_LO[0] + mx / 2.0, W9.MARGIN_LO[1] + my / 2.0, W9.MARGIN_LO[2] + mz / 2.0], dtype=np.float32)
    S_in = np.diag([mx / 2.0, my / 2.0, mz / 2.0]).astype(np.float32)
    S_out = np.diag([2.0 / tx, 2.0 / ty, 2.0 / tz]).astype(np.float32)
    A_xyz = S_out @ R @ S_in
    t_xyz = (c_src * np.array([2.0 / tx, 2.0 / ty, 2.0 / tz], dtype=np.float32)) - 1.0
    P = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float32)
    th_fwd = np.concatenate([P @ A_xyz @ P, (P @ t_xyz)[:, None]], axis=1)

    R_inv = np.linalg.inv(R).astype(np.float32)
    th_inv = np.concatenate([P @ R_inv @ P, np.zeros((3, 1), dtype=np.float32)], axis=1)
    g_fwd = F.affine_grid(torch.from_numpy(th_fwd)[None].to(dev), (1, 1, *dst_shape), align_corners=False)
    g_inv = F.affine_grid(torch.from_numpy(th_inv)[None].to(dev), (1, 1, *W9.MASTER), align_corners=False)
    return g_fwd, g_inv


@torch.no_grad()
def predict_single_teacher_tta(net, out_shape, physics_ch, m_stored_gpu, views, dev, flip_idx_gpu):
    """Single-teacher TTA returning MASTER [101, 128, 160, 96] float32 probabilities."""
    acc = None
    ox, oy, oz = W9.MARGIN_LO
    sx, sy, sz = W9.MASTER
    for yaw, pitch, sc, fl in views:
        if yaw == 0.0 and pitch == 0.0 and sc == 1.0:
            m_in = m_stored_gpu[:, :, ox:ox+sx, oy:oy+sy, oz:oz+sz]
            if tuple(out_shape) != tuple(W9.MASTER):
                m_in = F.interpolate(m_in, size=out_shape, mode="trilinear", align_corners=False)
            if fl:
                m_in = torch.flip(m_in, dims=[2])
            x = F10.build_input_channels(m_in, physics_ch=physics_ch)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                p = F.softmax(net(x, return_extra=False).float(), dim=1)
            if fl:
                p = torch.flip(p, dims=[2])[:, flip_idx_gpu]
            if tuple(out_shape) != tuple(W9.MASTER):
                p = F.interpolate(p, size=W9.MASTER, mode="trilinear", align_corners=False)
        else:
            g_fwd, g_inv = _affine_theta_3d(yaw, pitch, sc, fl, W9.STORED, out_shape, dev)
            m_in = F.grid_sample(m_stored_gpu, g_fwd, mode="bilinear", padding_mode="zeros", align_corners=False)
            x = F10.build_input_channels(m_in, physics_ch=physics_ch)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                p = F.softmax(net(x, return_extra=False).float(), dim=1)
            p = F.grid_sample(p, g_inv, mode="bilinear", padding_mode="border", align_corners=False)
            if fl:
                p = p[:, flip_idx_gpu]
        acc = p if acc is None else (acc + p)
    return (acc / float(len(views)))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to single standalone PIGMENT-101 checkpoint")
    ap.add_argument("--raw-m-dir", default="data/v10_cache/mbhseg25_raw_m")
    ap.add_argument("--out-dir", default="data/pigment101_cache/mbhseg25_pseudo")
    ap.add_argument("--n-views", type=int, default=2, choices=(1, 2, 6))
    ap.add_argument("--min-conf", type=float, default=0.82)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    physics_ch = bool(ck.get("physics_ch", True))
    in_ch = int(ck.get("in_ch", 5 if physics_ch else 3))
    out_shape = tuple(ck["res"])
    net = F10.FrontierUNet3D(
        family=ck["family"],
        in_ch=in_ch,
        n_cls=N_CLS,
        width_mult=float(ck["width"]),
        use_mup=bool(ck.get("mup", True)),
        drop=0.0,
        qk_norm=bool(ck.get("qk_norm", True)),
    ).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()

    flip_idx_gpu = FLIP_IDX.to(dev)
    views = make_views(a.n_views)
    files = sorted(f for f in os.listdir(a.raw_m_dir) if f.endswith(".npz"))
    shard = [f for i, f in enumerate(files) if (i % a.num_shards) == a.shard_idx]
    os.makedirs(a.out_dir, exist_ok=True)

    print(
        f"[PIGMENT-101 Single-Teacher Pseudo] shard {a.shard_idx}/{a.num_shards}: {len(shard)}/{len(files)} CTs | "
        f"ckpt={os.path.basename(a.ckpt)} family={ck['family']} w={ck['width']}x res={out_shape} views={len(views)}",
        flush=True,
    )
    ox, oy, oz = W9.MARGIN_LO
    sx, sy, sz = W9.MASTER
    ant_t = torch.tensor(ANT_FRONTAL_CIDS, device=dev, dtype=torch.uint8)
    ok = skip_qc = err = 0
    t0 = time.time()

    for idx, fn in enumerate(shard, 1):
        out_p = os.path.join(a.out_dir, fn)
        if os.path.exists(out_p):
            ok += 1
            continue
        try:
            m_stored = np.load(os.path.join(a.raw_m_dir, fn))["m"]
            m_gpu = torch.from_numpy(m_stored.astype(np.float32) / 255.0)[None].to(dev)
            probs = predict_single_teacher_tta(net, out_shape, physics_ch, m_gpu, views, dev, flip_idx_gpu)

            p_m1 = probs[1] + probs[2] + probs[3] + probs[4]
            m1_mask = p_m1 >= 0.5
            m1_vox = int(m1_mask.sum().item())
            if m1_vox < 16000 or m1_vox > 80000:
                skip_qc += 1
                continue
            m1_conf = float(p_m1[m1_mask].mean().item())
            if m1_conf < a.min_conf:
                skip_qc += 1
                continue

            pred_master = probs.argmax(dim=0).to(torch.uint8)
            bs_vox = int((pred_master == 30).sum().item())
            if bs_vox < 1500:
                skip_qc += 1
                continue

            cls_gpu = torch.zeros(W9.STORED, dtype=torch.uint8, device=dev)
            cls_gpu[ox:ox+sx, oy:oy+sy, oz:oz+sz] = pred_master

            # Exact 3x3x3 GPU morphological sulcal walls (CS = M1^S1, PCS = M1^AntFrontal)
            m1_b = ((cls_gpu >= 1) & (cls_gpu <= 4)).float()[None, None]
            s1_b = ((cls_gpu == 5) | (cls_gpu == 6)).float()[None, None]
            ant_b = torch.isin(cls_gpu, ant_t).float()[None, None]
            m1_d = F.max_pool3d(m1_b, 3, stride=1, padding=1) > 0.5
            cs_w = (m1_d & (F.max_pool3d(s1_b, 3, stride=1, padding=1) > 0.5))[0, 0]
            pcs_w = (m1_d & (F.max_pool3d(ant_b, 3, stride=1, padding=1) > 0.5))[0, 0]
            walls_u8 = (torch.stack([cs_w, pcs_w], dim=0).to(torch.uint8).cpu().numpy() * 255)
            cls_u8 = cls_gpu.cpu().numpy()

            np.savez_compressed(
                out_p,
                pigment101=cls_u8,
                walls=walls_u8,
                label_quality=np.float32(min(0.92, m1_conf)),
                m1_conf=np.float32(m1_conf),
            )
            ok += 1
            if idx % 100 == 0 or idx == len(shard):
                print(f"  [{idx}/{len(shard)}] {time.time()-t0:.0f}s | saved={ok} skip_qc={skip_qc} err={err} (conf={m1_conf:.3f}, m1={m1_vox}, bs={bs_vox})", flush=True)
        except Exception as ex:
            err += 1
            if err <= 5:
                print(f"  ERR {fn}: {ex}", flush=True)
    print(f"PIGMENT101_PSEUDO_SHARD_{a.shard_idx}_DONE: saved={ok} skip_qc={skip_qc} err={err} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
