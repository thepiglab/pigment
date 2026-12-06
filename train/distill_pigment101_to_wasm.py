#!/usr/bin/env python3
"""PIGMENT-101 Single-Teacher Online Clean->Noisy Distillation -> ~18.5 MB CPU-Only / Browser WASM (M1U3 v4, n_cls=101).

Strictly SINGLE-TEACHER (zero ensembles / zero model soup):
  - Loads ONE single frozen PIGMENT-101 FrontierUNet3D teacher (supports 128^3, 160^3, or Native 1.0 mm 192x224x144,
    and 3-ch or 5-ch CT physics stems, up to 1.11B params in bf16).
  - Feeds geometrically aligned CLEAN CT (at the teacher's native resolution) to the frozen teacher,
    maps soft 101-class probabilities to canonical MASTER (128x160x96), and trains a fast ~18.5 MB
    M1U3 v4 CPU/WASM student (`v8_hybrid_attn` or `v8_hyb`, n_cls=101) on NOISY / contrast-perturbed /
    optional CryoDINO-spectral-perturbed CT across all 5,202 zero-leak TRAIN CTs (`466` gold + `2,826` sCTv3
    + `1,910` clinical MBH-Seg).
  - Uses `--lazy-disk` DataLoader workers (~4 GB host RAM, 6s startup) and exact memory-efficient 101-class
    scatter Soft Dice + temperature-scaled KL divergence (ZERO dense 101-ch one_hot!).
  - Evaluates strictly on immutable VAL (107 real scans; LOCKED_TEST never touched) and auto-exports
    `pigment101_wasm_f16.bin` (M1U3 v4 f16, n_cls=101, <2 MB streaming softmax RAM in Rust/WASM).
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leakage_guard as LG
import optimizers_v10 as OPT10
import prepare_ham101_dataset as P101
import spectral_aug_3d as SPEC3D
import train_m1_unet_v8 as V8
import train_v9_wholebrain as W9
import train_v10_frontier as F10
import train_pigment101_frontier as P101T

N_CLS = P101.NUM_CLS_HAM101
FLIP_IDX = P101T.FLIP_IDX


def load_single_pigment101_teacher(ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    phys = bool(ck.get("physics_ch", True))
    in_ch = int(ck.get("in_ch", 5 if phys else 3))
    net = F10.FrontierUNet3D(
        family=ck["family"],
        in_ch=in_ch,
        n_cls=N_CLS,
        width_mult=float(ck["width"]),
        use_mup=bool(ck.get("mup", True)),
        drop=0.0,
        qk_norm=bool(ck.get("qk_norm", True)),
        grad_ckpt=False,
    ).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    res = tuple(ck["res"])
    return net, res, phys, ck


@torch.no_grad()
def evaluate_wasm_student_val(student_net, val_items, dev, flip_idx_gpu, use_tta=True, physics_ch=False):
    """Evaluate 101-class CPU/WASM student on exact canonical MASTER (128x160x96) real VAL CTs."""
    student_net.eval()
    ox, oy, oz = W9.MARGIN_LO
    sx, sy, sz = W9.MASTER

    per_cls = defaultdict(list)
    scan_mac100 = []
    cohort_mac100 = defaultdict(list)
    cohort_m1 = defaultdict(list)
    m1_list = []

    for it in val_items:
        m_master = torch.from_numpy(it["m"][:, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32) / 255.0)[None].to(dev)
        gt = torch.from_numpy(it["lbl101"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.int64)).to(dev)
        x = F10.build_input_channels(m_master, physics_ch=physics_ch)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            p1 = F.softmax(student_net(x, return_extra=False).float(), dim=1)
            if use_tta:
                pf = F.softmax(student_net(torch.flip(x, dims=[2]), return_extra=False).float(), dim=1)
                pf = torch.flip(pf, dims=[2])[:, flip_idx_gpu]
                probs = 0.5 * (p1 + pf)
            else:
                probs = p1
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
        P101T.CLASS_NAMES[cid]: float(np.mean(vals))
        for cid, vals in sorted(per_cls.items()) if vals
    }
    groups = {}
    for gname, cids in P101T.PIGMENT_GROUPS.items():
        if gname == "M1_full":
            groups[gname] = float(np.mean(m1_list)) if m1_list else 0.0
        else:
            gvals = [v for cid in cids for v in per_cls.get(cid, [])]
            groups[gname] = float(np.mean(gvals)) if gvals else 0.0

    by_cohort_m1 = {k: float(np.mean(v)) for k, v in sorted(cohort_m1.items())}
    by_cohort_mac100 = {k: float(np.mean(v)) for k, v in sorted(cohort_mac100.items())}
    return {
        "mac100_cohort_balanced": float(np.mean(list(by_cohort_mac100.values()))) if by_cohort_mac100 else 0.0,
        "mac100_mean_class": float(np.mean(list(per_class_named.values()))) if per_class_named else 0.0,
        "mac100_scan_mean": float(np.mean(scan_mac100)) if scan_mac100 else 0.0,
        "mac100_p10": float(np.percentile(scan_mac100, 10)) if scan_mac100 else 0.0,
        "m1_cohort_balanced": float(np.mean(list(by_cohort_m1.values()))) if by_cohort_m1 else 0.0,
        "m1_full": float(np.mean(m1_list)) if m1_list else 0.0,
        "groups": groups,
        "by_cohort_mac100": by_cohort_mac100,
        "by_cohort_m1": by_cohort_m1,
        "per_class": per_class_named,
    }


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
    ap.add_argument("--datasets", default="isles24,sunyatsen,synthrad2023")
    ap.add_argument("--teacher", required=True, help="Path to ONE single standalone PIGMENT-101 checkpoint")
    ap.add_argument("--arch", choices=("v8_hybrid_attn", "v8_hyb", "frontier_cpu_14m"), default="v8_hybrid_attn")
    ap.add_argument("--opt", choices=("muon", "normuon", "adamw"), default="muon")
    ap.add_argument("--lr", type=float, default=0.008)
    ap.add_argument("--soft-w", type=float, default=0.55)
    ap.add_argument("--temp", type=float, default=1.5)
    ap.add_argument("--synth-frac", type=float, default=0.35)
    ap.add_argument("--pseudo-frac", type=float, default=0.30)
    ap.add_argument("--pseudo-weight", type=float, default=0.80)
    ap.add_argument("--spectral-aug-epochs", type=int, default=80, help="Enable CryoDINO spectral aug for first N epochs, then turn OFF for razor-sharp polish")
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--lazy-disk", action="store_true", default=True)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=6001)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    ds_list = tuple(d.strip() for d in a.datasets.split(",") if d.strip())
    tr_entries = LG.load_split(a.manifest, datasets=ds_list, splits=("train",), caller="distill_pigment101_wasm")
    va_entries = LG.load_split(a.manifest, datasets=ds_list, splits=("val",), caller="distill_pigment101_wasm")
    LG.assert_disjoint(tr_entries, va_entries)

    t_load = time.time()
    tr_real = P101T.load_real_pigment101_items(tr_entries, a.real_npz_dir, a.lbl_real_dir, lazy=a.lazy_disk)
    va_real = P101T.load_real_pigment101_items(va_entries, a.real_npz_dir, a.lbl_real_dir, lazy=False)
    tr_synth = P101T.load_synth_pigment101_items(a.manifest, a.synth_npz_dir, a.lbl_mri_dir, a.lbl_nki_dir, lazy=a.lazy_disk) if (a.synth_npz_dir and a.synth_frac > 0) else []
    tr_pseudo = P101T.load_pseudo_pigment101_items(a.pseudo_npz_dir, a.pseudo_weight, raw_m_dir=a.pseudo_raw_m_dir, lazy=a.lazy_disk) if (a.pseudo_npz_dir and a.pseudo_frac > 0) else []

    real_by_ds = defaultdict(list)
    for it in tr_real:
        real_by_ds[it["dataset"]].append(it)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    teacher, t_res, t_phys, t_meta = load_single_pigment101_teacher(a.teacher, dev)
    t_need_res = (tuple(t_res) != tuple(W9.MASTER))
    print(
        f"PIGMENT-101 SINGLE-TEACHER CPU/WASM DISTILLATION ({time.time()-t_load:.1f}s): "
        f"teacher={a.teacher} [{t_meta['family']} w={t_meta['width']}x res={t_res} {t_meta.get('n_params',0)/1e6:.1f}M] -> "
        f"student={a.arch} (n_cls={N_CLS}) | real={len(tr_real)} synth={len(tr_synth)} pseudo={len(tr_pseudo)} val={len(va_real)}",
        flush=True,
    )

    is_frontier_cpu = (a.arch == "frontier_cpu_14m")
    if is_frontier_cpu:
        ops, taps = None, None
        net = F10.FrontierUNet3D(family="resenc_ms", in_ch=5, n_cls=N_CLS, width_mult=0.5, use_mup=True, drop=0.03, qk_norm=False, grad_ckpt=False).to(dev)
        ema = F10.FrontierUNet3D(family="resenc_ms", in_ch=5, n_cls=N_CLS, width_mult=0.5, use_mup=True, drop=0.0, qk_norm=False, grad_ckpt=False).to(dev)
        ema.load_state_dict(net.state_dict())
        n_student_params = sum(p.numel() for p in net.parameters())
    else:
        ops, taps = V8.build_ops(arch=a.arch, in_ch=3, act_code=V8.ACT_LRELU, use_mirror=True, use_se=True, use_tri=True, n_cls=N_CLS)
        net = W9.M1NetV9(ops, taps=taps, n_cls=N_CLS, use_ds=True, use_walls=True).to(dev)
        ema = W9.M1NetV9(ops, taps=taps, n_cls=N_CLS, use_ds=False, use_walls=False).to(dev)
        ema.core.load_state_dict(net.core.state_dict())
        n_student_params = sum(p.numel() for p in net.core.parameters())
    print(
        f"CPU/WASM Student {a.arch} params={n_student_params:,} "
        f"opt={a.opt} lr={a.lr} soft_w={a.soft_w} T={a.temp} spec_ep={a.spectral_aug_epochs}",
        flush=True,
    )

    if a.opt in ("muon", "normuon"):
        opt = OPT10.build_v10_optimizer(net, a.opt, lr=a.lr, weight_decay=(0.01 if is_frontier_cpu else 2e-4), width_mult=(0.5 if is_frontier_cpu else 1.0), use_mup=is_frontier_cpu)
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=2e-4)

    wu = 8
    def lr_lam(e):
        if e < wu:
            return float(e + 1) / float(wu)
        p = float(e - wu) / float(max(a.epochs - wu, 1))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)

    cls_w_t = torch.tensor(P101T.CLASS_WEIGHTS_PIGMENT101, dtype=torch.float32, device=dev)
    hier_map_t = torch.tensor(P101T.HIER10_MAP, dtype=torch.long, device=dev)
    cw_fg = cls_w_t[1:] / cls_w_t[1:].sum()
    flip_idx_gpu = FLIP_IDX.to(dev)
    os.makedirs(a.out_dir, exist_ok=True)
    best_mac100 = -1.0
    t0 = time.time()

    n_real_ep = len(tr_real)
    real_frac = max(0.10, 1.0 - (a.synth_frac if tr_synth else 0.0) - (a.pseudo_frac if tr_pseudo else 0.0))
    n_synth_ep = min(len(tr_synth), int(round(n_real_ep * a.synth_frac / real_frac))) if (tr_synth and a.synth_frac > 0) else 0
    n_pseudo_ep = min(len(tr_pseudo), int(round(n_real_ep * a.pseudo_frac / real_frac))) if (tr_pseudo and a.pseudo_frac > 0) else 0
    T = float(a.temp)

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

        loader = DataLoader(
            P101T.PigmentPoolDataset(pool),
            batch_size=a.batch,
            shuffle=False,
            drop_last=True,
            num_workers=max(1, a.num_workers),
            pin_memory=(dev.type == "cuda"),
            prefetch_factor=2,
        )

        tot_loss, n_steps = 0.0, 0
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

            # Single frozen PIGMENT-101 teacher sees CLEAN CT at its native resolution!
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                m_t = F.interpolate(m_clean, size=t_res, mode="trilinear", align_corners=False) if t_need_res else m_clean
                x_t = F10.build_input_channels(m_t, physics_ch=t_phys)
                t_logits = teacher(x_t, return_extra=False).float()
                if t_need_res:
                    t_logits = F.interpolate(t_logits, size=W9.MASTER, mode="trilinear", align_corners=False)
                t_probs_T = F.softmax(t_logits / T, dim=1)
                t_probs_1 = F.softmax(t_logits, dim=1)

            # Fast CPU/WASM student sees NOISY CT (+ CryoDINO spectral aug during Stage-1 epochs only!)
            m_noisy = W9.augment_intensity_ct(m_clean, rng, is_synth=has_synth)
            if ep <= a.spectral_aug_epochs:
                m_noisy = SPEC3D.spectral_radial_perturb_3d(m_noisy, rng, prob=0.4, gain_range=(0.80, 1.25))
            x_student = F10.build_input_channels(m_noisy, physics_ch=is_frontier_cpu)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits_s, extra = net(x_student, return_extra=True)
                l_hard = P101T.pigment101_loss(
                    logits_s, c_aug, w_aug, extra, cls_w_t, sw,
                    boundary_loss=False, hier_loss=True, hier_map_t=hier_map_t,
                )

                ls_f = logits_s.float()
                log_ps_T = F.log_softmax(ls_f / T, dim=1)
                kl_vox = F.kl_div(log_ps_T, t_probs_T, reduction="none").sum(dim=1)
                kd_w = torch.where((c_aug >= 1) & (c_aug <= 6), 2.5, torch.where(c_aug > 0, 1.5, 0.25))
                l_kl = (kl_vox * kd_w).mean() * (T * T)

                ps_1 = F.softmax(ls_f, dim=1)
                inter = (ps_1[:, 1:] * t_probs_1[:, 1:]).sum(dim=(2, 3, 4))
                den = ps_1[:, 1:].sum(dim=(2, 3, 4)) + t_probs_1[:, 1:].sum(dim=(2, 3, 4)) + 1.0
                l_sdice100 = ((1.0 - (2.0 * inter + 1.0) / den) * cw_fg[None]).sum(dim=1).mean()

                pml, pmr = ps_1[:, 1] + ps_1[:, 3], ps_1[:, 2] + ps_1[:, 4]
                tml, tmr = t_probs_1[:, 1] + t_probs_1[:, 3], t_probs_1[:, 2] + t_probs_1[:, 4]
                dl = 1.0 - (2.0 * (pml * tml).sum((1, 2, 3)) + 1.0) / (pml.sum((1, 2, 3)) + tml.sum((1, 2, 3)) + 1.0)
                dr = 1.0 - (2.0 * (pmr * tmr).sum((1, 2, 3)) + 1.0) / (pmr.sum((1, 2, 3)) + tmr.sum((1, 2, 3)) + 1.0)
                l_soft = 0.45 * l_kl + 0.85 * l_sdice100 + 0.55 * (0.5 * (dl + dr)).mean()

                loss = (1.0 - a.soft_w) * l_hard + a.soft_w * l_soft

            if not torch.isfinite(loss) or loss.item() > 25.0:
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

            decay = min(0.996, (ep * 20.0) / (ep * 20.0 + 10.0))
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
            val_m = evaluate_wasm_student_val(ema, va_real, dev, flip_idx_gpu, use_tta=False, physics_ch=is_frontier_cpu)
            mac100 = val_m["mac100_cohort_balanced"]
            m1_bal = val_m["m1_cohort_balanced"]
            g = val_m["groups"]
            co_str = " ".join(f"{k}={v:.4f}" for k, v in val_m["by_cohort_mac100"].items())
            print(
                f"ep {ep:3d}/{a.epochs} {time.time()-t0:5.0f}s loss={tot_loss/max(n_steps,1):.4f} | "
                f"VAL(SV) Mac100={mac100:.4f} (all={val_m['mac100_mean_class']:.4f} p10={val_m['mac100_p10']:.4f}) "
                f"M1={m1_bal:.4f} BA4={g['BA4']:.4f} S1={g['S1']:.4f} "
                f"V3={g['Vent3']:.4f} V4={g['Vent4']:.4f} BS={g['Brainstem']:.4f} "
                f"Broca={g['Broca']:.4f} Wern={g['Wernicke']:.4f} | {co_str}",
                flush=True,
            )
            if mac100 > best_mac100:
                best_mac100 = mac100
                if is_frontier_cpu:
                    torch.save({
                        "state": {k: (v.to(torch.float16) if torch.is_floating_point(v) else v) for k, v in ema.state_dict().items()},
                        "model_name": "PIGMENT-101-CPU-14M",
                        "family": "resenc_ms",
                        "width": 0.5,
                        "res": W9.MASTER,
                        "in_ch": 5,
                        "physics_ch": True,
                        "n_cls": N_CLS,
                        "mup": True,
                        "qk_norm": False,
                        "n_params": n_student_params,
                        "val_sv": val_m,
                        "ep": ep,
                        "distilled_from": os.path.splitext(os.path.basename(a.teacher))[0],
                    }, os.path.join(a.out_dir, "pigment101_cpu14m_f16.pt"))
                    sz_b = os.path.getsize(os.path.join(a.out_dir, "pigment101_cpu14m_f16.pt"))
                else:
                    torch.save({
                        "state": ema.core.state_dict(),
                        "ops": ops,
                        "taps": taps,
                        "n_cls": N_CLS,
                        "gm_ch": True,
                        "in_ch": 3,
                        "val_sv": val_m,
                        "ep": ep,
                        "distilled_from": os.path.splitext(os.path.basename(a.teacher))[0],
                    }, os.path.join(a.out_dir, "pigment101_wasm_best.pt"))
                    sz_b = W9.export_m1u3_v4_ncls(
                        ema.core, os.path.join(a.out_dir, "pigment101_wasm_f16.bin"),
                        in_ch=3, gm_ch=True, n_cls=N_CLS,
                    )
                with open(os.path.join(a.out_dir, "val_metrics.json"), "w") as f:
                    json.dump({
                        "model_name": ("PIGMENT-101-CPU-14M" if is_frontier_cpu else "PIGMENT-101-WASM-CPU"),
                        "best_ep": ep,
                        "best_mac100_sv": best_mac100,
                        "m1_sv": m1_bal,
                        "bin_bytes": sz_b,
                        "teacher": a.teacher,
                        "val_sv": val_m,
                    }, f, indent=2)

    print(f"DISTILL_PIGMENT101_WASM_DONE {time.time()-t0:.0f}s | best_val_sv_mac100={best_mac100:.4f}", flush=True)


if __name__ == "__main__":
    main()
