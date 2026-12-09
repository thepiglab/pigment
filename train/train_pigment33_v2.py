#!/usr/bin/env python3
"""PIGMENT-33 v2 Frontier Trainer (33-class eloquent cortex + whole-brain parcellation).

Upgrades PIGMENT-33 (55M / 123.5M / 220M) to the full v2 dataset used by PIGMENT-101 v2:
  - manifest_v2.json: 4 paired real CT cohorts (ISLES-24, Sun Yat-sen, SynthRAD2023, SynthRAD2025 H&N)
  - synth_ct_v5: 3,768 train-only sub-millimeter synthetic CTs (v5-Sharp + v5-PhotoSharp)
  - v2_real_pseudo: 5,745 real clinical CT/CTA volumes (MBH-Seg + RSNA-ICA/ICH + CQ500)
    with empirically verified exact HAM101 -> V9_CLS33 LUT (98.45% voxel parity)
  - 100% lazy disk DataLoader (<8 GB host RAM), zero locked-test leakage (LG.assert_disjoint),
    BF16 training & checkpoint saving, spectral augmentation, and automatic --resume support.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.abspath("tools/m1"))
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import leakage_guard as LG
import optimizers_v10 as OPT10
import spectral_aug_3d as SA3
import train_v9_wholebrain as W9
import train_v10_frontier as F10
import distill_frontier_lab as DFL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/v2_splits/manifest_v2.json")
    ap.add_argument("--real-npz-dir", default="data/v2_cache/real_paired")
    ap.add_argument("--synth-npz-dir", default="data/v2_cache/synth_ct_v5")
    ap.add_argument("--pseudo-npz-dir", default="data/v2_cache/v2_real_pseudo")
    ap.add_argument("--datasets", default="isles24,sunyatsen,synthrad2023,synthrad2025")
    ap.add_argument("--family", default="resenc_ms")
    ap.add_argument("--width", type=float, required=True)
    ap.add_argument("--res", default="160,192,128")
    ap.add_argument("--physics-ch", action="store_true")
    ap.add_argument("--boundary-loss", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--qk-norm", action="store_true")
    ap.add_argument("--mup", action="store_true", default=True)
    ap.add_argument("--opt", choices=("adamw", "muon", "normuon", "muon_pe", "soap"), default="normuon")
    ap.add_argument("--lr", type=float, default=0.0025)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--synth-frac", type=float, default=0.30)
    ap.add_argument("--pseudo-frac", type=float, default=0.35)
    ap.add_argument("--pseudo-weight", type=float, default=0.85)
    ap.add_argument("--cohort-balance", action="store_true", default=True)
    ap.add_argument("--spectral-aug", action="store_true")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=65)
    ap.add_argument("--warmup-epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--num-workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7301)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    out_shape = tuple(int(x) for x in a.res.split(","))
    ds_list = tuple(d.strip() for d in a.datasets.split(",") if d.strip())

    tr_entries = LG.load_split(a.manifest, datasets=ds_list, splits=("train",), caller="train_pigment33_v2")
    va_entries = LG.load_split(a.manifest, datasets=ds_list, splits=("val",), caller="train_pigment33_v2")
    LG.assert_disjoint(tr_entries, va_entries)

    t_load = time.time()
    tr_real = DFL.load_v12_lazy_items(tr_entries, a.real_npz_dir, is_synth=False)
    va_real = W9.load_cohort_items(va_entries, a.real_npz_dir, is_synth=False)

    tr_synth = []
    if a.synth_npz_dir and os.path.isdir(a.synth_npz_dir) and a.synth_frac > 0:
        mri_tr = LG.load_split(a.manifest, datasets=("mindboggle101", "ixi"), splits=("train",), caller="p33_v2_synth")
        tr_synth = DFL.load_v12_lazy_items(mri_tr, a.synth_npz_dir, is_synth=True)
        seen = set(it["scan_id"] for it in tr_synth)
        nki_it, _ = DFL.load_v12_nki_and_pseudo_lazy(a.synth_npz_dir, "", seen, a.pseudo_weight)
        tr_synth.extend(nki_it)

    tr_pseudo = []
    if a.pseudo_npz_dir and os.path.isdir(a.pseudo_npz_dir) and a.pseudo_frac > 0:
        _, tr_pseudo = DFL.load_v12_nki_and_pseudo_lazy("", a.pseudo_npz_dir, set(), a.pseudo_weight)

    real_by_ds = defaultdict(list)
    for it in tr_real:
        real_by_ds[it["dataset"]].append(it)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    in_ch = 5 if a.physics_ch else 3
    net = F10.FrontierUNet3D(
        family=a.family, in_ch=in_ch, n_cls=33, width_mult=a.width,
        use_mup=a.mup, drop=a.drop, qk_norm=a.qk_norm, grad_ckpt=a.grad_ckpt,
    ).to(dev)

    start_ep = 1
    best_score = -1.0
    last_ckpt = os.path.join(a.out_dir, "v10_last.pt")
    if a.resume and os.path.isfile(last_ckpt):
        ck = torch.load(last_ckpt, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net_state"])
        start_ep = int(ck["ep"]) + 1
        best_score = float(ck.get("best_score", -1.0))
        print(f"Resumed PIGMENT-33 v2 from {last_ckpt} at ep={start_ep} (best={best_score:.4f})", flush=True)
    elif a.init_ckpt and os.path.isfile(a.init_ckpt):
        ck = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
        sd = {k: v for k, v in ck["state"].items() if k in net.state_dict() and v.shape == net.state_dict()[k].shape}
        net.load_state_dict(sd, strict=False)
        print(f"Warm-started PIGMENT-33 v2 ({len(sd)}/{len(net.state_dict())} tensors) from {a.init_ckpt}", flush=True)

    ema = F10.FrontierUNet3D(
        family=a.family, in_ch=in_ch, n_cls=33, width_mult=a.width,
        use_mup=a.mup, drop=0.0, qk_norm=a.qk_norm, grad_ckpt=False,
    ).to(dev)
    if a.resume and os.path.isfile(last_ckpt):
        ema.load_state_dict(ck["ema_state"])
    else:
        ema.load_state_dict(net.state_dict())
    n_params = sum(p.numel() for p in net.parameters())

    print(
        f"PIGMENT-33 v2 ZERO-LEAK ({time.time()-t_load:.1f}s): family={a.family} width={a.width}x params={n_params/1e6:.2f}M "
        f"res={out_shape} in_ch={in_ch} bnd={a.boundary_loss} ckpt={a.grad_ckpt} spec={a.spectral_aug} "
        f"opt={a.opt} lr={a.lr} bs={a.batch}x{a.grad_accum} sf={a.synth_frac} pf={a.pseudo_frac} | "
        f"real={len(tr_real)} synth={len(tr_synth)} pseudo={len(tr_pseudo)} val={len(va_real)}",
        flush=True,
    )

    opt = OPT10.build_v10_optimizer(net, a.opt, lr=a.lr, weight_decay=a.wd, width_mult=a.width, use_mup=a.mup)
    def lr_lambda(ep_idx):
        if ep_idx < a.warmup_epochs:
            return float(ep_idx + 1) / float(max(a.warmup_epochs, 1))
        prog = float(ep_idx - a.warmup_epochs) / float(max(a.epochs - a.warmup_epochs, 1))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if a.resume and os.path.isfile(last_ckpt):
        if "opt_state" in ck:
            opt.load_state_dict(ck["opt_state"])
        for _ in range(start_ep - 1):
            sched.step()

    cls_w_t = torch.tensor(W9.CLASS_WEIGHTS, dtype=torch.float32, device=dev)
    flip_idx_gpu = W9.FLIP_IDX.clone().to(dev)

    # Evaluate ep 0 init baseline so v1 -> v2 gains are crystal clear!
    if start_ep == 1:
        v0 = F10.evaluate_v10_val(ema, va_real, out_shape, dev, flip_idx_gpu, use_tta=True, physics_ch=a.physics_ch)
        co0 = " ".join(f"{k}={v:.4f}" for k, v in v0["by_cohort"].items() if "_" not in k)
        print(
            f"ep   0/{a.epochs} (init) | VAL(TTA) M1={v0['m1_full']:.4f} (bal={v0['m1_cohort_balanced']:.4f} p10={v0['m1_p10']:.4f}) "
            f"BA4={v0['ba4_post']:.4f} S1={v0['s1']:.4f} Broca={v0['broca']:.4f} Wern={v0['wernicke']:.4f} "
            f"Vent={v0['latvent']:.4f} Mac32={v0['macro32']:.4f} | {co0}",
            flush=True,
        )

    n_real_ep = len(tr_real)
    real_frac = max(0.15, 1.0 - a.synth_frac - a.pseudo_frac)
    n_synth_ep = min(len(tr_synth), int(round(n_real_ep * a.synth_frac / real_frac))) if tr_synth else 0
    n_pseudo_ep = min(len(tr_pseudo), int(round(n_real_ep * a.pseudo_frac / real_frac))) if tr_pseudo else 0
    print(f"Per-epoch pool: real={n_real_ep} synth={n_synth_ep} pseudo={n_pseudo_ep} (total~{n_real_ep+n_synth_ep+n_pseudo_ep})", flush=True)

    t0 = time.time()
    for ep in range(start_ep, a.epochs + 1):
        net.train()
        pool = []
        if a.cohort_balance and len(real_by_ds) > 1:
            per_ds = max(1, n_real_ep // len(real_by_ds))
            for _, lst in sorted(real_by_ds.items()):
                idxs = rng.choice(len(lst), size=per_ds, replace=(per_ds > len(lst)))
                pool.extend(lst[int(i)] for i in idxs)
        else:
            pool = list(tr_real)
        if n_synth_ep > 0:
            for i in rng.choice(len(tr_synth), size=n_synth_ep, replace=False):
                pool.append(tr_synth[int(i)])
        if n_pseudo_ep > 0:
            for i in rng.choice(len(tr_pseudo), size=n_pseudo_ep, replace=False):
                pool.append(tr_pseudo[int(i)])
        rng.shuffle(pool)

        dl = DataLoader(
            DFL.V12LazyPoolDataset(pool),
            batch_size=a.batch, shuffle=False, drop_last=True,
            num_workers=a.num_workers, pin_memory=(dev.type == "cuda"),
            persistent_workers=False,
        )

        tot_loss, n_steps = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step_i, (m_b, c_b, w_b, q_b, syn_b) in enumerate(dl, start=1):
            m_raw = m_b.to(dev, non_blocking=True).float() / 255.0
            c_raw = c_b.to(dev, non_blocking=True).unsqueeze(1).float()
            w_raw = w_b.to(dev, non_blocking=True).float() / 255.0
            sw = q_b.to(dev, non_blocking=True).float()
            any_syn = bool(syn_b.any().item())

            grid, flips = F10.build_affine_grid_res(m_raw.shape[0], out_shape, dev, rng, aug=True)
            m_aug = F.grid_sample(m_raw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            c_aug = F.grid_sample(c_raw, grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(1).long()
            w_aug = F.grid_sample(w_raw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            for bi, fl in enumerate(flips):
                if fl:
                    c_aug[bi] = flip_idx_gpu[c_aug[bi]]
            m_aug = W9.augment_intensity_ct(m_aug, rng, is_synth=any_syn)
            if a.spectral_aug and ep <= int(a.epochs * 0.70) and rng.random() < 0.35:
                m_aug = SA3.spectral_radial_perturb_3d(m_aug, rng, prob=1.0)
            x = F10.build_input_channels(m_aug, physics_ch=a.physics_ch)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits, extra = net(x, return_extra=True)
                loss = F10.v10_loss(logits, c_aug, w_aug, extra, cls_w_t, sw, boundary_loss=a.boundary_loss) / float(a.grad_accum)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()

            if step_i % a.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                decay = 0.992 if a.init_ckpt else min(0.996, (ep * 20.0) / (ep * 20.0 + 10.0))
                with torch.no_grad():
                    for pe, pn in zip(ema.parameters(), net.parameters()):
                        pe.mul_(decay).add_(pn, alpha=1.0 - decay)
                    for be, bn in zip(ema.buffers(), net.buffers()):
                        be.copy_(bn)
            tot_loss += float(loss.item()) * a.grad_accum
            n_steps += 1
        sched.step()

        if ep % a.eval_every == 0 or ep == a.epochs:
            val_m = F10.evaluate_v10_val(ema, va_real, out_shape, dev, flip_idx_gpu, use_tta=True, physics_ch=a.physics_ch)
            score = val_m["m1_cohort_balanced"]
            co_str = " ".join(f"{k}={v:.4f}" for k, v in val_m["by_cohort"].items() if "_" not in k)
            print(
                f"ep {ep:3d}/{a.epochs} {time.time()-t0:5.0f}s loss={tot_loss/max(n_steps,1):.4f} | "
                f"VAL(TTA) M1={val_m['m1_full']:.4f} (bal={score:.4f} p10={val_m['m1_p10']:.4f}) "
                f"BA4={val_m['ba4_post']:.4f} S1={val_m['s1']:.4f} "
                f"Broca={val_m['broca']:.4f} Wern={val_m['wernicke']:.4f} "
                f"Vent={val_m['latvent']:.4f} Mac32={val_m['macro32']:.4f} | {co_str}",
                flush=True,
            )
            bf16_state = {k: (v.to(torch.bfloat16).cpu() if torch.is_floating_point(v) else v.cpu()) for k, v in ema.state_dict().items()}
            torch.save({
                "ep": ep, "best_score": max(best_score, score),
                "net_state": net.state_dict(), "ema_state": ema.state_dict(),
                "opt_state": opt.state_dict(),
            }, last_ckpt)
            if score > best_score:
                best_score = score
                torch.save({
                    "state": bf16_state,
                    "model_name": f"PIGMENT-33-v2-{int(round(n_params/1e6))}M",
                    "version": "v2",
                    "family": a.family, "in_ch": in_ch, "physics_ch": a.physics_ch,
                    "boundary_loss": a.boundary_loss, "width": a.width, "res": out_shape,
                    "opt": a.opt, "lr": a.lr, "mup": a.mup, "qk_norm": net.qk_norm,
                    "n_params": n_params, "val_tta": val_m, "ep": ep,
                }, os.path.join(a.out_dir, "v10_best.pt"))
                with open(os.path.join(a.out_dir, "val_metrics.json"), "w") as f:
                    json.dump({
                        "version": "v2", "best_ep": ep, "best_score": best_score,
                        "family": a.family, "width": a.width, "res": list(out_shape),
                        "opt": a.opt, "lr": a.lr, "n_params": n_params, "val": val_m,
                    }, f, indent=2)

    print(f"PIGMENT33_V2_DONE {time.time()-t0:.0f}s | best_val_bal={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
