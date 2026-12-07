#!/usr/bin/env python3
"""Distill & train `PIGMENT-MRI2CT v5-Browser` (`10.4M`, ~21 MB FP16 ONNX, single-pass 128x160x96):
Standalone zero-server browser MRI -> Full-HU CT model combining:
  - Warm-start from `v4-Lite` (`10.4M` Style-FiLM + SE + Bottleneck-MHSA 3D U-Net)
  - Full 410-scan `v5` paired training mix (including +100 extra SynthRAD2025 H&N pairs!)
  - Multi-Window Charbonnier L1 + 4x Skull-Table Edge Weight + 4x Brain-Window Weight
  - 3D Radial High-Frequency FFT Spectral Loss + 3D Laplacian Pyramid Loss
  - Lightweight 3D Conditional Spectral-Norm PatchGAN (sharp sulci & realistic CT texture with zero speckles!)
  - Independent Frozen PIGMENT-101 229M Judge validation + full 91-scan locked-test eval
  - Automatic FP32 + FP16 ONNX export & ONNXRuntime parity check for 100% client-side WebGPU/WASM Space!
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_v10_frontier as F10
import optimizers_v10 as OPT10
import train_mri2ct_v4 as M4
import train_mri2ct_v5 as M5

RES = (128, 160, 96)
HU_MIN, HU_MAX, HU_SPAN = -1024.0, 2048.0, 3072.0
N_CLS_101 = M5.N_CLS_101


class BrowserMRI2CTExportWrapper(nn.Module):
    """Exact ONNX wrapper matching `mri2ct_infer.py` & browser WebGPU/WASM I/O contract."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, t1_mri, style_id):
        hu_norm, m_win = self.net(t1_mri, style_id, None)
        hu_full = M4.blend_full_hu(hu_norm, m_win)
        return hu_full, m_win


def load_downsampled_cache(hires_dir, splits):
    with open(os.path.join(hires_dir, "index.json")) as f:
        idx = json.load(f)
    items = []
    for e in idx["entries"]:
        if e["split"] not in splits:
            continue
        k = e["key"]
        z = np.load(os.path.join(hires_dir, f"{k}.npz"), allow_pickle=False)
        t1 = torch.from_numpy(z["t1_u16"].astype(np.float32) / 65535.0)[None, None]
        hu = torch.from_numpy(z["hu_i16"].astype(np.float32))[None, None]
        t1_128 = F.interpolate(t1, size=RES, mode="trilinear", align_corners=False)[0, 0].numpy().astype(np.float16)
        hu_128 = F.interpolate(hu, size=RES, mode="trilinear", align_corners=False)[0, 0].numpy().astype(np.int16)
        ham101_128 = None
        hu_shift = 0.0
        v4_p = os.path.join("data/v2_cache/mri2ct_fullhu", f"{k}.npz")
        if os.path.exists(v4_p):
            z4 = np.load(v4_p, allow_pickle=False)
            ham101_128 = z4["ham101"][16:144, 16:176, 40:136].astype(np.uint8)
            hu_shift = float(z4["hu_shift"]) if "hu_shift" in z4 else 0.0
        items.append({
            "key": k, "dataset": e["dataset"], "split": e["split"],
            "style_id": int(e["style_id"]),
            "t1_128": t1_128, "hu_128": hu_128,
            "ham101_128": ham101_128, "hu_shift": hu_shift,
        })
    return items


@torch.no_grad()
def evaluate_split(net, items, judge_net, judge_res, judge_phys, dev):
    net.eval()
    by_coh = defaultdict(lambda: defaultdict(list))
    all_m = defaultdict(list)
    for it in items:
        t1 = torch.from_numpy(it["t1_128"].astype(np.float32))[None, None].to(dev)
        hu_gt = torch.from_numpy(it["hu_128"].astype(np.float32))[None, None].to(dev)
        st = torch.tensor([it["style_id"]], device=dev, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            hu_norm, m_win = net(t1, st, None)
        hu_pr = M4.blend_full_hu(hu_norm.float(), m_win.float())

        head_m = hu_gt > -500.0
        bone_m = hu_gt > 250.0
        head_mae = float((hu_pr - hu_gt).abs()[head_m].mean().item()) if head_m.any() else 0.0
        bone_mae = float((hu_pr - hu_gt).abs()[bone_m].mean().item()) if bone_m.any() else 0.0
        mse = float(((hu_pr - hu_gt) ** 2)[head_m].mean().item()) if head_m.any() else 1.0
        psnr = 10.0 * math.log10((HU_SPAN ** 2) / max(mse, 1e-6))
        ssim = M4.ssim_3d_fast(hu_pr, hu_gt, data_range=HU_SPAN)

        br_pr = torch.clamp(hu_pr / 80.0, 0.0, 1.0)
        br_gt = torch.clamp(hu_gt / 80.0, 0.0, 1.0)
        hf_fft = float(M5.fft3d_hf_loss(br_pr, br_gt).item())
        g_ratio = float((M5.grad3d_mag(br_pr).mean() / M5.grad3d_mag(br_gt).mean().clamp_min(1e-5)).item())

        brain_mae = mac100 = m1_d = 0.0
        if it["ham101_128"] is not None:
            h101 = torch.from_numpy(it["ham101_128"].astype(np.int64))[None].to(dev)
            hu_shift = float(it["hu_shift"])
            bm = (h101 > 0).unsqueeze(1)
            br_p = torch.clamp((hu_pr - hu_shift) / 80.0, 0.0, 1.0)
            br_g = torch.clamp((hu_gt - hu_shift) / 80.0, 0.0, 1.0)
            brain_mae = float(((br_p - br_g).abs() * 80.0)[bm].mean().item()) if bm.any() else 0.0
            if judge_net is not None:
                wd_p = torch.clamp((hu_pr + 50.0) / 300.0, 0.0, 1.0)
                m2 = torch.cat([br_p, wd_p], dim=1)
                pr_in = F.interpolate(m2, size=judge_res, mode="trilinear", align_corners=False) if tuple(judge_res) != RES else m2
                xj = F10.build_input_channels(pr_in, physics_ch=judge_phys)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    probs = F.softmax(judge_net(xj, return_extra=False).float(), dim=1)
                if tuple(judge_res) != RES:
                    probs = F.interpolate(probs, size=RES, mode="trilinear", align_corners=False)
                probs = probs[0]
                pred = probs.argmax(dim=0)
                gt = h101[0]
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
                ds_l = [float(dv[c]) for c in range(1, N_CLS_101) if gn[c] > 10]
                mac100 = float(np.mean(ds_l)) if ds_l else 0.0

        ds = it["dataset"]
        for k, v in [
            ("head_hu_mae", head_mae), ("brain_hu_mae", brain_mae), ("bone_hu_mae", bone_mae),
            ("psnr", psnr), ("ssim", ssim), ("hf_fft_err", hf_fft), ("grad_ratio", g_ratio),
            ("judge_mac100", mac100), ("judge_m1", m1_d),
        ]:
            all_m[k].append(v)
            by_coh[ds][k].append(v)

    out = {k: round(float(np.mean(v)), 4) for k, v in all_m.items()}
    out["n_scans"] = len(items)
    out["by_cohort"] = {ds: {k: round(float(np.mean(v)), 4) for k, v in dm.items()} for ds, dm in sorted(by_coh.items())}
    return out


def export_onnx_models(net_cpu, out_dir):
    import onnx
    import onnxruntime as ort
    from onnxruntime.transformers.float16 import convert_float_to_float16

    net_cpu.eval()
    wrap = BrowserMRI2CTExportWrapper(net_cpu).eval()
    dummy_t1 = torch.rand(1, 1, *RES, dtype=torch.float32)
    dummy_st = torch.tensor([2], dtype=torch.int64)
    with torch.no_grad():
        ref_hu, ref_win = wrap(dummy_t1, dummy_st)

    p_fp32 = os.path.join(out_dir, "pigment_mri2ct_v5_browser_10.4m_fp32.onnx")
    torch.onnx.export(
        wrap, (dummy_t1, dummy_st), p_fp32,
        input_names=["t1_mri", "style_id"],
        output_names=["ct_hu", "ct_win"],
        opset_version=17,
        do_constant_folding=True,
    )
    # Verify FP32 ONNX parity
    sess32 = ort.InferenceSession(p_fp32, providers=["CPUExecutionProvider"])
    o_hu32, o_win32 = sess32.run(None, {"t1_mri": dummy_t1.numpy(), "style_id": dummy_st.numpy()})
    diff32 = float(np.abs(o_hu32 - ref_hu.numpy()).max())

    # Convert to compact FP16 ONNX (~21 MB for fast browser WebGPU/WASM download!)
    p_fp16 = os.path.join(out_dir, "pigment_mri2ct_v5_browser_10.4m_fp16.onnx")
    m_fp32 = onnx.load(p_fp32)
    m_fp16 = convert_float_to_float16(m_fp32, keep_io_types=True, op_block_list=["InstanceNormalization", "Resize", "Softmax"])
    onnx.save(m_fp16, p_fp16)

    sess16 = ort.InferenceSession(p_fp16, providers=["CPUExecutionProvider"])
    o_hu16, _ = sess16.run(None, {"t1_mri": dummy_t1.numpy(), "style_id": dummy_st.numpy()})
    diff16 = float(np.abs(o_hu16 - ref_hu.numpy()).max())
    info = {
        "fp32_mb": round(os.path.getsize(p_fp32) / (1024 * 1024), 2),
        "fp16_mb": round(os.path.getsize(p_fp16) / (1024 * 1024), 2),
        "fp32_max_hu_diff": round(diff32, 4),
        "fp16_max_hu_diff": round(diff16, 4),
    }
    print(f"Exported ONNX: {info}", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hires-dir", default="data/v2_cache/mri2ct_v5_hires")
    ap.add_argument("--init-ckpt", default="out/mri2ct_v4/compact/mri2ct_v4_best.pt")
    ap.add_argument("--judge-ckpt", default="out/pigment101/p101-229M-160-r2/pigment101_best_mac100.pt")
    ap.add_argument("--out-dir", default="out/mri2ct_v5/browser_10m")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--gan-w", type=float, default=0.015)
    ap.add_argument("--fft-w", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=9051)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    tr_items = load_downsampled_cache(args.hires_dir, {"train", "train_extra"})
    va_items = load_downsampled_cache(args.hires_dir, {"val"})
    te_items = load_downsampled_cache(args.hires_dir, {"locked_test"})
    print(f"Loaded MRI2CT-v5-Browser cache: train={len(tr_items)} val={len(va_items)} locked_test={len(te_items)}", flush=True)

    ds_cnt = defaultdict(float)
    for it in tr_items:
        ds_cnt[it["dataset"]] += 1.0
    tr_probs = np.array([1.0 / (ds_cnt[it["dataset"]] ** 0.65) for it in tr_items], dtype=np.float64)
    tr_probs /= tr_probs.sum()

    ck_init = torch.load(args.init_ckpt, map_location=dev, weights_only=False)
    chs = tuple(ck_init["channels"])
    net = M4.MRI2CTv4Net3D(c=chs, use_tissue=False, n_styles=4).to(dev)
    net.load_state_dict(ck_init["state"])
    ema = copy.deepcopy(net).eval()
    n_par = sum(p.numel() for p in net.parameters())
    print(f"Warm-started MRI2CT-v5-Browser ({n_par/1e6:.2f}M, ch={chs}) from {args.init_ckpt}", flush=True)

    disc = M5.MultiScalePatchDisc3D(in_ch=5).to(dev)
    j_net, j_res, j_phys = M4.load_frozen_p101(args.judge_ckpt, dev)

    opt_g = OPT10.build_v10_optimizer(net, opt_name="normuon", lr=args.lr, weight_decay=1e-4, width_mult=1.0, use_mup=False)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.4, betas=(0.0, 0.99), weight_decay=1e-4)

    steps_per_ep = max(40, len(tr_items) // args.batch)
    total_steps = args.epochs * steps_per_ep
    rng = np.random.default_rng(args.seed)

    # Evaluate baseline before fine-tuning
    va0 = evaluate_split(ema, va_items, j_net, j_res, j_phys, dev)
    print(f"ep   0/{args.epochs} (v4-Lite init) | VAL Head={va0['head_hu_mae']:.1f} Br={va0['brain_hu_mae']:.2f} Bone={va0['bone_hu_mae']:.1f} FFT={va0['hf_fft_err']:.4f} GR={va0['grad_ratio']:.3f} Judge={va0['judge_mac100']:.4f}/{va0['judge_m1']:.4f}", flush=True)

    best_score = -1e9
    step = 0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        net.train(); disc.train()
        ep_l = 0.0
        for _ in range(steps_per_ep):
            step += 1
            prog = step / max(1, total_steps)
            lr_m = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_g.param_groups:
                pg["lr"] = args.lr * lr_m
            for pg in opt_d.param_groups:
                pg["lr"] = args.lr * 0.4 * lr_m

            idxs = rng.choice(len(tr_items), size=args.batch, replace=True, p=tr_probs)
            bt1, bhu, bst = [], [], []
            for idx in idxs:
                it = tr_items[int(idx)]
                t1 = it["t1_128"].astype(np.float32)
                hu = it["hu_128"].astype(np.float32)
                if rng.random() < 0.5:
                    t1 = t1[::-1].copy(); hu = hu[::-1].copy()
                g = float(rng.uniform(0.85, 1.16))
                t1 = np.clip((t1.clip(0, 1) ** g) * float(rng.uniform(0.93, 1.07)) + float(rng.uniform(-0.03, 0.03)), 0.0, 1.0)
                bt1.append(t1[None]); bhu.append(hu[None]); bst.append(it["style_id"])

            t1_t = torch.from_numpy(np.stack(bt1)).to(dev, non_blocking=True)
            hu_gt = torch.from_numpy(np.stack(bhu)).to(dev, non_blocking=True)
            st_t = torch.tensor(bst, device=dev, dtype=torch.long)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                hu_norm, m_win = net(t1_t, st_t, None)
            hu_pr = M4.blend_full_hu(hu_norm.float(), m_win.float())

            # Discriminator step
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                (dr1, dr2), _ = disc(t1_t, hu_gt, st_t)
                (df1, df2), _ = disc(t1_t, hu_pr.detach(), st_t)
                l_d = 0.5 * (
                    F.relu(1.0 - dr1.float()).mean() + F.relu(1.0 + df1.float()).mean()
                    + F.relu(1.0 - dr2.float()).mean() + F.relu(1.0 + df2.float()).mean()
                )
            l_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()

            # Generator step
            opt_g.zero_grad(set_to_none=True)
            gt_br, gt_soft, gt_bone, gt_wd = M5.hu_to_windows(hu_gt)
            pr_br, pr_soft, pr_bone, pr_wd = M5.hu_to_windows(hu_pr)
            head_w = 1.0 + 3.0 * (hu_gt > -500.0).float() + 3.0 * ((hu_gt > -200.0) & (M5.grad3d_mag(hu_gt / HU_SPAN) > 0.08)).float()
            br_w = 1.0 + 4.0 * ((hu_gt > 0.0) & (hu_gt < 80.0)).float()

            l_hu = (head_w * M5.charbonnier((hu_pr - HU_MIN) / HU_SPAN, (hu_gt - HU_MIN) / HU_SPAN)).mean()
            l_br = (br_w * M5.charbonnier(pr_br, gt_br)).mean() + 0.5 * (br_w * M5.charbonnier(m_win[:, :1].float(), gt_br)).mean()
            l_sf = M5.charbonnier(pr_soft, gt_soft).mean() + 0.5 * M5.charbonnier(m_win[:, 1:2].float(), gt_wd).mean()
            l_bn = M5.charbonnier(pr_bone, gt_bone).mean()
            l_lap = M5.laplacian_pyramid_loss(pr_br, gt_br, br_w) + 0.5 * M5.laplacian_pyramid_loss(pr_bone, gt_bone, head_w)
            l_fft = M5.fft3d_hf_loss(pr_br, gt_br) + 0.4 * M5.fft3d_hf_loss(pr_bone, gt_bone)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                (gf1, gf2), (ff1, ff2) = disc(t1_t, hu_pr, st_t)
                with torch.no_grad():
                    _, (rf1, rf2) = disc(t1_t, hu_gt, st_t)
                l_adv = -0.5 * (gf1.float().mean() + gf2.float().mean())
                l_fm = sum(F.l1_loss(a.float(), b.float()) for a, b in zip(ff1 + ff2, rf1 + rf2)) / max(1, len(ff1) + len(ff2))

            loss = 2.0 * l_hu + 2.5 * l_br + 1.0 * l_sf + 1.0 * l_bn + 1.2 * l_lap + args.fft_w * l_fft + args.gan_w * l_adv + 0.35 * l_fm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt_g.step()
            M5.update_ema(ema, net, decay=0.996)
            ep_l += float(loss.item())

        if ep % 10 == 0 or ep == args.epochs:
            va = evaluate_split(ema, va_items, j_net, j_res, j_phys, dev)
            # Balanced composite favoring Judge + Brain MAE + High-Freq FFT + Sharpness!
            score = va["judge_mac100"] - 0.008 * va["brain_hu_mae"] - 0.0012 * va["head_hu_mae"] - 0.30 * va["hf_fft_err"] + 0.08 * min(va["grad_ratio"], 0.85)
            cohs = " ".join(f"{k}:{v['head_hu_mae']:.1f}/{v['brain_hu_mae']:.2f}" for k, v in va["by_cohort"].items())
            print(
                f"ep {ep:3d}/{args.epochs} {time.time()-t0:5.0f}s loss={ep_l/steps_per_ep:.4f} | "
                f"VAL Head={va['head_hu_mae']:.1f} Br={va['brain_hu_mae']:.2f} Bone={va['bone_hu_mae']:.1f} "
                f"PSNR={va['psnr']:.2f} SSIM={va['ssim']:.4f} FFT={va['hf_fft_err']:.4f} GR={va['grad_ratio']:.3f} "
                f"Judge={va['judge_mac100']:.4f}/{va['judge_m1']:.4f} | {cohs}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                torch.save({
                    "model_name": "PIGMENT-MRI2CT-v5-Browser-10.4M",
                    "channels": list(chs), "use_tissue": False, "n_styles": 4,
                    "ep": ep, "val": va,
                    "state": {k: (v.to(torch.float16) if torch.is_floating_point(v) else v) for k, v in ema.state_dict().items()},
                }, os.path.join(args.out_dir, "mri2ct_v5_browser_best.pt"))

    # Final locked-test evaluation + ONNX FP32/FP16 export!
    ck_b = torch.load(os.path.join(args.out_dir, "mri2ct_v5_browser_best.pt"), map_location=dev, weights_only=False)
    ema.load_state_dict({k: v.float() for k, v in ck_b["state"].items()})
    te_all = evaluate_split(ema, te_items, j_net, j_res, j_phys, dev)
    te_v1 = evaluate_split(ema, [x for x in te_items if x["dataset"] in ("sunyatsen", "synthrad2023")], j_net, j_res, j_phys, dev)
    te_v2 = evaluate_split(ema, [x for x in te_items if x["dataset"] == "synthrad2025"], j_net, j_res, j_phys, dev)
    print(f"\nLOCKED TEST ALL(91): {te_all}", flush=True)
    print(f"LOCKED TEST v1(82):  Head={te_v1['head_hu_mae']:.1f} Br={te_v1['brain_hu_mae']:.2f} FFT={te_v1['hf_fft_err']:.4f} GR={te_v1['grad_ratio']:.3f} Judge={te_v1['judge_mac100']:.4f}/{te_v1['judge_m1']:.4f}", flush=True)
    print(f"LOCKED TEST v2(9):   Head={te_v2['head_hu_mae']:.1f} Br={te_v2['brain_hu_mae']:.2f} FFT={te_v2['hf_fft_err']:.4f} GR={te_v2['grad_ratio']:.3f} Judge={te_v2['judge_mac100']:.4f}/{te_v2['judge_m1']:.4f}", flush=True)

    onnx_info = export_onnx_models(ema.cpu().float(), args.out_dir)
    with open(os.path.join(args.out_dir, "locked_test_v5_browser.json"), "w") as f:
        json.dump({
            "model": "PIGMENT-MRI2CT-v5-Browser-10.4M",
            "params_m": round(n_par / 1e6, 2),
            "onnx": onnx_info,
            "val": ck_b["val"],
            "locked_test_all": te_all,
            "locked_test_v1_old": te_v1,
            "locked_test_v2_new": te_v2,
        }, f, indent=2)
    print(f"DONE MRI2CT-v5-Browser in {time.time()-t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
