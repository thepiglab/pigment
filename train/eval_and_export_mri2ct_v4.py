#!/usr/bin/env python3
"""Evaluate MRI2CT-v3 vs MRI2CT-v4 (FullHU, Lite, Synth) on BOTH v1_old and v2_new locked tests,
export clean zero-path FP16 checkpoints & verified ONNX, render 3 publication showcase figures,
and package interactive full-HU locked-test slice stacks for the Hugging Face Space.
"""
import base64
import json
import math
import os
import sys
import time
import zlib
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, os.path.abspath("tools/m1"))
sys.path.insert(0, os.path.abspath("scripts_v2"))
import train_mri2ct_v9 as M9
import train_mri2ct_v4 as M4
import train_v10_frontier as F10
import prepare_ham101_dataset as P101

MANIFEST = "data/v2_splits/manifest_v2.json"
CACHE_DIR = "data/v2_cache/mri2ct_fullhu"
JUDGE_CKPT = "out/pigment101/p101-229M-160-r2/pigment101_best_mac100.pt"
OUT_STAGE = "out/hf_staging/pigment-mri2ct"
MASTER = M4.MASTER
MARGIN_LO = M4.MARGIN_LO
HU_MIN, HU_MAX, HU_SPAN = M4.HU_MIN, M4.HU_MAX, M4.HU_SPAN


class OnnxFullHUWrapper(nn.Module):
    """Clean standalone ONNX wrapper: (t1 [1,1,128,160,96] float32, style_id [1] int64) -> (hu_full, m_win)."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, t1, style_id):
        hu_norm, m_win = self.net(t1, style_id, None)
        hu_full = M4.blend_full_hu(hu_norm, m_win)
        return hu_full, m_win


def load_v4_model(ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    net = M4.MRI2CTv4Net3D(
        c=tuple(ck["channels"]),
        use_tissue=bool(ck["use_tissue"]),
        n_styles=int(ck.get("n_styles", 4)),
    ).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck


def load_v3_model(ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    c0 = int(ck["state"]["out.weight"].shape[1])
    chs = tuple(ck.get("channels", (c0, c0 * 2, c0 * 4, c0 * 8)))
    net = M9.MRI2CTNet3D(c=chs).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck


@torch.no_grad()
def eval_model_detailed(name, kind, net, items, j_net, j_res, j_phys, dev):
    """Evaluate a v3 or v4 MRI2CT model on a list of full-HU items."""
    ox, oy, oz = MARGIN_LO
    sx, sy, sz = MASTER
    per_scan = {}
    by_coh = defaultdict(lambda: defaultdict(list))
    all_m = defaultdict(list)

    for it in items:
        t1 = it["t1"][:, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32) / 255.0
        m_gt = it["m"][:, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32) / 255.0
        hu_gt = it["hu"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32)[None]
        h101 = it["ham101"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.int64)
        cls33 = it["cls33"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.int64)
        st = int(it["style_id"])

        t1_t = torch.from_numpy(t1[None]).to(dev)
        hu_gt_t = torch.from_numpy(hu_gt[None]).to(dev)
        m_gt_t = torch.from_numpy(m_gt[None]).to(dev)
        h101_t = torch.from_numpy(h101[None]).to(dev)
        cls33_t = torch.from_numpy(cls33[None]).to(dev)
        st_t = torch.tensor([st], device=dev)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            if kind == "v3":
                st_v3 = torch.tensor([min(st, 2)], device=dev)
                pr_m = net(t1_t, cls33_t, st_v3).float()
                pr_hu = None
            else:
                pr_hun, pr_m = net(t1_t, st_t, h101_t if net.use_tissue else None)
                pr_hun = pr_hun.float()
                pr_m = pr_m.float()
                pr_hu = M4.blend_full_hu(pr_hun, pr_m)

        brain_mask = (h101_t > 0).unsqueeze(1)
        brain_hu_mae = float(((pr_m[:, :1] - m_gt_t[:, :1]).abs() * 80.0)[brain_mask].mean().item())
        wide_mae = float(((pr_m[:, 1:2] - m_gt_t[:, 1:2]).abs() * 300.0).mean().item())

        if pr_hu is not None:
            head_mask = hu_gt_t > -500.0
            bone_mask = hu_gt_t > 250.0
            head_mae = float((pr_hu - hu_gt_t).abs()[head_mask].mean().item())
            bone_mae = float((pr_hu - hu_gt_t).abs()[bone_mask].mean().item()) if bone_mask.any() else 0.0
            mse = float(((pr_hu - hu_gt_t) ** 2)[head_mask].mean().item())
            psnr = 10.0 * math.log10((HU_SPAN ** 2) / max(mse, 1e-6))
            ssim = M4.ssim_3d_fast(pr_hu, hu_gt_t, data_range=HU_SPAN)
        else:
            head_mae = bone_mae = psnr = ssim = None

        # Independent Frozen PIGMENT-101 229M Judge
        pr_in = F.interpolate(pr_m, size=j_res, mode="trilinear", align_corners=False) if tuple(j_res) != MASTER else pr_m
        xj = F10.build_input_channels(pr_in, physics_ch=j_phys)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            probs = F.softmax(j_net(xj, return_extra=False).float(), dim=1)
        if tuple(j_res) != MASTER:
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
        gc = torch.bincount(gf, minlength=M4.N_CLS_101).float()
        pc = torch.bincount(pf, minlength=M4.N_CLS_101).float()
        mc = torch.bincount(gf[pf == gf], minlength=M4.N_CLS_101).float()
        dv = ((2.0 * mc + 1e-6) / (pc + gc + 1e-6)).cpu().numpy()
        gn = gc.cpu().numpy()
        mac100 = float(np.mean([float(dv[c]) for c in range(1, M4.N_CLS_101) if gn[c] > 10]))

        row = {
            "brain_hu_mae": brain_hu_mae,
            "wide_hu_mae": wide_mae,
            "head_hu_mae": head_mae,
            "bone_hu_mae": bone_mae,
            "psnr": psnr,
            "ssim": ssim,
            "judge_mac100": mac100,
            "judge_m1": m1_d,
            "dataset": it["dataset"],
        }
        per_scan[it["scan_id"]] = row
        for k in ("brain_hu_mae", "wide_hu_mae", "head_hu_mae", "bone_hu_mae", "psnr", "ssim", "judge_mac100", "judge_m1"):
            if row[k] is not None:
                all_m[k].append(row[k])
                by_coh[it["dataset"]][k].append(row[k])

    out = {
        "n_scans": len(items),
        "metrics": {k: round(float(np.mean(v)), 4) for k, v in all_m.items()},
        "by_cohort": {
            ds: {k: round(float(np.mean(v)), 4) for k, v in dm.items()}
            for ds, dm in sorted(by_coh.items())
        },
        "per_scan": {sid: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for sid, r in sorted(per_scan.items())},
    }
    return out


def window_img(hu, lo, hi):
    return np.clip((hu - lo) / (hi - lo), 0.0, 1.0)


@torch.no_grad()
def render_visuals_and_space_samples(net_full, items_test, results, dev):
    """Render publication showcase PNGs + package compact full-HU 3D demo cases for HF Space."""
    assets_dir = os.path.join(OUT_STAGE, "assets")
    space_data_dir = os.path.join(OUT_STAGE, "space_samples")
    os.makedirs(assets_dir, exist_ok=True)
    os.makedirs(space_data_dir, exist_ok=True)

    # Pick 1 clean representative locked_test patient from each cohort (Sun Yat-sen, SynthRAD2023, SynthRAD2025)
    picks = []
    for ds_want, label in [
        ("sunyatsen", "Sun Yat-sen (Soft-Tissue Kernel)"),
        ("synthrad2023", "SynthRAD2023 (Brain RT)"),
        ("synthrad2025", "SynthRAD2025 (Head & Neck RT)"),
    ]:
        cands = [it for it in items_test if it["dataset"] == ds_want]
        if cands:
            # Prefer brain kernel (style 0) for Sun Yat-sen
            if ds_want == "sunyatsen":
                s0 = [c for c in cands if c["style_id"] == 0]
                if s0:
                    cands = s0
            picks.append((cands[len(cands) // 2], label))

    ox, oy, oz = MARGIN_LO
    sx, sy, sz = MASTER

    # Run flagship Full-HU inference on all 3 picks
    preds = []
    space_index = []
    for idx, (it, label) in enumerate(picks):
        t1 = it["t1"][:, ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32) / 255.0
        hu_gt = it["hu"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.float32)
        h101 = it["ham101"][ox:ox+sx, oy:oy+sy, oz:oz+sz].astype(np.uint8)
        st = int(it["style_id"])

        t1_t = torch.from_numpy(t1[None]).to(dev)
        st_t = torch.tensor([st], device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pr_hun, pr_m = net_full(t1_t, st_t, None)
            pr_hu = M4.blend_full_hu(pr_hun.float(), pr_m.float())[0, 0].cpu().numpy()
        preds.append((it, label, t1[0], pr_hu, hu_gt, h101))

        # Package compact 3D volume (int16 HU zlib+base64 -> ~1.5 MB per full 3D scan!) for interactive HF Space!
        case_slug = f"case_{idx+1}_{it['dataset']}"
        head_mask = hu_gt > -500.0
        brain_mask = h101 > 0
        brain_mae = float(np.abs(np.clip(pr_hu, 0, 80) - np.clip(hu_gt, 0, 80))[brain_mask].mean())
        head_mae = float(np.abs(pr_hu - hu_gt)[head_mask].mean())
        mse = float(((pr_hu - hu_gt) ** 2)[head_mask].mean())
        psnr = 10.0 * math.log10((HU_SPAN ** 2) / max(mse, 1e-6))

        # Downsample slightly to (96, 120, 72) for instant browser Space loading (~450 KB per scan!)
        def _ds(arr, is_u8=False):
            t = torch.from_numpy(arr[None, None].astype(np.float32))
            t = F.interpolate(t, size=(96, 120, 72), mode="trilinear", align_corners=False)[0, 0].numpy()
            if is_u8:
                return np.clip(np.rint(t * 255.0), 0, 255).astype(np.uint8)
            return np.clip(np.rint(t), -1024, 2048).astype(np.int16)

        t1_u8 = _ds(t1[0], is_u8=True)
        pr_i16 = _ds(pr_hu, is_u8=False)
        gt_i16 = _ds(hu_gt, is_u8=False)
        np.savez_compressed(
            os.path.join(space_data_dir, f"{case_slug}.npz"),
            t1_u8=t1_u8,
            pred_hu_i16=pr_i16,
            gt_hu_i16=gt_i16,
        )
        space_index.append({
            "slug": case_slug,
            "label": label,
            "dataset": it["dataset"],
            "split": "locked_test",
            "style_id": st,
            "shape": [96, 120, 72],
            "head_hu_mae": round(head_mae, 1),
            "brain_hu_mae": round(brain_mae, 2),
            "psnr_db": round(psnr, 2),
        })

    with open(os.path.join(space_data_dir, "index.json"), "w") as f:
        json.dump(space_index, f, indent=2)

    # === FIGURE 1: Multi-Cohort Locked-Test MRI -> Full-HU sCT Showcase ===
    fig, axes = plt.subplots(len(preds), 6, figsize=(17.5, 3.3 * len(preds)), dpi=300, facecolor="#0B0F17")
    col_titles = [
        "Input T1w MRI",
        "Predicted sCT\n(Brain 0..80 HU)",
        "Ground-Truth CT\n(Brain 0..80 HU)",
        "Predicted sCT\n(Bone -400..1600 HU)",
        "Ground-Truth CT\n(Bone -400..1600 HU)",
        "Signed Error\n(sCT − GT, ±120 HU)",
    ]
    for r_i, (it, label, t1_v, pr_hu, gt_hu, h101) in enumerate(preds):
        # Pick crisp mid-ventricle/motor axial slice
        z_sl = int(sz * 0.56)
        sl_t1 = np.rot90(t1_v[:, :, z_sl])
        sl_pr = np.rot90(pr_hu[:, :, z_sl])
        sl_gt = np.rot90(gt_hu[:, :, z_sl])
        sl_err = sl_pr - sl_gt

        imgs = [
            (sl_t1, "gray", 0.0, 1.0),
            (window_img(sl_pr, 0, 80), "gray", 0.0, 1.0),
            (window_img(sl_gt, 0, 80), "gray", 0.0, 1.0),
            (window_img(sl_pr, -400, 1600), "gray", 0.0, 1.0),
            (window_img(sl_gt, -400, 1600), "gray", 0.0, 1.0),
            (sl_err, "RdBu_r", -120.0, 120.0),
        ]
        for c_i, (im, cmap, vmin, vmax) in enumerate(imgs):
            ax = axes[r_i, c_i] if len(preds) > 1 else axes[c_i]
            ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#222B3A")
            if r_i == 0:
                ax.set_title(col_titles[c_i], color="white", fontsize=10.5, fontweight="bold", pad=8)
            if c_i == 0:
                ax.set_ylabel(label, color="#E2E8F0", fontsize=9.5, fontweight="bold", labelpad=8)

    fig.suptitle("PIGMENT-MRI2CT v4 (Standalone Label-Free Full-HU 3D Synthesis) — Held-Out Locked Test Cases",
                 color="white", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(os.path.join(assets_dir, "fig1_mri2ct_showcase_windows.png"), dpi=300, facecolor="#0B0F17")
    plt.close(fig)

    # === FIGURE 2: Tri-Planar Full-HU + 4-Style Conditioning ===
    if preds:
        it, label, t1_v, pr_hu, gt_hu, h101 = preds[1] if len(preds) > 1 else preds[0]
        t1_t = torch.from_numpy(t1_v[None, None]).to(dev)
        style_names = ["Style 0: Brain Soft", "Style 1: Bone Sharp", "Style 2: Brain RT", "Style 3: Head+Neck RT"]
        fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6), dpi=300, facecolor="#0B0F17")
        cx, cy, cz = sx // 2, sy // 2, int(sz * 0.56)
        tri = [
            ("Input MRI (Axial)", np.rot90(t1_v[:, :, cz]), "gray", 0, 1),
            ("sCT Axial (Brain+Bone)", np.rot90(window_img(pr_hu[:, :, cz], -150, 450)), "gray", 0, 1),
            ("sCT Coronal (Bone)", np.rot90(window_img(pr_hu[:, cy, :], -400, 1600)), "gray", 0, 1),
            ("sCT Sagittal (Bone)", np.rot90(window_img(pr_hu[cx, :, :], -400, 1600)), "gray", 0, 1),
        ]
        for c_i, (ttl, im, cm, lo, hi) in enumerate(tri):
            ax = axes[0, c_i]
            ax.imshow(im, cmap=cm, vmin=lo, vmax=hi, interpolation="bilinear")
            ax.set_title(ttl, color="white", fontsize=10.5, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])

        for st_i, st_name in enumerate(style_names):
            st_t = torch.tensor([st_i], device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                hun, mw = net_full(t1_t, st_t, None)
                s_hu = M4.blend_full_hu(hun.float(), mw.float())[0, 0].cpu().numpy()
            ax = axes[1, st_i]
            ax.imshow(np.rot90(window_img(s_hu[:, :, cz], 0, 80)), cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
            ax.set_title(f"{st_name}\n(Brain 0..80 HU)", color="#93C5FD", fontsize=10, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])

        fig.suptitle("PIGMENT-MRI2CT v4: 3D Tri-Planar Full-HU Fidelity & 4-Style Scanner Conditioning",
                     color="white", fontsize=13.5, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.945])
        fig.savefig(os.path.join(assets_dir, "fig2_mri2ct_3plane_styles.png"), dpi=300, facecolor="#0B0F17")
        plt.close(fig)

    # === FIGURE 3: Quantitative 2x2 Benchmark (v3 vs v4-FullHU vs v4-Lite vs v4-Synth) ===
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)
    m_order = [
        ("v3_pixelport33", "MRI2CT-v3\n(Needs Labels,\nWindowed Only)", "#94A3B8"),
        ("v4_lite_10m", "v4-Lite 10.4M\n(Standalone\nFull-HU)", "#3B82F6"),
        ("v4_fullhu_28m", "v4-FullHU 28.6M\n(Standalone\nFull-HU)", "#1D4ED8"),
        ("v4_synth_28m", "v4-Synth 28.6M\n(PixelPort-101\nFull-HU)", "#10B981"),
    ]
    present = [(k, lab, col) for k, lab, col in m_order if k in results["models"]]
    x = np.arange(len(present))
    w = 0.36
    for ax, metric, ylabel, title, fmt in [
        (axes[0], "judge_mac100", "Independent Judge Macro-100 Dice", "A. 100-Class Anatomical Fidelity (Higher = Better)", "{:.3f}"),
        (axes[1], "judge_m1", "Independent Judge M1 Motor Dice", "B. Primary Motor Cortex Fidelity (Higher = Better)", "{:.3f}"),
        (axes[2], "brain_hu_mae", "Brain Parenchyma HU MAE (HU)", "C. Brain HU Accuracy (Lower = Better)", "{:.2f}"),
    ]:
        v1_vals = [results["models"][k]["v1_old_locked_test"]["metrics"].get(metric, 0.0) for k, _, _ in present]
        v2_vals = [results["models"][k]["v2_new_locked_test"]["metrics"].get(metric, 0.0) for k, _, _ in present]
        b1 = ax.bar(x - w/2, v1_vals, width=w, label="v1_old Locked Test (n=82)", color="#1E3A8A", alpha=0.88)
        b2 = ax.bar(x + w/2, v2_vals, width=w, label="v2_new Locked Test (SynthRAD2025, n=9)", color="#0EA5E9", alpha=0.88)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + (0.008 if "mae" not in metric else 0.12),
                        fmt.format(h), ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab, _ in present], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        if "mae" not in metric:
            ax.set_ylim(0.65, 0.96)
        else:
            ax.set_ylim(0, max(v1_vals + v2_vals) * 1.25)
        ax.grid(axis="y", alpha=0.25, ls="--")
        ax.legend(frameon=False, fontsize=8, loc="lower right" if "mae" not in metric else "upper right")

    fig.suptitle("MRI2CT v3 vs. v4 — 2×2 Locked Test Benchmark (Independent Frozen PIGMENT-101 229M Judge)",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(assets_dir, "fig3_mri2ct_v3_vs_v4_2x2.png"), dpi=300)
    plt.close(fig)
    print(f"Rendered all 3 showcase figures -> {assets_dir} & {len(space_index)} Space 3D samples -> {space_data_dir}", flush=True)


def save_clean_fp16_ckpt(src_ckpt, dst_ckpt):
    ck = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    clean = {
        "model_name": ck["model_name"],
        "mode": ck["mode"],
        "compact": bool(ck["compact"]),
        "channels": list(ck["channels"]),
        "use_tissue": bool(ck["use_tissue"]),
        "n_styles": int(ck["n_styles"]),
        "hu_min": float(ck["hu_min"]),
        "hu_max": float(ck["hu_max"]),
        "n_params": int(ck["n_params"]),
        "best_ep": int(ck["best_ep"]),
        "val": ck["val"],
        "state": {k: (v.half() if v.is_floating_point() else v) for k, v in ck["state"].items()},
    }
    os.makedirs(os.path.dirname(dst_ckpt), exist_ok=True)
    torch.save(clean, dst_ckpt)
    print(f"Saved clean FP16 ckpt -> {dst_ckpt} ({os.path.getsize(dst_ckpt)/1e6:.1f} MB)", flush=True)


def export_verified_onnx(net_lite, out_onnx):
    os.makedirs(os.path.dirname(out_onnx), exist_ok=True)
    net_cpu = net_lite.cpu().eval()
    wrap = OnnxFullHUWrapper(net_cpu).eval()
    dummy_t1 = torch.rand(1, 1, 128, 160, 96, dtype=torch.float32)
    dummy_st = torch.tensor([2], dtype=torch.long)
    with torch.no_grad():
        ref_hu, ref_m = wrap(dummy_t1, dummy_st)

    torch.onnx.export(
        wrap,
        (dummy_t1, dummy_st),
        out_onnx,
        input_names=["t1_mri", "style_id"],
        output_names=["ct_hu", "ct_windows"],
        opset_version=17,
        do_constant_folding=True,
    )
    import onnxruntime as ort
    sess = ort.InferenceSession(out_onnx, providers=["CPUExecutionProvider"])
    ort_hu, ort_m = sess.run(None, {"t1_mri": dummy_t1.numpy(), "style_id": dummy_st.numpy()})
    max_hu_diff = float(np.abs(ref_hu.numpy() - ort_hu).max())
    max_m_diff = float(np.abs(ref_m.numpy() - ort_m).max())
    sz_mb = os.path.getsize(out_onnx) / 1e6
    print(f"Exported & verified ONNX -> {out_onnx} ({sz_mb:.1f} MB) | max_hu_diff={max_hu_diff:.4f} HU, max_win_diff={max_m_diff:.6f}", flush=True)
    return {"onnx_mb": round(sz_mb, 2), "max_hu_diff": round(max_hu_diff, 4), "max_win_diff": round(max_m_diff, 6)}


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(OUT_STAGE, exist_ok=True)

    # Load full-HU items with cls33 as well for v3 baseline evaluation
    with open(MANIFEST) as f:
        man = json.load(f)

    def _load(era_filter, split_name):
        items = []
        for e in man["entries"]:
            if e.get("split") != split_name:
                continue
            if era_filter and e.get("split_era", "v1_old") != era_filter:
                continue
            if e.get("dataset") not in ("sunyatsen", "synthrad2023", "synthrad2025"):
                continue
            key = e["scan_id"].replace("::", "__").replace("/", "_")
            p = os.path.join(CACHE_DIR, f"{key}.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p)
            items.append({
                "scan_id": e["scan_id"], "dataset": e["dataset"], "split_era": e.get("split_era", "v1_old"),
                "hu": z["hu"], "t1": z["t1"], "m": z["m"], "ham101": z["ham101"], "cls33": z["cls33"],
                "style_id": int(z["style_id"]),
            })
        return items

    v1_test = _load("v1_old", "locked_test")
    v2_test = _load("v2_new", "locked_test")
    print(f"Loaded Locked Tests: v1_old={len(v1_test)}, v2_new={len(v2_test)}", flush=True)

    j_net, j_res, j_phys = M4.load_frozen_p101(JUDGE_CKPT, dev)

    models_spec = [
        ("v3_pixelport33", "v3", "out/v12/v12-m2c-v3-hi/mri2ct_v3_best.pt"),
        ("v4_fullhu_28m", "v4", "out/mri2ct_v4/fullhu/mri2ct_v4_best.pt"),
        ("v4_lite_10m", "v4", "out/mri2ct_v4/compact/mri2ct_v4_best.pt"),
        ("v4_synth_28m", "v4", "out/mri2ct_v4/synth/mri2ct_v4_best.pt"),
    ]
    results = {"models": {}, "onnx_verify": None}
    net_full_saved = None
    net_lite_saved = None

    for name, kind, ckpt_p in models_spec:
        if not os.path.exists(ckpt_p):
            continue
        net, ck = load_v3_model(ckpt_p, dev) if kind == "v3" else load_v4_model(ckpt_p, dev)
        n_params = sum(p.numel() for p in net.parameters())
        r1 = eval_model_detailed(name, kind, net, v1_test, j_net, j_res, j_phys, dev)
        r2 = eval_model_detailed(name, kind, net, v2_test, j_net, j_res, j_phys, dev)
        results["models"][name] = {
            "params_m": round(n_params / 1e6, 2),
            "standalone_label_free": (kind == "v4" and not net.use_tissue),
            "full_hu": (kind == "v4"),
            "v1_old_locked_test": r1,
            "v2_new_locked_test": r2,
        }
        print(f"\n[{name}] ({n_params/1e6:.2f}M, standalone={kind=='v4' and not net.use_tissue})", flush=True)
        print(f"  v1_old_locked_test (n={r1['n_scans']}): {r1['metrics']}", flush=True)
        print(f"  v2_new_locked_test (n={r2['n_scans']}): {r2['metrics']}", flush=True)
        if name == "v4_fullhu_28m":
            net_full_saved = net
        elif name == "v4_lite_10m":
            net_lite_saved = net
        else:
            del net
            torch.cuda.empty_cache()

    # Render showcase figures + Space interactive locked-test 3D samples
    if net_full_saved is not None:
        render_visuals_and_space_samples(net_full_saved, v1_test + v2_test, results, dev)

    # Save clean zero-path FP16 checkpoints
    save_clean_fp16_ckpt("out/mri2ct_v4/fullhu/mri2ct_v4_best.pt", os.path.join(OUT_STAGE, "pytorch/pigment_mri2ct_fullhu_28.6m.pt"))
    save_clean_fp16_ckpt("out/mri2ct_v4/compact/mri2ct_v4_best.pt", os.path.join(OUT_STAGE, "pytorch/pigment_mri2ct_lite_10.4m.pt"))
    if os.path.exists("out/mri2ct_v4/synth/mri2ct_v4_best.pt"):
        save_clean_fp16_ckpt("out/mri2ct_v4/synth/mri2ct_v4_best.pt", os.path.join(OUT_STAGE, "pytorch/pigment_mri2ct_synth_28.6m.pt"))

    # Export & verify standalone ONNX for Space / CPU inference
    if net_lite_saved is not None:
        results["onnx_verify"] = export_verified_onnx(net_lite_saved, os.path.join(OUT_STAGE, "onnx/pigment_mri2ct_lite_10.4m.onnx"))

    os.makedirs(os.path.join(OUT_STAGE, "metrics"), exist_ok=True)
    with open(os.path.join(OUT_STAGE, "metrics/mri2ct_v3_vs_v4_2x2.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL MRI2CT-v4 EVAL + EXPORT + VISUALS DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
