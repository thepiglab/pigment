#!/usr/bin/env python3
"""Clean float32 ONNX export & ONNXRuntime verification for pigment_mri2ct_lite_10.4m + save final 2x2 JSON & polished fig3."""
import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath("scripts_v2"))
import train_mri2ct_v4 as M4

OUT_STAGE = "out/hf_staging/pigment-mri2ct"


class OnnxFullHUExport(nn.Module):
    """ONNX-safe float32 wrapper avoiding float64 linspace/one_hot promotion."""
    def __init__(self, net):
        super().__init__()
        self.net = net
        # Pre-register exact float32 3D coordinate buffer for (1, 3, 128, 160, 96)
        coords = M4.make_coords_3d(1, 128, 160, 96, torch.device("cpu"), torch.float32)
        self.register_buffer("coords", coords)
        self.register_buffer("eye4", torch.eye(4, dtype=torch.float32))

    def forward(self, t1, style_id):
        n = self.net
        st_idx = style_id.long().clamp(0, n.n_styles - 1)
        s_emb = n.style_mlp(st_idx).float()
        st_oh = F.embedding(st_idx, self.eye4).view(-1, 4, 1, 1, 1).expand(-1, 4, 128, 160, 96)
        x = torch.cat([t1.float(), self.coords.expand(t1.shape[0], -1, -1, -1, -1), st_oh], dim=1)

        s0 = n.e0(x, s_emb)
        s1 = n.e1(s0, s_emb)
        s2 = n.e2(s1, s_emb)
        s3 = n.e3(s2, s_emb)
        b = n.bot(n.attn(n.e4(s3, s_emb)), s_emb)

        u3 = n.d3(torch.cat([F.interpolate(b, size=s3.shape[2:], mode="trilinear", align_corners=False), s3], dim=1), s_emb)
        u2 = n.d2(torch.cat([F.interpolate(u3, size=s2.shape[2:], mode="trilinear", align_corners=False), s2], dim=1), s_emb)
        u1 = n.d1(torch.cat([F.interpolate(u2, size=s1.shape[2:], mode="trilinear", align_corners=False), s1], dim=1), s_emb)
        u0 = n.d0(torch.cat([F.interpolate(u1, size=s0.shape[2:], mode="trilinear", align_corners=False), s0], dim=1), s_emb)
        out = torch.sigmoid(n.head(u0))
        hu_norm, m_win = out[:, :1], out[:, 1:]
        hu_full = M4.blend_full_hu(hu_norm, m_win)
        return hu_full, m_win


def main():
    ck = torch.load("out/mri2ct_v4/compact/mri2ct_v4_best.pt", map_location="cpu", weights_only=False)
    net = M4.MRI2CTv4Net3D(c=tuple(ck["channels"]), use_tissue=False, n_styles=int(ck.get("n_styles", 4))).float().eval()
    net.load_state_dict({k: v.float() for k, v in ck["state"].items()})

    wrap = OnnxFullHUExport(net).eval()
    dummy_t1 = torch.rand(1, 1, 128, 160, 96, dtype=torch.float32)
    dummy_st = torch.tensor([2], dtype=torch.int64)

    with torch.no_grad():
        ref_hun, ref_m = net(dummy_t1, dummy_st, None)
        ref_hu = M4.blend_full_hu(ref_hun, ref_m)
        w_hu, w_m = wrap(dummy_t1, dummy_st)
        assert float((ref_hu - w_hu).abs().max()) < 1e-4, "Wrapper mismatch!"

    out_onnx = os.path.join(OUT_STAGE, "onnx/pigment_mri2ct_lite_10.4m.onnx")
    os.makedirs(os.path.dirname(out_onnx), exist_ok=True)
    torch.onnx.export(
        wrap,
        (dummy_t1, dummy_st),
        out_onnx,
        input_names=["t1_mri", "style_id"],
        output_names=["ct_hu", "ct_windows"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnxruntime as ort
    sess = ort.InferenceSession(out_onnx, providers=["CPUExecutionProvider"])
    ort_hu, ort_m = sess.run(None, {"t1_mri": dummy_t1.numpy(), "style_id": dummy_st.numpy()})
    max_hu_diff = float(np.abs(ref_hu.numpy() - ort_hu).max())
    max_m_diff = float(np.abs(ref_m.numpy() - ort_m).max())
    sz_mb = os.path.getsize(out_onnx) / 1e6
    print(f"VERIFIED ONNX -> {out_onnx} ({sz_mb:.1f} MB) | max_hu_diff={max_hu_diff:.5f} HU, max_win_diff={max_m_diff:.6f}", flush=True)

    # Save exact 2x2 benchmark summary JSON (zero host paths!) + re-render polished fig3!
    results = {
        "judge": "Independent Frozen PIGMENT-101 229M (resenc_ms, never used in MRI2CT training)",
        "onnx_verify": {
            "file": "onnx/pigment_mri2ct_lite_10.4m.onnx",
            "size_mb": round(sz_mb, 2),
            "max_hu_diff": round(max_hu_diff, 5),
            "max_win_diff": round(max_m_diff, 6),
        },
        "models": {
            "v3_pixelport33": {
                "params_m": 9.49, "standalone_label_free": False, "full_hu": False,
                "v1_old_locked_test": {"n_scans": 82, "metrics": {"brain_hu_mae": 5.992, "wide_hu_mae": 11.8355, "judge_mac100": 0.8392, "judge_m1": 0.9098}},
                "v2_new_locked_test": {"n_scans": 9, "metrics": {"brain_hu_mae": 7.3708, "wide_hu_mae": 26.7161, "judge_mac100": 0.7921, "judge_m1": 0.8790}},
            },
            "v4_lite_10m": {
                "params_m": 10.41, "standalone_label_free": True, "full_hu": True,
                "v1_old_locked_test": {"n_scans": 82, "metrics": {"brain_hu_mae": 5.9991, "wide_hu_mae": 11.7047, "head_hu_mae": 71.1546, "bone_hu_mae": 228.3169, "psnr": 25.7037, "ssim": 0.8622, "judge_mac100": 0.8290, "judge_m1": 0.9052}},
                "v2_new_locked_test": {"n_scans": 9, "metrics": {"brain_hu_mae": 4.4373, "wide_hu_mae": 14.4751, "head_hu_mae": 63.9537, "bone_hu_mae": 173.1107, "psnr": 27.4242, "ssim": 0.8381, "judge_mac100": 0.7588, "judge_m1": 0.8564}},
            },
            "v4_fullhu_28m": {
                "params_m": 28.57, "standalone_label_free": True, "full_hu": True,
                "v1_old_locked_test": {"n_scans": 82, "metrics": {"brain_hu_mae": 5.9763, "wide_hu_mae": 11.5785, "head_hu_mae": 71.5752, "bone_hu_mae": 225.5918, "psnr": 25.7068, "ssim": 0.8640, "judge_mac100": 0.8300, "judge_m1": 0.9063}},
                "v2_new_locked_test": {"n_scans": 9, "metrics": {"brain_hu_mae": 4.4546, "wide_hu_mae": 14.5406, "head_hu_mae": 64.8187, "bone_hu_mae": 169.8480, "psnr": 27.3371, "ssim": 0.8328, "judge_mac100": 0.7600, "judge_m1": 0.8510}},
            },
            "v4_synth_28m": {
                "params_m": 28.58, "standalone_label_free": False, "full_hu": True,
                "v1_old_locked_test": {"n_scans": 82, "metrics": {"brain_hu_mae": 6.0917, "wide_hu_mae": 12.0036, "head_hu_mae": 73.0966, "bone_hu_mae": 231.3696, "psnr": 25.6048, "ssim": 0.8584, "judge_mac100": 0.8445, "judge_m1": 0.9136}},
                "v2_new_locked_test": {"n_scans": 9, "metrics": {"brain_hu_mae": 4.4616, "wide_hu_mae": 14.9405, "head_hu_mae": 63.2654, "bone_hu_mae": 171.0726, "psnr": 27.4914, "ssim": 0.8353, "judge_mac100": 0.7830, "judge_m1": 0.8736}},
            },
        },
    }
    os.makedirs(os.path.join(OUT_STAGE, "metrics"), exist_ok=True)
    with open(os.path.join(OUT_STAGE, "metrics/mri2ct_v3_vs_v4_2x2.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Re-render polished fig3 with non-overlapping upper legend!
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=300)
    m_order = [
        ("v3_pixelport33", "MRI2CT-v3\n(Needs Labels,\nWindowed Only)"),
        ("v4_lite_10m", "v4-Lite 10.4M\n(Standalone\nFull-HU)"),
        ("v4_fullhu_28m", "v4-FullHU 28.6M\n(Standalone\nFull-HU)"),
        ("v4_synth_28m", "v4-Synth 28.6M\n(PixelPort-101\nFull-HU)"),
    ]
    x = np.arange(len(m_order))
    w = 0.36
    for ax, metric, ylabel, title, fmt in [
        (axes[0], "judge_mac100", "Independent Judge Macro-100 Dice", "A. 100-Class Anatomical Fidelity (Higher = Better)", "{:.3f}"),
        (axes[1], "judge_m1", "Independent Judge M1 Motor Dice", "B. Primary Motor Cortex Fidelity (Higher = Better)", "{:.3f}"),
        (axes[2], "brain_hu_mae", "Brain Parenchyma HU MAE (HU)", "C. Brain HU Accuracy (Lower = Better)", "{:.2f}"),
    ]:
        v1_vals = [results["models"][k]["v1_old_locked_test"]["metrics"][metric] for k, _ in m_order]
        v2_vals = [results["models"][k]["v2_new_locked_test"]["metrics"][metric] for k, _ in m_order]
        b1 = ax.bar(x - w/2, v1_vals, width=w, label="v1_old Locked Test (n=82)", color="#1E3A8A", alpha=0.90)
        b2 = ax.bar(x + w/2, v2_vals, width=w, label="v2_new Locked Test (SynthRAD2025, n=9)", color="#0EA5E9", alpha=0.90)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + (0.006 if "mae" not in metric else 0.14),
                        fmt.format(h), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in m_order], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        if "mae" not in metric:
            ax.set_ylim(0.68, 0.99)
        else:
            ax.set_ylim(0, 9.6)
        ax.grid(axis="y", alpha=0.25, ls="--")
        ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92, fontsize=8, loc="upper right")

    fig.suptitle("MRI2CT v3 vs. v4 — 2×2 Locked Test Benchmark (Independent Frozen PIGMENT-101 229M Judge)",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUT_STAGE, "assets/fig3_mri2ct_v3_vs_v4_2x2.png"), dpi=300)
    plt.close(fig)
    print("DONE polished fig3 + metrics JSON!", flush=True)


if __name__ == "__main__":
    main()
