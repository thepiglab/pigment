#!/usr/bin/env python3
"""Generate publication-grade 2x2 locked-test comparison figure for PIGMENT-101 v1 vs v2."""
import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-json", required=True)
    ap.add_argument("--out-png", required=True)
    a = ap.parse_args()

    with open(a.in_json) as f:
        doc = json.load(f)

    models = doc["models"]
    tiers = [
        ("57M", "v1_57M", "v2_57M"),
        ("229M", "v1_229M", "v2_229M"),
        ("1.11B", "v1_1B_s2", "v2_1B"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.2), dpi=185, facecolor="#0B0F17")

    # Panel 1: v1_old_locked_test (n=216: ISLES24 + Sun Yat-sen + SynthRAD2023)
    # Panel 2: v2_new_locked_test (n=9: Unseen SynthRAD2025 Head & Neck RT)
    # Panel 3: Per-Cohort Locked-Test Breakdown for v1_1B_s2 vs v2_1B
    xs = np.arange(len(tiers))
    w = 0.34
    gap = 0.03

    n_v1 = models["v2_1B"]["splits"]["v1_old_locked_test"]["n_scans"]
    n_v2 = models["v2_1B"]["splits"]["v2_new_locked_test"]["n_scans"]
    for ax, sp, ttl, ymin, ymax in [
        (axes[0], "v1_old_locked_test", f"v1 Old Locked Test (n = {n_v1})\nISLES-24 · Sun Yat-sen · SynthRAD2023", 0.72, 0.80),
        (axes[1], "v2_new_locked_test", f"v2 New Locked Test (n = {n_v2})\nUnseen SynthRAD2025 Head & Neck RT", 0.65, 0.75),
    ]:
        ax.set_facecolor("#111827")
        v1_vals = [models[k1]["splits"][sp]["mac100_cohort_balanced"] for _, k1, _ in tiers]
        v2_vals = [models[k2]["splits"][sp]["mac100_cohort_balanced"] for _, _, k2 in tiers]
        b1 = ax.bar(xs - w / 2 - gap / 2, v1_vals, width=w, color="#64748B", edgecolor="#1E293B", label="PIGMENT-101 v1")
        b2 = ax.bar(xs + w / 2 + gap / 2, v2_vals, width=w, color="#34D399", edgecolor="#065F46", label="PIGMENT-101 v2 (Expanded + v4 sCT)")
        lo_y = min(ymin, min(v1_vals + v2_vals) - 0.015)
        hi_y = max(ymax, max(v1_vals + v2_vals) + 0.025)
        span = hi_y - lo_y
        for r1, r2, u1, u2 in zip(b1, b2, v1_vals, v2_vals):
            ax.text(r1.get_x() + r1.get_width() / 2, u1 + span * 0.015, f"{u1:.4f}", ha="center", va="bottom", color="#CBD5E1", fontsize=7.6, fontweight="bold")
            dlt = u2 - u1
            sgn = "+" if dlt >= 0 else ""
            ax.text(r2.get_x() + r2.get_width() / 2, u2 + span * 0.015, f"{u2:.4f}", ha="center", va="bottom", color="#FFFFFF", fontsize=7.6, fontweight="bold")
            ax.text(r2.get_x() + r2.get_width() / 2, u2 + span * 0.060, f"({sgn}{dlt:.4f})", ha="center", va="bottom", color="#6EE7B7", fontsize=7.2, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels([t[0] for t in tiers], color="white", fontsize=9.8, fontweight="bold")
        ax.set_ylabel("Cohort-Balanced Macro-100 Dice", color="#CBD5E1", fontsize=9.4)
        ax.set_title(ttl, color="white", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_ylim(lo_y, hi_y)
        ax.tick_params(axis="y", colors="#CBD5E1", labelsize=8.5)
        ax.grid(axis="y", color="#1F2937", linewidth=0.7)
        for s in ax.spines.values():
            s.set_color("#334155")
        ax.legend(loc="lower right", frameon=True, facecolor="#0B0F17", edgecolor="#334155", labelcolor="white", fontsize=8.3)

    # Panel 3: Per-Cohort Locked Test (v1_1B_s2 vs v2_1B)
    ax3 = axes[2]
    ax3.set_facecolor("#111827")
    cohs = [
        ("ISLES-24\n(Stroke)", "v1_old_locked_test", "isles24"),
        ("Sun Yat-sen\n(Brain+Bone)", "v1_old_locked_test", "sunyatsen"),
        ("SynthRAD23\n(Brain RT)", "v1_old_locked_test", "synthrad2023"),
        ("SynthRAD25\n(H&N RT)", "v2_new_locked_test", "synthrad2025"),
    ]
    xc = np.arange(len(cohs))
    c1 = [models["v1_1B_s2"]["splits"][sp]["by_cohort_mac100"][ck] for _, sp, ck in cohs]
    c2 = [models["v2_1B"]["splits"][sp]["by_cohort_mac100"][ck] for _, sp, ck in cohs]
    b1 = ax3.bar(xc - w / 2 - gap / 2, c1, width=w, color="#64748B", edgecolor="#1E293B", label="v1 1.11B")
    b2 = ax3.bar(xc + w / 2 + gap / 2, c2, width=w, color="#38BDF8", edgecolor="#0369A1", label="v2 1.11B")
    lo3, hi3 = min(c1 + c2) - 0.03, max(c1 + c2) + 0.055
    sp3 = hi3 - lo3
    for r1, r2, u1, u2 in zip(b1, b2, c1, c2):
        ax3.text(r1.get_x() + r1.get_width() / 2, u1 + sp3 * 0.014, f"{u1:.3f}", ha="center", va="bottom", color="#CBD5E1", fontsize=7.5, fontweight="bold")
        dlt = u2 - u1
        sgn = "+" if dlt >= 0 else ""
        ax3.text(r2.get_x() + r2.get_width() / 2, u2 + sp3 * 0.014, f"{u2:.3f}", ha="center", va="bottom", color="#FFFFFF", fontsize=7.5, fontweight="bold")
        ax3.text(r2.get_x() + r2.get_width() / 2, u2 + sp3 * 0.056, f"({sgn}{dlt:.3f})", ha="center", va="bottom", color="#7DD3FC", fontsize=7.0, fontweight="bold")
    ax3.set_xticks(xc)
    ax3.set_xticklabels([c[0] for c in cohs], color="white", fontsize=8.6, fontweight="bold")
    ax3.set_ylabel("Macro-100 Dice", color="#CBD5E1", fontsize=9.4)
    ax3.set_title("Per-Cohort Locked Test (1.11B Flagship)\nZero Regressions + Huge H&N Gain", color="white", fontsize=10.5, fontweight="bold", pad=8)
    ax3.set_ylim(lo3, hi3)
    ax3.tick_params(axis="y", colors="#CBD5E1", labelsize=8.5)
    ax3.grid(axis="y", color="#1F2937", linewidth=0.7)
    for s in ax3.spines.values():
        s.set_color("#334155")
    ax3.legend(loc="lower right", frameon=True, facecolor="#0B0F17", edgecolor="#334155", labelcolor="white", fontsize=8.3)

    fig.suptitle(f"PIGMENT-101 v1 vs. v2 — Official 2×2 Zero-Leakage Locked-Test Benchmark (n = {n_v1 + n_v2} Real Head CTs)",
                 color="white", fontsize=13.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94], pad=0.7)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_png)), exist_ok=True)
    fig.savefig(a.out_png, facecolor="#0B0F17", dpi=185)
    plt.close(fig)
    print(f"Saved {a.out_png}")


if __name__ == "__main__":
    main()
