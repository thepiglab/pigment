#!/usr/bin/env python3
"""Population Atlas & Publication Figure Generator for Ranked MMA-to-M1 Proximity, Diameter & Routes.

100% standalone & cluster-agnostic. Aggregates any directory of `mma-m1-dist --routes` JSON files
(with optional split metadata JSON/CSV to stratify train/val/test/external cohorts with zero leakage)
and produces:
  1. `mma_m1_population_table.csv`: tidy per-hemisphere, per-rank (#1..#K) dataset
  2. `mma_m1_population_summary.json`: cohort & rank summary statistics (mean, SD, median, IQR,
     p10/p90, contact rates, and microcatheter lumen deliverability >= 0.55 / 0.65 / 0.80 mm)
  3. Publication-quality 300 DPI PNG + vector SVG figures:
     - `fig1_mma_m1_distributions.{png,svg}`: Shortest MMA->M1 distance histogram/KDE,
       Rank #1..#5 distinct-branch distance distributions, and sub-voxel MMA lumen diameters
     - `fig2_lateral_head_heatmaps.{png,svg}`: Side-of-head canonical lateral (AP, SI) cranial
       heatmaps for overall Rank #1 (with M1 zone contour) + individual Rank #1..#5 panels
     - `fig3_endovascular_routes_atlas.{png,svg}`: Catheter path length vs M1 proximity Pareto
       frontier, tortuosity & sharpest bend angles, and cumulative deliverability curves
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    from scipy.ndimage import gaussian_filter
except ImportError:
    plt = None
    gaussian_filter = None


def _stats(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    q10, q25, q50, q75, q90 = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 3),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 3),
        "median": round(float(q50), 3),
        "iqr": [round(float(q25), 3), round(float(q75), 3)],
        "p10": round(float(q10), 3),
        "p90": round(float(q90), 3),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
    }


def load_split_map(split_path: Optional[str]) -> Dict[str, Tuple[str, str]]:
    """Optional mapping `scan_id -> (split, cohort)` from manifest JSON or CSV."""
    if not split_path or not os.path.exists(split_path):
        return {}
    out: Dict[str, Tuple[str, str]] = {}
    if split_path.endswith(".json"):
        with open(split_path) as f:
            doc = json.load(f)
        entries = doc.get("entries", doc if isinstance(doc, list) else [])
        for e in entries:
            sid = str(e.get("scan_id", ""))
            sp = str(e.get("split", "unknown"))
            co = str(e.get("dataset", e.get("cohort", "unknown")))
            if sid:
                out[sid] = (sp, co)
                out[sid.replace("::", "__").replace("/", "_")] = (sp, co)
                # Also index basename stem
                stem = sid.split("::")[-1].split("/")[-1]
                for suf in (".nii.gz", ".nii"):
                    if stem.endswith(suf):
                        stem = stem[:-len(suf)]
                out[stem] = (sp, co)
    else:
        with open(split_path, newline="") as f:
            for row in csv.DictReader(f):
                sid = row.get("scan_id") or row.get("id") or ""
                if sid:
                    out[sid] = (row.get("split", "unknown"), row.get("cohort", row.get("dataset", "unknown")))
    return out


def parse_route_jsons(json_paths: List[str], split_map: Dict[str, Tuple[str, str]], method_filter: str = "") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for jp in sorted(json_paths):
        try:
            with open(jp) as f:
                doc = json.load(f)
        except Exception as e:
            print(f"  [warn] skip {jp}: {e}", flush=True)
            continue

        # Derive scan_id from output filename first (unique across cohorts like mbhseg25/image.nii.gz)
        stem = Path(jp).name
        for suf in ("_mma_routes.json", ".json"):
            if stem.endswith(suf):
                stem = stem[:-len(suf)]
        # Infer cohort/split from parent directory layout (`.../{cohort}/{split}/{scan_id}_mma_routes.json`) as fallback
        p_parts = Path(jp).parts
        fallback_split = p_parts[-2] if len(p_parts) >= 3 else "all"
        fallback_cohort = p_parts[-3] if len(p_parts) >= 3 else "cohort"
        split_name, cohort_name = split_map.get(stem, (fallback_split, fallback_cohort))

        results = doc.get("results", [])
        if not results:
            continue
        chosen = None
        if method_filter:
            for r in results:
                if method_filter in str(r.get("method", "")):
                    chosen = r
                    break
        if chosen is None:
            chosen = results[0]

        routing = chosen.get("routing")
        if not routing:
            # Fallback to rank #1 from base `report` if `--routes` wasn't passed
            rep = chosen.get("report", {})
            for side_key in ("left", "right"):
                sr = rep.get(side_key)
                if not sr:
                    continue
                d = sr.get("diameter") or {}
                rows.append({
                    "scan_id": stem,
                    "split": split_name,
                    "cohort": cohort_name,
                    "method": chosen.get("method", ""),
                    "side": side_key,
                    "rank": 1,
                    "min_dist_mm": sr.get("min_dist_mm"),
                    "contact": bool(sr.get("contact", False)),
                    "segment_name": sr.get("segment_name", ""),
                    "division": sr.get("division", ""),
                    "strahler_order": sr.get("strahler_order", 0),
                    "lumen_mm": d.get("estimated_lumen_mm"),
                    "lumen_unc_mm": d.get("uncertainty_mm"),
                    "lumen_method": d.get("method", ""),
                    "lumen_conf": d.get("confidence", ""),
                    "direct_cta_lumen_mm": d.get("direct_cta_lumen_mm"),
                    "groove_width_mm": d.get("groove_width_mm"),
                    "groove_depth_mm": d.get("groove_depth_mm"),
                    "entry_kind": "",
                    "path_length_mm": None,
                    "pterion_to_target_mm": None,
                    "tortuosity_index": None,
                    "num_bifurcations": None,
                    "max_turn_angle_deg": None,
                    "min_route_lumen_mm": None,
                    "bridged_gap_mm": None,
                    "mma_ap_norm": None,
                    "mma_si_norm": None,
                    "mma_az_deg": None,
                    "mma_el_deg": None,
                    "m1_ap_norm": None,
                    "m1_si_norm": None,
                })
            continue

        for side_key in ("left", "right"):
            srep = routing.get(side_key)
            if not srep:
                continue
            for t in srep.get("ranked", []):
                d = t.get("diameter") or {}
                rt = t.get("route") or {}
                cm = t.get("canonical_mma") or {}
                c1 = t.get("canonical_m1") or {}
                rows.append({
                    "scan_id": stem,
                    "split": split_name,
                    "cohort": cohort_name,
                    "method": chosen.get("method", ""),
                    "side": side_key,
                    "rank": int(t.get("rank", 1)),
                    "min_dist_mm": t.get("min_dist_mm"),
                    "contact": bool(t.get("contact", False)),
                    "segment_name": t.get("segment_name", ""),
                    "division": t.get("division", ""),
                    "strahler_order": int(t.get("strahler_order", 0)),
                    "lumen_mm": d.get("estimated_lumen_mm"),
                    "lumen_unc_mm": d.get("uncertainty_mm"),
                    "lumen_method": d.get("method", ""),
                    "lumen_conf": d.get("confidence", ""),
                    "direct_cta_lumen_mm": d.get("direct_cta_lumen_mm"),
                    "groove_width_mm": d.get("groove_width_mm"),
                    "groove_depth_mm": d.get("groove_depth_mm"),
                    "entry_kind": rt.get("entry_kind", srep.get("entry_kind", "")),
                    "path_length_mm": rt.get("path_length_mm"),
                    "pterion_to_target_mm": rt.get("pterion_to_target_mm"),
                    "tortuosity_index": rt.get("tortuosity_index"),
                    "num_bifurcations": rt.get("num_bifurcations"),
                    "max_turn_angle_deg": rt.get("max_turn_angle_deg"),
                    "min_route_lumen_mm": rt.get("min_route_lumen_mm"),
                    "bridged_gap_mm": rt.get("bridged_gap_mm"),
                    "mma_ap_norm": cm.get("lateral_ap_norm"),
                    "mma_si_norm": cm.get("lateral_si_norm"),
                    "mma_az_deg": cm.get("azimuth_deg"),
                    "mma_el_deg": cm.get("elevation_deg"),
                    "m1_ap_norm": c1.get("lateral_ap_norm"),
                    "m1_si_norm": c1.get("lateral_si_norm"),
                })
    return rows


def build_summary(rows: List[Dict[str, Any]], max_rank: int = 5) -> Dict[str, Any]:
    scans = sorted(set(r["scan_id"] for r in rows))
    hemis = sorted(set((r["scan_id"], r["side"]) for r in rows))
    by_rank: Dict[str, Any] = {}
    for k in range(1, max_rank + 1):
        sub = [r for r in rows if r["rank"] == k]
        if not sub:
            continue
        lums = [r["lumen_mm"] for r in sub if r["lumen_mm"] is not None]
        dlums = [r["direct_cta_lumen_mm"] for r in sub if r["direct_cta_lumen_mm"] is not None]
        dists = [r["min_dist_mm"] for r in sub if r["min_dist_mm"] is not None]
        by_rank[f"rank_{k}"] = {
            "n_targets": len(sub),
            "min_dist_mm": _stats(dists),
            "contact_pct": round(100.0 * sum(1 for r in sub if r["contact"]) / max(len(sub), 1), 2),
            "within_5mm_pct": round(100.0 * sum(1 for v in dists if v <= 5.0) / max(len(dists), 1), 2),
            "within_10mm_pct": round(100.0 * sum(1 for v in dists if v <= 10.0) / max(len(dists), 1), 2),
            "lumen_mm": _stats(lums),
            "direct_cta_lumen_mm": _stats(dlums),
            "lumen_ge_0p55mm_pct": round(100.0 * sum(1 for v in lums if v >= 0.55) / max(len(lums), 1), 2) if lums else None,
            "lumen_ge_0p65mm_pct": round(100.0 * sum(1 for v in lums if v >= 0.65) / max(len(lums), 1), 2) if lums else None,
            "lumen_ge_0p80mm_pct": round(100.0 * sum(1 for v in lums if v >= 0.80) / max(len(lums), 1), 2) if lums else None,
            "path_length_mm": _stats([r["path_length_mm"] for r in sub if r["path_length_mm"] is not None]),
            "pterion_to_target_mm": _stats([r["pterion_to_target_mm"] for r in sub if r["pterion_to_target_mm"] is not None]),
            "tortuosity_index": _stats([r["tortuosity_index"] for r in sub if r["tortuosity_index"] is not None]),
            "num_bifurcations": _stats([float(r["num_bifurcations"]) for r in sub if r["num_bifurcations"] is not None]),
            "max_turn_angle_deg": _stats([r["max_turn_angle_deg"] for r in sub if r["max_turn_angle_deg"] is not None]),
            "min_route_lumen_mm": _stats([r["min_route_lumen_mm"] for r in sub if r["min_route_lumen_mm"] is not None]),
            "divisions": dict(sorted(
                ((d, sum(1 for r in sub if r["division"] == d)) for d in set(r["division"] for r in sub)),
                key=lambda x: -x[1],
            )),
        }

    # Split breakdown for Rank #1 (prevents train/val/test conflation)
    by_split: Dict[str, Any] = {}
    for sp in sorted(set(r["split"] for r in rows)):
        r1 = [r for r in rows if r["split"] == sp and r["rank"] == 1]
        if r1:
            by_split[sp] = {
                "n_hemispheres": len(r1),
                "min_dist_mm": _stats([r["min_dist_mm"] for r in r1 if r["min_dist_mm"] is not None]),
                "lumen_mm": _stats([r["lumen_mm"] for r in r1 if r["lumen_mm"] is not None]),
                "path_length_mm": _stats([r["path_length_mm"] for r in r1 if r["path_length_mm"] is not None]),
            }

    return {
        "n_scans": len(scans),
        "n_hemispheres": len(hemis),
        "n_ranked_rows": len(rows),
        "by_rank": by_rank,
        "by_split_rank1": by_split,
    }


def _draw_cranial_silhouette(ax) -> None:
    """Clean anatomical lateral-view cranial vault silhouette in normalized IC box coordinates."""
    # Cranial vault outline (occiput at AP=0 -> vertex at SI=1 -> forehead at AP=1)
    t = np.linspace(-0.22 * np.pi, 1.18 * np.pi, 200)
    ap = 0.50 + 0.49 * np.cos(t)
    si = 0.40 + 0.59 * np.sin(t)
    mask = si >= 0.02
    ax.plot(ap[mask], si[mask], color="#334155", lw=1.6, ls="-", alpha=0.85)
    ax.plot([ap[mask][0], ap[mask][-1]], [si[mask][0], si[mask][-1]], color="#64748b", lw=1.0, ls="--", alpha=0.5)
    # Approximate anatomical landmark markers (Pterion & Central Sulcus axis reference)
    ax.scatter([0.64], [0.22], s=36, marker="^", color="#0ea5e9", edgecolor="#0f172a", lw=0.7, zorder=6, label="Pterion (~entry)")
    ax.text(0.03, 0.04, "Posterior (Occiput)", fontsize=7.5, color="#475569")
    ax.text(0.73, 0.04, "Anterior (Frontal)", fontsize=7.5, color="#475569")
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-0.02, 1.05)
    ax.set_aspect("equal", adjustable="box")


def _kde2d_grid(xs: np.ndarray, ys: np.ndarray, n: int = 128, sigma_px: float = 5.0) -> np.ndarray:
    grid, _, _ = np.histogram2d(xs, ys, bins=n, range=[[0.0, 1.0], [0.0, 1.0]])
    if gaussian_filter is not None:
        grid = gaussian_filter(grid, sigma=sigma_px)
    mx = grid.max()
    return (grid / mx) if mx > 0 else grid


def _imshow_transparent_kde(ax, hm: np.ndarray, cmap_name: str = "inferno", max_alpha: float = 0.88) -> None:
    cmap = plt.get_cmap(cmap_name)
    rgba = cmap(np.clip(hm.T, 0.0, 1.0))
    rgba[..., 3] = np.where(hm.T > 0.04, np.power(np.clip((hm.T - 0.04) / 0.96, 0.0, 1.0), 0.65) * max_alpha, 0.0)
    ax.imshow(rgba, origin="lower", extent=[0, 1, 0, 1], zorder=2)


def generate_figures(rows: List[Dict[str, Any]], out_dir: Path, max_rank: int = 5) -> List[str]:
    if plt is None:
        print("[warn] matplotlib not available; skipping figure rendering.", flush=True)
        return []

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "figure.dpi": 150,
    })
    written: List[str] = []
    palette = ["#2563eb", "#0891b2", "#10b981", "#f59e0b", "#ef4444"]
    rng_global = np.random.default_rng(2026)

    # ------------------------------------------------------------------
    # Figure 1: Shortest Distance, Ranked Top-5 Distances, & MMA Diameters
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7))
    r1 = [r for r in rows if r["rank"] == 1 and r["min_dist_mm"] is not None]
    d1 = np.array([r["min_dist_mm"] for r in r1], dtype=np.float64)
    if d1.size > 0:
        med = float(np.median(d1))
        mean = float(np.mean(d1))
        pct5 = 100.0 * float(np.mean(d1 <= 5.0))
        hi = float(np.percentile(d1, 98.5))
        xlim_hi = max(5.0, min(8.0, np.ceil(hi * 2.0) / 2.0)) if d1.max() > 8.5 else max(5.0, float(np.ceil(d1.max())))
        d1_vis = d1[d1 <= xlim_hi]
        bins = np.linspace(0.0, xlim_hi, 32 if d1.size >= 300 else 20)
        axes[0].hist(d1_vis, bins=bins, color="#2563eb", alpha=0.82, edgecolor="white", lw=0.6)
        axes[0].axvline(med, color="#dc2626", lw=2.0, ls="--", label=f"Median = {med:.2f} mm")
        axes[0].axvline(mean, color="#0f172a", lw=1.6, ls=":", label=f"Mean = {mean:.2f} mm ({pct5:.1f}% ≤ 5 mm)")
        axes[0].set_xlim(0.0, xlim_hi)
        axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    axes[0].set_title(f"A. Shortest MMA → M1 Distance (Rank #1, n={d1.size:,} hemis)", fontsize=10.2, fontweight="bold")
    axes[0].set_xlabel("3D Euclidean Distance to M1 Surface (mm)")
    axes[0].set_ylabel("Hemisphere Count")

    rank_dists, rank_labels = [], []
    for k in range(1, max_rank + 1):
        vals = [r["min_dist_mm"] for r in rows if r["rank"] == k and r["min_dist_mm"] is not None]
        if vals:
            rank_dists.append(vals)
            rank_labels.append(f"#{k}\n(n={len(vals):,})")
    if rank_dists:
        all_d = np.concatenate([np.asarray(v, dtype=np.float64) for v in rank_dists])
        y_hi_b = max(6.0, min(14.0, float(np.ceil(np.percentile(all_d, 96.5)))))
        clipped_d = [np.clip(np.asarray(v, dtype=np.float64), 0.0, y_hi_b) for v in rank_dists]
        vp = axes[1].violinplot(clipped_d, showmeans=False, showextrema=False, widths=0.68)
        for i, body in enumerate(vp["bodies"]):
            body.set_facecolor(palette[i % len(palette)])
            body.set_alpha(0.24)
            body.set_edgecolor("none")
        for i, vals in enumerate(rank_dists):
            arr = np.asarray(vals, dtype=np.float64)
            if arr.size > 260:
                idx = np.random.default_rng(42 + i).choice(arr.size, size=260, replace=False)
                arr = arr[idx]
            arr_vis = arr[arr <= y_hi_b]
            xj = np.random.default_rng(142 + i).normal(i + 1, 0.08, size=arr_vis.size)
            axes[1].scatter(xj, arr_vis, s=7 if len(vals) > 500 else 11, alpha=0.22 if len(vals) > 500 else 0.35, color="#0f172a", edgecolors="none", zorder=2)
        bp = axes[1].boxplot(
            rank_dists, tick_labels=rank_labels, patch_artist=True, showfliers=False, widths=0.38,
            medianprops={"color": "#0f172a", "linewidth": 2.0},
            boxprops={"linewidth": 1.2, "edgecolor": "#0f172a"},
            whiskerprops={"linewidth": 1.1, "color": "#334155"},
            capprops={"linewidth": 1.1, "color": "#334155"},
            zorder=4,
        )
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(palette[i % len(palette)])
            patch.set_alpha(0.82)
        axes[1].set_ylim(-0.3, y_hi_b)
    axes[1].set_title("B. Top-K Distinct MMA Branch Proximity to M1", fontsize=10.2, fontweight="bold")
    axes[1].set_ylabel("Closest Distance to M1 (mm)")

    rank_lums, lum_labels = [], []
    for k in range(1, max_rank + 1):
        vals = [r["lumen_mm"] for r in rows if r["rank"] == k and r["lumen_mm"] is not None]
        if vals:
            rank_lums.append(vals)
            lum_labels.append(f"#{k}\n(n={len(vals):,})")
    if rank_lums:
        vp2 = axes[2].violinplot(rank_lums, showmeans=False, showextrema=False, widths=0.68)
        for i, body in enumerate(vp2["bodies"]):
            body.set_facecolor(palette[i % len(palette)])
            body.set_alpha(0.24)
            body.set_edgecolor("none")
        for i, vals in enumerate(rank_lums):
            arr = np.asarray(vals, dtype=np.float64)
            if arr.size > 260:
                idx = np.random.default_rng(100 + i).choice(arr.size, size=260, replace=False)
                arr = arr[idx]
            xj = np.random.default_rng(200 + i).normal(i + 1, 0.08, size=arr.size)
            axes[2].scatter(xj, arr, s=7 if len(vals) > 500 else 11, alpha=0.22 if len(vals) > 500 else 0.35, color="#0f172a", edgecolors="none", zorder=2)
        bp2 = axes[2].boxplot(
            rank_lums, tick_labels=lum_labels, patch_artist=True, showfliers=False, widths=0.38,
            medianprops={"color": "#0f172a", "linewidth": 2.0},
            boxprops={"linewidth": 1.2, "edgecolor": "#0f172a"},
            whiskerprops={"linewidth": 1.1, "color": "#334155"},
            capprops={"linewidth": 1.1, "color": "#334155"},
            zorder=4,
        )
        for i, patch in enumerate(bp2["boxes"]):
            patch.set_facecolor(palette[i % len(palette)])
            patch.set_alpha(0.82)
        axes[2].set_ylim(0.2, 2.35)
    axes[2].axhline(0.55, color="#16a34a", lw=1.4, ls="--", alpha=0.9, label="1.3F microcatheter (0.55 mm)", zorder=5)
    axes[2].axhline(0.80, color="#ea580c", lw=1.4, ls=":", alpha=0.9, label="2.1F microcatheter (0.80 mm)", zorder=5)
    axes[2].legend(frameon=False, fontsize=8, loc="upper right")
    axes[2].set_title("C. MMA Lumen Diameter at Ranked M1 Targets", fontsize=10.2, fontweight="bold")
    axes[2].set_ylabel("Estimated Arterial Lumen Diameter (mm)")

    fig.tight_layout()
    for ext in ("png", "svg"):
        p = out_dir / f"fig1_mma_m1_distributions.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        written.append(str(p))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Canonical Side-of-Head Lateral Heatmaps (Overall #1 & Ranks #1..#5)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.6))
    ax_all = axes[0, 0]
    _draw_cranial_silhouette(ax_all)
    m1_ap = np.array([r["m1_ap_norm"] for r in rows if r["rank"] == 1 and r["m1_ap_norm"] is not None], dtype=np.float64)
    m1_si = np.array([r["m1_si_norm"] for r in rows if r["rank"] == 1 and r["m1_si_norm"] is not None], dtype=np.float64)
    r1_ap = np.array([r["mma_ap_norm"] for r in rows if r["rank"] == 1 and r["mma_ap_norm"] is not None], dtype=np.float64)
    r1_si = np.array([r["mma_si_norm"] for r in rows if r["rank"] == 1 and r["mma_si_norm"] is not None], dtype=np.float64)
    grid_xy = np.linspace(0, 1, 128)
    if r1_ap.size > 0:
        hm = _kde2d_grid(r1_ap, r1_si, n=128, sigma_px=5.5)
        _imshow_transparent_kde(ax_all, hm, cmap_name="inferno", max_alpha=0.92)
        ax_all.contour(grid_xy, grid_xy, hm.T, levels=[0.30, 0.65], colors=["#fef08a", "#ffffff"], linewidths=[1.0, 1.3], alpha=0.85, zorder=4)
        if r1_ap.size > 450:
            sel = np.random.default_rng(7).choice(r1_ap.size, size=320, replace=False)
            ax_all.scatter(r1_ap[sel], r1_si[sel], s=9, c="#fde047", edgecolor="#0f172a", lw=0.3, alpha=0.55, zorder=5, label="MMA #1 sample")
        else:
            ax_all.scatter(r1_ap, r1_si, s=14, c="#fde047", edgecolor="#0f172a", lw=0.35, alpha=0.72, zorder=5, label="MMA #1 target")
    if m1_ap.size > 0:
        hm_m1 = _kde2d_grid(m1_ap, m1_si, n=128, sigma_px=6.0)
        ax_all.contour(grid_xy, grid_xy, hm_m1.T, levels=[0.35, 0.70], colors=["#38bdf8", "#0284c7"], linewidths=[1.6, 2.0], zorder=5)
        ax_all.plot([], [], color="#0284c7", lw=2.0, label="M1 witness (35/70%)")
    ax_all.set_title(f"A. Rank #1 MMA Hotspot + M1 Contour (n={r1_ap.size:,})", fontsize=9.8, fontweight="bold")
    ax_all.set_xlabel("Canonical AP (0=Occiput, 1=Forehead)")
    ax_all.set_ylabel("Canonical SI (0=Skull Base, 1=Vertex)")
    ax_all.legend(loc="upper left", frameon=True, framealpha=0.88, fontsize=7.4)

    panel_axes = [axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]]
    for k, ax in enumerate(panel_axes, start=1):
        _draw_cranial_silhouette(ax)
        ap_k = np.array([r["mma_ap_norm"] for r in rows if r["rank"] == k and r["mma_ap_norm"] is not None], dtype=np.float64)
        si_k = np.array([r["mma_si_norm"] for r in rows if r["rank"] == k and r["mma_si_norm"] is not None], dtype=np.float64)
        if ap_k.size > 0:
            hm_k = _kde2d_grid(ap_k, si_k, n=128, sigma_px=5.5)
            _imshow_transparent_kde(ax, hm_k, cmap_name="magma", max_alpha=0.92)
            ax.contour(grid_xy, grid_xy, hm_k.T, levels=[0.25, 0.55, 0.80], colors=["#e2e8f0", "#fef08a", "#ffffff"], linewidths=[0.8, 1.1, 1.3], alpha=0.82, zorder=4)
            if ap_k.size > 450:
                sel = np.random.default_rng(10 + k).choice(ap_k.size, size=260, replace=False)
                ax.scatter(ap_k[sel], si_k[sel], s=8, c=palette[(k - 1) % len(palette)], edgecolor="white", lw=0.25, alpha=0.50, zorder=5)
            else:
                ax.scatter(ap_k, si_k, s=13, c=palette[(k - 1) % len(palette)], edgecolor="#0f172a", lw=0.35, alpha=0.68, zorder=5)
        med_d = np.median([r["min_dist_mm"] for r in rows if r["rank"] == k and r["min_dist_mm"] is not None]) if ap_k.size > 0 else float("nan")
        ax.set_title(f"{chr(ord('A') + k)}. Rank #{k} Branch Heatmap (n={ap_k.size:,}, med d={med_d:.2f} mm)", fontsize=9.6, fontweight="bold")
        ax.set_xlabel("Canonical AP")
        ax.set_ylabel("Canonical SI")

    fig.tight_layout()
    for ext in ("png", "svg"):
        p = out_dir / f"fig2_lateral_head_heatmaps.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        written.append(str(p))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Endovascular Shortest-Path Navigation & Reachability Atlas
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7))
    # Plot Rank #5 -> #1 so Rank #1 sits cleanly on top; subsample when large-N
    for k in range(max_rank, 0, -1):
        sub = [r for r in rows if r["rank"] == k and r["path_length_mm"] is not None and r["min_dist_mm"] is not None]
        if not sub:
            continue
        if len(sub) > 500:
            idxs = rng_global.choice(len(sub), size=500, replace=False)
            sub_vis = [sub[i] for i in idxs]
            alpha_k, lw_k, s_scale = (0.36 if k > 1 else 0.55), 0.2, 24.0
        else:
            sub_vis = sub
            alpha_k, lw_k, s_scale = 0.68, 0.35, 34.0
        pl = [r["path_length_mm"] for r in sub_vis]
        dm = [r["min_dist_mm"] for r in sub_vis]
        sz = [max(14.0, (r["lumen_mm"] or 0.7) * s_scale) for r in sub_vis]
        axes[0].scatter(pl, dm, s=sz, alpha=alpha_k, color=palette[(k - 1) % len(palette)], edgecolor="#0f172a", lw=lw_k, label=f"Rank #{k}", zorder=2 + (max_rank - k))
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[::-1], labels[::-1], frameon=False, fontsize=8, loc="upper right")
    all_dm = [r["min_dist_mm"] for r in rows if r["min_dist_mm"] is not None]
    if all_dm and len(all_dm) > 3000:
        axes[0].set_ylim(-0.4, min(14.0, float(np.ceil(np.percentile(all_dm, 97.5)))))
        all_pl = [r["path_length_mm"] for r in rows if r["path_length_mm"] is not None]
        axes[0].set_xlim(-5.0, min(320.0, float(np.ceil(np.percentile(all_pl, 99.0)))))
    axes[0].set_title("A. Catheter Path Length vs M1 Proximity (size ∝ Ø)", fontsize=10.0, fontweight="bold")
    axes[0].set_xlabel("Dijkstra Endovascular Path Length from Entry (mm)")
    axes[0].set_ylabel("MMA → M1 Distance (mm)")

    torts = np.array([r["tortuosity_index"] for r in rows if r["rank"] == 1 and r["tortuosity_index"] is not None], dtype=np.float64)
    turns = np.array([r["max_turn_angle_deg"] for r in rows if r["rank"] == 1 and r["max_turn_angle_deg"] is not None], dtype=np.float64)
    if torts.size > 0 and turns.size > 0:
        med_tau = float(np.median(torts))
        med_ang = float(np.median(turns))
        x_hi = max(3.5, min(5.0, float(np.ceil(np.percentile(torts, 99.0) * 2.0) / 2.0)))
        vis_m = torts <= x_hi
        if torts.size > 1000:
            hb = axes[1].hexbin(torts[vis_m], turns[vis_m], gridsize=34, cmap="Blues", mincnt=1, linewidths=0.2, zorder=2)
            axes[1].set_xlim(0.95, x_hi)
        else:
            axes[1].scatter(torts[vis_m], turns[vis_m], s=26, c="#2563eb", alpha=0.68, edgecolor="#0f172a", lw=0.4, zorder=3)
            axes[1].set_xlim(0.95, x_hi)
        axes[1].axvline(med_tau, color="#dc2626", ls="--", lw=1.6, label=f"Med τ = {med_tau:.2f}", zorder=5)
        axes[1].axhline(med_ang, color="#0f172a", ls=":", lw=1.6, label=f"Med max∠ = {med_ang:.0f}°", zorder=5)
        axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")
    axes[1].set_title("B. Rank #1 Endovascular Route Geometry", fontsize=10.0, fontweight="bold")
    axes[1].set_xlabel("Path Tortuosity Index (L_path / L_chord)")
    axes[1].set_ylabel("Sharpest 3D Bend Angle (deg)")

    # Cumulative reachability curve: % hemispheres with at least 1 branch within d mm & lumen >= thresh
    hemis = defaultdict(list)
    for r in rows:
        hemis[(r["scan_id"], r["side"])].append(r)
    d_grid = np.linspace(0.0, 20.0, 81)
    n_h = max(len(hemis), 1)
    for thr, col, lbl in (
        (0.0, "#0f172a", "Any lumen (all branches)"),
        (0.55, "#16a34a", "Lumen ≥ 0.55 mm (1.3F)"),
        (0.65, "#2563eb", "Lumen ≥ 0.65 mm (1.5F)"),
        (0.80, "#ea580c", "Lumen ≥ 0.80 mm (2.1F)"),
    ):
        pct = []
        for dv in d_grid:
            ok = sum(
                1 for lst in hemis.values()
                if any((x["min_dist_mm"] is not None and x["min_dist_mm"] <= dv and (thr == 0.0 or (x["lumen_mm"] or 0.0) >= thr)) for x in lst)
            )
            pct.append(100.0 * ok / n_h)
        axes[2].plot(d_grid, pct, lw=2.2, color=col, label=lbl)
    axes[2].set_title(f"C. Endovascular Deliverability Curves (n={len(hemis):,} hemis)", fontsize=10.0, fontweight="bold")
    axes[2].set_xlabel("Target MMA → M1 Distance Threshold (mm)")
    axes[2].set_ylabel("Hemispheres Reachable (%)")
    axes[2].set_ylim(0, 105)
    axes[2].legend(frameon=False, fontsize=8, loc="lower right")

    fig.tight_layout()
    for ext in ("png", "svg"):
        p = out_dir / f"fig3_endovascular_routes_atlas.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        written.append(str(p))
    plt.close(fig)

    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Build MMA-to-M1 Population Atlas & Publication Figures")
    ap.add_argument("--input-dir", required=True, help="Directory containing `mma-m1-dist --routes` JSON files")
    ap.add_argument("--pattern", default="*.json", help="Glob pattern inside --input-dir")
    ap.add_argument("--splits", default="", help="Optional manifest JSON or CSV mapping scan_id -> split/cohort")
    ap.add_argument("--method-filter", default="", help="Optional substring filter on result method name")
    ap.add_argument("--max-rank", type=int, default=5)
    ap.add_argument("--out-dir", required=True, help="Output directory for CSV, summary JSON, and figures")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_paths = sorted(glob.glob(os.path.join(a.input_dir, "**", a.pattern), recursive=True))
    if not json_paths:
        json_paths = sorted(glob.glob(os.path.join(a.input_dir, a.pattern)))
    if not json_paths:
        raise SystemExit(f"No JSON files matching {a.pattern} in {a.input_dir}")

    split_map = load_split_map(a.splits or None)
    rows = parse_route_jsons(json_paths, split_map, method_filter=a.method_filter)
    if not rows:
        raise SystemExit("Parsed 0 MMA-to-M1 target rows from input JSONs.")

    csv_path = out_dir / "mma_m1_population_table.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    summary = build_summary(rows, max_rank=a.max_rank)
    summary_path = out_dir / "mma_m1_population_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    figs = generate_figures(rows, out_dir, max_rank=a.max_rank)
    print(f"Aggregated {summary['n_scans']} scans ({summary['n_hemispheres']} hemispheres, {summary['n_ranked_rows']} ranked targets)", flush=True)
    print(f"  CSV:     {csv_path}", flush=True)
    print(f"  Summary: {summary_path}", flush=True)
    for fp in figs:
        print(f"  Figure:  {fp}", flush=True)


if __name__ == "__main__":
    main()
