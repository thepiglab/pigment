#!/usr/bin/env python3
"""Build the expanded ~11,730-scan v2 MMA-to-M1 Population Atlas + Stratified Figures.

Zero host paths in all outputs!
Produces:
  1. out/population_atlas_v3_reseg/atlas_all/  (all ~11,730 scans: CSV, summary JSON, fig1..fig3 PNG+SVG)
  2. out/population_atlas_v3_reseg/atlas_cta/  (all ~1,740+ high-res CTAs: CSV, summary JSON, fig1..fig3 PNG+SVG)
  3. out/population_atlas_v3_reseg/atlas_all/fig4_normal_vs_pathology.{png,svg}
  4. out/population_atlas_v3_reseg/atlas_all/fig5_demographics_age_sex.{png,svg}
  5. out/population_atlas_v3_reseg/atlas_v2_stratified_summary.json
"""
import csv
import glob
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

V1_ROUTES = "out/population_atlas_v3_reseg/mma_routes"
V2_ROUTES = "out/population_atlas_v3_reseg/mma_routes_unused"
MERGED_ALL = "out/population_atlas_v3_reseg/merged_routes_all"
MERGED_CTA = "out/population_atlas_v3_reseg/merged_routes_cta"
SPLITS_JSON = "out/population_atlas_v3_reseg/v2_atlas_splits.json"
OUT_ALL = "out/population_atlas_v3_reseg/atlas_all"
OUT_CTA = "out/population_atlas_v3_reseg/atlas_cta"
RSNA_ICA_CSV = "data/datasets_v2/rsna_ica/train.csv"


def load_rsna_ica_meta():
    meta = {}
    if not os.path.exists(RSNA_ICA_CSV):
        return meta
    with open(RSNA_ICA_CSV, newline="") as f:
        for row in csv.DictReader(f):
            uid = row.get("SeriesInstanceUID", "").strip()
            if not uid:
                continue
            try:
                age = float(row.get("PatientAge", ""))
            except Exception:
                age = None
            sex = row.get("PatientSex", "").strip() or None
            try:
                aneurysm = int(row.get("Aneurysm Present", "0"))
            except Exception:
                aneurysm = None
            meta[uid] = {"age": age, "sex": sex, "aneurysm_present": aneurysm}
    return meta


def classify_scan(cohort, split_dir, scan_id):
    sid_l = scan_id.lower()
    is_cta = (
        cohort in ("rsna_ica", "topbrain", "topcow24")
        or (cohort == "isles24" and "_cta" in sid_l)
    )
    modality = "cta" if is_cta else "ncct"
    if cohort == "rsna_ich" and "normal" in split_dir:
        pg = "Normal NCCT"
    elif cohort == "rsna_ich":
        pg = "Acute ICH"
    elif cohort in ("mbhseg25", "bhsd"):
        pg = "Acute ICH"
    elif cohort == "isles24":
        pg = "Acute Stroke"
    elif cohort in ("rsna_ica", "topbrain", "topcow24"):
        pg = "High-Res CTA"
    elif cohort in ("synthrad2023", "synthrad2025", "sunyatsen"):
        pg = "Brain/HN RT"
    elif cohort in ("cq500", "sinoct"):
        pg = "Global Clinical NCCT"
    else:
        pg = "Other"
    return modality, is_cta, pg


def build_symlinks_and_splits():
    os.makedirs(MERGED_ALL, exist_ok=True)
    os.makedirs(MERGED_CTA, exist_ok=True)
    ica_meta = load_rsna_ica_meta()

    # Load v1 splits if present to preserve exact v1 train/val/locked_test labels
    v1_split_map = {}
    if os.path.exists("data/v2_splits/manifest_v2.json"):
        man = json.load(open("data/v2_splits/manifest_v2.json"))
        for e in man["entries"]:
            key = e["scan_id"].replace("::", "__").replace("/", "_")
            v1_split_map[key] = (e["split"], e.get("split_era", "v1_old"))

    entries = []
    seen = set()
    counts = Counter()

    for era, base_dir in [("v1", V1_ROUTES), ("v2", V2_ROUTES)]:
        for p in sorted(glob.glob(os.path.join(base_dir, "*", "*", "*_mma_routes.json"))):
            rel = os.path.relpath(p, base_dir)
            parts = rel.split(os.sep)
            cohort, split_dir, fname = parts[0], parts[1], parts[2]
            scan_id = fname.replace("_mma_routes.json", "")
            if scan_id in seen:
                continue
            seen.add(scan_id)

            modality, is_cta, pgroup = classify_scan(cohort, split_dir, scan_id)
            split_label, split_era = v1_split_map.get(scan_id, (split_dir, era))

            dst_all = os.path.join(MERGED_ALL, f"{scan_id}_mma_routes.json")
            if not os.path.lexists(dst_all):
                os.symlink(os.path.abspath(p), dst_all)
            if is_cta:
                dst_cta = os.path.join(MERGED_CTA, f"{scan_id}_mma_routes.json")
                if not os.path.lexists(dst_cta):
                    os.symlink(os.path.abspath(p), dst_cta)

            demo = {}
            if cohort == "rsna_ica":
                uid = scan_id.replace("rsna_ica__", "")
                demo = ica_meta.get(uid, {})

            entries.append({
                "scan_id": scan_id,
                "cohort": cohort,
                "split": split_label,
                "split_era": split_era,
                "modality": modality,
                "pathology_group": pgroup,
                "patient_age": demo.get("age"),
                "patient_sex": demo.get("sex"),
                "aneurysm_present": demo.get("aneurysm_present"),
            })
            counts[(cohort, modality, pgroup)] += 1

    with open(SPLITS_JSON, "w") as f:
        json.dump({"n_scans": len(entries), "entries": entries}, f, indent=2)

    print(f"Merged {len(entries)} unique route JSONs -> {MERGED_ALL} (CTA={sum(1 for e in entries if e['modality']=='cta')})", flush=True)
    for k, v in sorted(counts.items()):
        print(f"  {k[0]:14s} {k[1]:5s} {k[2]:22s}: {v}", flush=True)
    return entries


def make_stratified_figures(entries):
    # Index metadata by scan_id
    meta_by_id = {e["scan_id"]: e for e in entries}
    csv_path = os.path.join(OUT_ALL, "mma_m1_population_table.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(OUT_ALL, "population_mma_m1_atlas.csv")

    # Read rank-1 per-hemisphere rows (each hemisphere = 1 anatomical observation)
    hemi_rows = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                rank = int(float(row.get("rank", "1")))
            except Exception:
                rank = 1
            if rank != 1:
                continue
            sid = row.get("scan_id", "")
            m = meta_by_id.get(sid)
            if m is None:
                continue
            def _flt(k):
                try:
                    v = float(row.get(k, ""))
                    return v if np.isfinite(v) else np.nan
                except Exception:
                    return np.nan
            hemi_rows.append({
                "scan_id": sid,
                "side": row.get("side", ""),
                "cohort": m["cohort"],
                "modality": m["modality"],
                "pathology_group": m["pathology_group"],
                "age": m["patient_age"],
                "sex": m["patient_sex"],
                "aneurysm": m["aneurysm_present"],
                "dist_mm": _flt("dist_mm") if not np.isnan(_flt("dist_mm")) else _flt("min_dist_mm"),
                "diam_mm": _flt("diameter_mm") if not np.isnan(_flt("diameter_mm")) else _flt("lumen_mm"),
                "path_mm": _flt("path_length_mm") if not np.isnan(_flt("path_length_mm")) else _flt("route_len_mm"),
                "division": row.get("division", "other") or "other",
            })

    print(f"Loaded {len(hemi_rows)} rank-1 hemisphere rows from {csv_path}", flush=True)

    # Save enriched zero-path CSV
    enriched_csv = os.path.join(OUT_ALL, "population_v2_hemispheres_enriched.csv")
    with open(enriched_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hemi_rows[0].keys()))
        w.writeheader()
        w.writerows(hemi_rows)

    summary = {"n_scans_merged": len(entries), "n_hemispheres_rank1": len(hemi_rows), "by_pathology": {}, "by_age_decade": {}, "by_sex": {}, "tests": {}}

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })

    # === FIGURE 4: Normal Anatomy vs Pathological & Multi-Continent Cohorts ===
    groups = ["Normal NCCT", "High-Res CTA", "Acute ICH", "Acute Stroke", "Brain/HN RT", "Global Clinical NCCT"]
    colors = ["#2A9D8F", "#E63946", "#F4A261", "#457B9D", "#7B2CBF", "#6C757D"]
    g_data = {}
    for g in groups:
        sub = [r for r in hemi_rows if r["pathology_group"] == g]
        d_vals = np.array([r["dist_mm"] for r in sub if np.isfinite(r["dist_mm"]) and 0 <= r["dist_mm"] <= 50])
        l_vals = np.array([r["diam_mm"] for r in sub if np.isfinite(r["diam_mm"]) and 0.2 <= r["diam_mm"] <= 5.0])
        p_vals = np.array([r["path_mm"] for r in sub if np.isfinite(r["path_mm"]) and 5 <= r["path_mm"] <= 260])
        divs = Counter(r["division"] for r in sub)
        g_data[g] = (d_vals, l_vals, p_vals, divs, len(sub))
        summary["by_pathology"][g] = {
            "n_hemispheres": len(sub),
            "dist_mm_median": round(float(np.median(d_vals)), 2) if len(d_vals) else None,
            "dist_mm_iqr": [round(float(np.percentile(d_vals, 25)), 2), round(float(np.percentile(d_vals, 75)), 2)] if len(d_vals) else None,
            "diam_mm_median": round(float(np.median(l_vals)), 2) if len(l_vals) else None,
            "path_mm_median": round(float(np.median(p_vals)), 1) if len(p_vals) else None,
        }

    # Mann-Whitney U: Normal NCCT vs Acute ICH & High-Res CTA
    if len(g_data["Normal NCCT"][0]) > 10 and len(g_data["Acute ICH"][0]) > 10:
        _, p_ni = stats.mannwhitneyu(g_data["Normal NCCT"][0], g_data["Acute ICH"][0], alternative="two-sided")
        summary["tests"]["dist_normal_vs_ich_p"] = float(p_ni)
    if len(g_data["Normal NCCT"][0]) > 10 and len(g_data["High-Res CTA"][0]) > 10:
        _, p_nc = stats.mannwhitneyu(g_data["Normal NCCT"][0], g_data["High-Res CTA"][0], alternative="two-sided")
        summary["tests"]["dist_normal_vs_cta_p"] = float(p_nc)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=300)
    labels_n = [f"{g}\n(n={g_data[g][4]:,})" for g in groups]

    def _violin_box(ax, idx, ylabel, title, ylim=None):
        arrs = [g_data[g][idx] for g in groups]
        valid_pos = [i + 1 for i, a in enumerate(arrs) if len(a) > 2]
        valid_arr = [a for a in arrs if len(a) > 2]
        vp = ax.violinplot(valid_arr, positions=valid_pos, showmeans=False, showmedians=False, showextrema=False, widths=0.72)
        for body, pos in zip(vp["bodies"], valid_pos):
            body.set_facecolor(colors[pos - 1])
            body.set_alpha(0.32)
            body.set_edgecolor(colors[pos - 1])
        bp = ax.boxplot(valid_arr, positions=valid_pos, widths=0.22, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=2.0), whiskerprops=dict(lw=1.2), capprops=dict(lw=1.2))
        for patch, pos in zip(bp["boxes"], valid_pos):
            patch.set_facecolor(colors[pos - 1])
            patch.set_alpha(0.85)
        for pos, a in zip(valid_pos, valid_arr):
            med = float(np.median(a))
            q75 = float(np.percentile(a, 75))
            span = (ylim[1] - ylim[0]) if ylim else (float(np.percentile(a, 95)) - float(np.percentile(a, 5)) + 1e-3)
            y_txt = min(q75 + 0.08 * span, (ylim[1] - 0.08 * span) if ylim else q75 + 0.08 * span)
            ax.text(pos, y_txt, f"{med:.2f}" if idx < 2 else f"{med:.0f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.82))
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels(labels_n, fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25, ls="--")
        if ylim:
            ax.set_ylim(*ylim)

    _violin_box(axes[0, 0], 0, "Min MMA-to-M1 Surface Distance (mm)", "A. Closest MMA-to-M1 Distance by Cohort (Zoomed 0–5.5 mm)", ylim=(0, 5.5))
    _violin_box(axes[0, 1], 1, "Estimated MMA Lumen Diameter (mm)", "B. MMA Lumen Diameter at Closest M1 Point", ylim=(0.25, 2.35))
    _violin_box(axes[1, 0], 2, "Pterion-to-Target Path Length (mm)", "C. Endovascular Route Length (Pterion to M1 Target)", ylim=(15, 215))

    # Panel D: Stacked bar of Rank-1 Branch Division (real neuroanatomical divisions!)
    ax_d = axes[1, 1]
    all_div_counts = Counter(r["division"].strip().lower() for r in hemi_rows if r["division"])
    top_divs = [k for k, _ in all_div_counts.most_common(4)]
    palette = ["#264653", "#2A9D8F", "#E9C46A", "#E76F51", "#8D99AE"]
    x = np.arange(len(groups))
    bottom = np.zeros(len(groups))
    for d_idx, dk in enumerate(top_divs):
        vals = []
        for g in groups:
            tot = max(1, sum(g_data[g][3].values()))
            cnt = sum(v for k, v in g_data[g][3].items() if k.strip().lower() == dk)
            vals.append(100.0 * cnt / tot)
        vals = np.array(vals)
        ax_d.bar(x, vals, bottom=bottom, label=dk.replace("_", " ").title(), color=palette[d_idx % len(palette)], alpha=0.90, width=0.58)
        for xi, (v, b0) in enumerate(zip(vals, bottom)):
            if v >= 8.0:
                ax_d.text(xi, b0 + v / 2.0, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        bottom += vals
    # Remaining "Other"
    rem = np.maximum(0.0, 100.0 - bottom)
    if rem.max() > 1.0:
        ax_d.bar(x, rem, bottom=bottom, label="Other", color="#8D99AE", alpha=0.85, width=0.58)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(labels_n, fontsize=8.5)
    ax_d.set_ylabel("Share of Rank-1 Closest Branches (%)")
    ax_d.set_title("D. Closest MMA Branch Division Distribution")
    ax_d.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=8.5)
    ax_d.set_ylim(0, 114)
    ax_d.grid(axis="y", alpha=0.25, ls="--")

    fig.suptitle(f"PIGMENT v2 Population Atlas (N = {len(entries):,} Scans, {len(hemi_rows):,} Hemispheres): Normal Anatomy vs. Pathology & Modality",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT_ALL, f"fig4_normal_vs_pathology.{ext}"), dpi=300)
    plt.close(fig)

    # === FIGURE 5: Age & Sex Neurovascular Stratification (RSNA-ICA High-Res CTAs) ===
    ica_rows = [r for r in hemi_rows if r["cohort"] == "rsna_ica" and r["age"] is not None and r["sex"] in ("Male", "Female")]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=300)
    decades = [(0, 39, "<40"), (40, 49, "40s"), (50, 59, "50s"), (60, 69, "60s"), (70, 79, "70s"), (80, 120, "80+")]
    sex_colors = {"Female": "#D62828", "Male": "#1D3557"}

    for sex in ("Female", "Male"):
        s_rows = [r for r in ica_rows if r["sex"] == sex]
        d_s = np.array([r["dist_mm"] for r in s_rows if np.isfinite(r["dist_mm"]) and 0 <= r["dist_mm"] <= 50])
        l_s = np.array([r["diam_mm"] for r in s_rows if np.isfinite(r["diam_mm"]) and 0.2 <= r["diam_mm"] <= 5.0])
        p_s = np.array([r["path_mm"] for r in s_rows if np.isfinite(r["path_mm"]) and 5 <= r["path_mm"] <= 260])
        summary["by_sex"][sex] = {
            "n_hemispheres": len(s_rows),
            "dist_mm_mean": round(float(d_s.mean()), 2) if len(d_s) else None,
            "dist_mm_median": round(float(np.median(d_s)), 2) if len(d_s) else None,
            "diam_mm_mean": round(float(l_s.mean()), 3) if len(l_s) else None,
            "path_mm_mean": round(float(p_s.mean()), 1) if len(p_s) else None,
        }

    # Panel A & B: Age-decade trends by Sex (mean +/- 95% CI)
    for ax, field, lo_v, hi_v, ylabel, title in [
        (axes[0, 0], "dist_mm", 0, 50, "Min MMA-to-M1 Distance (mm)", "A. MMA-to-M1 Distance Across Age Decades by Sex"),
        (axes[0, 1], "diam_mm", 0.2, 5.0, "Estimated MMA Lumen Diameter (mm)", "B. MMA Lumen Diameter Across Age Decades by Sex"),
    ]:
        xs = np.arange(len(decades))
        for offset, sex in [(-0.1, "Female"), (0.1, "Male")]:
            means, cis, ns = [], [], []
            for lo_a, hi_a, dlab in decades:
                vals = np.array([r[field] for r in ica_rows if r["sex"] == sex and lo_a <= r["age"] <= hi_a and np.isfinite(r[field]) and lo_v <= r[field] <= hi_v])
                if len(vals) >= 5:
                    means.append(float(vals.mean()))
                    cis.append(1.96 * float(vals.std(ddof=1)) / np.sqrt(len(vals)))
                    ns.append(len(vals))
                else:
                    means.append(np.nan); cis.append(np.nan); ns.append(len(vals))
                if field == "dist_mm":
                    summary["by_age_decade"].setdefault(dlab, {})[sex] = {"n": len(vals), "dist_mean": round(means[-1], 2) if np.isfinite(means[-1]) else None}
                else:
                    summary["by_age_decade"].setdefault(dlab, {}).setdefault(sex, {})["diam_mean"] = round(means[-1], 3) if np.isfinite(means[-1]) else None
            ax.errorbar(xs + offset, means, yerr=cis, marker="o", lw=2.2, capsize=4, label=f"{sex} (n={sum(ns):,})", color=sex_colors[sex])

        # Overall linear regression vs age
        ages_all = np.array([r["age"] for r in ica_rows if np.isfinite(r[field]) and lo_v <= r[field] <= hi_v])
        vals_all = np.array([r[field] for r in ica_rows if np.isfinite(r[field]) and lo_v <= r[field] <= hi_v])
        if len(ages_all) > 20:
            lr = stats.linregress(ages_all, vals_all)
            summary["tests"][f"age_slope_{field}"] = {"slope_per_decade": round(float(lr.slope * 10.0), 4), "r": round(float(lr.rvalue), 4), "p": float(lr.pvalue)}
            ax.text(0.03, 0.94, f"Age trend: {lr.slope*10:+.2f} mm/decade (p = {lr.pvalue:.2e})",
                    transform=ax.transAxes, fontsize=9, bbox=dict(boxstyle="round,pad=0.3", fc="#F8F9FA", ec="#DEE2E6"))
        ax.set_xticks(xs)
        ax.set_xticklabels([d[2] for d in decades])
        ax.set_xlabel("Patient Age Decade (years)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.16 * (y1 - y0))
        ax.legend(frameon=True, facecolor="white", edgecolor="#DEE2E6", framealpha=0.92, loc="lower right")
        ax.grid(alpha=0.25, ls="--")

    # Panel C: Paired Left vs Right hemisphere asymmetry (hexbin density!)
    by_scan_lr = defaultdict(dict)
    for r in hemi_rows:
        if np.isfinite(r["dist_mm"]) and 0 <= r["dist_mm"] <= 35:
            by_scan_lr[r["scan_id"]][r["side"]] = r["dist_mm"]
    l_arr, r_arr = [], []
    for sid, d in by_scan_lr.items():
        if "left" in d and "right" in d:
            l_arr.append(d["left"]); r_arr.append(d["right"])
    l_arr, r_arr = np.array(l_arr), np.array(r_arr)
    ax_c = axes[1, 0]
    if len(l_arr) > 20:
        m_zoom = (l_arr <= 10.0) & (r_arr <= 10.0)
        hb = ax_c.hexbin(l_arr[m_zoom], r_arr[m_zoom], gridsize=36, cmap="viridis", mincnt=1, bins="log", extent=(0, 10, 0, 10))
        plt.colorbar(hb, ax=ax_c, label="log10(Scans)")
        ax_c.plot([0, 10], [0, 10], "r--", lw=1.6, alpha=0.9, label="L = R symmetry")
        corr_r, corr_p = stats.pearsonr(l_arr, r_arr)
        med_diff = float(np.median(l_arr - r_arr))
        summary["tests"]["lr_asymmetry"] = {"n_bilateral": len(l_arr), "pearson_r": round(float(corr_r), 4), "median_L_minus_R_mm": round(med_diff, 3)}
        ax_c.text(0.03, 0.87, f"n = {len(l_arr):,} bilateral scans ({100*m_zoom.mean():.1f}% <= 10 mm)\nr = {corr_r:.3f}, median(L-R) = {med_diff:+.2f} mm",
                  transform=ax_c.transAxes, fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#DEE2E6", alpha=0.94))
    ax_c.set_xlim(0, 10); ax_c.set_ylim(0, 10)
    ax_c.set_xlabel("Left Hemisphere Min Distance (mm)")
    ax_c.set_ylabel("Right Hemisphere Min Distance (mm)")
    ax_c.set_title("C. Bilateral Left vs. Right MMA-to-M1 Symmetry (0–10 mm Density)")
    ax_c.legend(frameon=True, facecolor="white", edgecolor="#DEE2E6", framealpha=0.92, loc="lower right")

    # Panel D: RSNA-ICA Aneurysm Absent vs Present (Sex-stratified)
    ax_d = axes[1, 1]
    cats = [
        ("Female\nNo Aneurysm", [r["dist_mm"] for r in ica_rows if r["sex"] == "Female" and r["aneurysm"] == 0 and np.isfinite(r["dist_mm"]) and r["dist_mm"] <= 40], "#F28482"),
        ("Female\nAneurysm+", [r["dist_mm"] for r in ica_rows if r["sex"] == "Female" and r["aneurysm"] == 1 and np.isfinite(r["dist_mm"]) and r["dist_mm"] <= 40], "#D62828"),
        ("Male\nNo Aneurysm", [r["dist_mm"] for r in ica_rows if r["sex"] == "Male" and r["aneurysm"] == 0 and np.isfinite(r["dist_mm"]) and r["dist_mm"] <= 40], "#6C9BD2"),
        ("Male\nAneurysm+", [r["dist_mm"] for r in ica_rows if r["sex"] == "Male" and r["aneurysm"] == 1 and np.isfinite(r["dist_mm"]) and r["dist_mm"] <= 40], "#1D3557"),
    ]
    pos_d = np.arange(1, 5)
    arr_d = [np.array(c[1]) for c in cats]
    vp = ax_d.violinplot(arr_d, positions=pos_d, showmeans=False, showmedians=False, showextrema=False, widths=0.68)
    for b, (_, _, col) in zip(vp["bodies"], cats):
        b.set_facecolor(col); b.set_alpha(0.35); b.set_edgecolor(col)
    bp = ax_d.boxplot(arr_d, positions=pos_d, widths=0.22, patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=2))
    for p, (_, _, col) in zip(bp["boxes"], cats):
        p.set_facecolor(col); p.set_alpha(0.88)
    for idx_c, a in enumerate(arr_d, 1):
        if len(a):
            q75 = float(np.percentile(a, 75))
            ax_d.text(idx_c, q75 + 0.35, f"{np.median(a):.2f}", ha="center", fontsize=8.5, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax_d.set_xticks(pos_d)
    ax_d.set_xticklabels([f"{c[0]}\n(n={len(c[1]):,})" for c in cats], fontsize=8.5)
    ax_d.set_ylabel("Min MMA-to-M1 Distance (mm)")
    ax_d.set_title("D. High-Res CTA Distance by Sex & Aneurysm Status (Zoomed 0–4.5 mm)")
    ax_d.set_ylim(0, 4.5)
    ax_d.grid(axis="y", alpha=0.25, ls="--")

    fig.suptitle(f"RSNA-ICA High-Res Multi-Continent CTA Neurovascular Demographics (n = {len(ica_rows):,} Hemispheres) & Bilateral Symmetry",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT_ALL, f"fig5_demographics_age_sex.{ext}"), dpi=300)
    plt.close(fig)

    out_sum = "out/population_atlas_v3_reseg/atlas_v2_stratified_summary.json"
    with open(out_sum, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote fig4, fig5, and {out_sum}!", flush=True)


def main():
    t0 = time.time()
    only_strat = "--only-stratified" in sys.argv
    if only_strat and os.path.exists(SPLITS_JSON):
        entries = json.load(open(SPLITS_JSON))["entries"]
    else:
        entries = build_symlinks_and_splits()
    os.makedirs(OUT_ALL, exist_ok=True)
    os.makedirs(OUT_CTA, exist_ok=True)

    py = sys.executable
    if not only_strat:
        print("\n=== Running build_mma_m1_population_atlas.py on ALL ~11,730 scans ===", flush=True)
        subprocess.run([py, "tools/m1/build_mma_m1_population_atlas.py",
                        "--input-dir", MERGED_ALL, "--splits", SPLITS_JSON, "--out-dir", OUT_ALL], check=True)

        print("\n=== Running build_mma_m1_population_atlas.py on CTA-ONLY ~1,740+ scans ===", flush=True)
        subprocess.run([py, "tools/m1/build_mma_m1_population_atlas.py",
                        "--input-dir", MERGED_CTA, "--splits", SPLITS_JSON, "--out-dir", OUT_CTA], check=True)

    print("\n=== Generating Stratified Fig 4 (Normal vs Pathology) & Fig 5 (Age/Sex Demographics) ===", flush=True)
    make_stratified_figures(entries)
    print(f"\nALL v2 POPULATION ATLAS FIGURES & STATS COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
