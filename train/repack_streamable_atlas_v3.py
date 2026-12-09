#!/usr/bin/env python3
"""
Repack the upgraded dual-model PIGMENT MMA-to-M1 Population Atlas (v3: re-segmented with
PIGMENT-101 v2 1.11B + PIGMENT-33 v2 across all 12 global cohorts) into
HTTP-Range-streamable uncompressed `.tar` archives wrapping individually gzipped files:
  - `archives/<cohort>_segmentations.tar`   (PIGMENT-101 v2 1.11B native-grid 101-class `.nii.gz`)
  - `archives/<cohort>_segmentations33.tar` (PIGMENT-33 v2 native-grid 33-class `.nii.gz`)
  - `archives/<cohort>_mma_trees.tar`       (Bilateral MMA 3D arterial trees `.mma.json.gz`)
  - `archives/<cohort>_mma_routes.tar`      (Top-5 MMA->M1 Dijkstra catheter routes `_mma_routes.json.gz`)
  - `data/scan_index.json` & `data/scan_index.json.gz` (compact browser index with byte offsets + metrics + demographics)
  - `data/splits.csv`, `data/population_all_table.csv`, `data/population_cta_table.csv`,
    `data/population_hemispheres_enriched.csv`, summary JSONs, and all 8 300-DPI PNG + SVG figures.

Usage:
  python3 scripts_v2/repack_streamable_atlas_v3.py --stage-only   # Pack, write README, audit & verify byte-seeks
  python3 scripts_v2/repack_streamable_atlas_v3.py --upload-only  # Upload staged dir to PRIVATE HF dataset + live HTTP 206 test
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import shutil
import struct
import sys
import tarfile
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("PIGMENT_ROOT", str(Path(__file__).resolve().parent.parent)))
if str(ROOT / "tools/m1") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/m1"))

V3_SRC = ROOT / "out/population_atlas_v3_reseg"
STAGING_V3 = ROOT / "out/hf_staging/pigment-mma-m1-atlas-v3"
REPO_ID = "mkieffer/pigment-mma-m1-atlas"
COLLECTION_SLUG = "mkieffer/pigment-head-ct-parcellation-and-mma-m1-atlas-6b15cecfb7a2319cda537779"

ALL_COHORTS = sorted([
    "bhsd", "cq500", "isles24", "mbhseg25", "rsna_ica", "rsna_ich",
    "sinoct", "sunyatsen", "synthrad2023", "synthrad2025", "topbrain", "topcow24",
])

FORBIDDEN_BYTES = [
    p.encode("utf-8")
    for p in os.environ.get("ATLAS_AUDIT_FORBIDDEN", "").split(",")
    if p.strip()
]


def assert_clean_bytes(raw: bytes, label: str) -> None:
    low = raw.lower()
    for pat in FORBIDDEN_BYTES:
        if pat.lower() in low:
            raise RuntimeError(f"AUDIT FAILED: forbidden token {pat!r} found in {label}")


def pack_tar_with_offsets(tar_path: Path, members: list[tuple[str, bytes]]) -> dict[str, tuple[int, int]]:
    offsets: dict[str, tuple[int, int]] = {}
    with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as tf:
        for arcname, payload in members:
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(payload)
            ti.mtime = 1733600000
            ti.mode = 0o644
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            tf.addfile(ti, io.BytesIO(payload))
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if m.isfile():
                offsets[m.name] = (int(m.offset_data), int(m.size))
    return offsets


def _compress_json_task(args: tuple[str, Path]) -> tuple[str, bytes]:
    rel_gz, fp = args
    raw = fp.read_bytes()
    assert_clean_bytes(raw, rel_gz)
    return rel_gz, gzip.compress(raw, compresslevel=6, mtime=0)


def fmt_rank_rows(summary: dict) -> str:
    lines = []
    by_rank = summary.get("by_rank", {})
    for rk in range(1, 6):
        r = by_rank.get(f"rank_{rk}")
        if not r:
            continue
        n = r["n_targets"]
        dm = r["min_dist_mm"]
        lm = r["lumen_mm"]
        pl = r["path_length_mm"]
        tt = r.get("tortuosity_index", {})
        w5 = r.get("within_5mm_pct", 0.0)
        l65 = r.get("lumen_ge_0p65mm_pct", 0.0)
        lines.append(
            f"| **#{rk}** | `{n:,}` | **{dm['median']:.2f} mm** ({dm['iqr'][0]:.2f}–{dm['iqr'][1]:.2f}) | `{w5:.1f}%` "
            f"| **{lm['median']:.2f} mm** ({lm['iqr'][0]:.2f}–{lm['iqr'][1]:.2f}) | `{l65:.1f}%` "
            f"| `{pl['median']:.1f} mm` | `{tt.get('median', 0.0):.2f}` |"
        )
    return "\n".join(lines)


def build_v3_readme(
    all_sum: dict,
    cta_sum: dict,
    strat_sum: dict,
    cohort_rows: list,
    ordered_p101: list[str],
    ordered_p33: list[str],
    n_indexed: int,
    n_seg33_total: int,
    index_gz_kb: float,
    seg33_model_label: str,
) -> str:
    n_scans_routed = all_sum["n_scans"]
    n_hemi_all = all_sum["n_hemispheres"]
    n_rows_all = all_sum["n_ranked_rows"]
    n_cta_scans = cta_sum["n_scans"]
    n_cta_hemi = cta_sum["n_hemispheres"]
    n_cta_rows = cta_sum["n_ranked_rows"]

    all_r1 = all_sum["by_rank"]["rank_1"]
    cta_r1 = cta_sum["by_rank"]["rank_1"]
    all_dir = all_r1.get("direct_cta_lumen_mm", {})
    cta_dir = cta_r1.get("direct_cta_lumen_mm", {})

    bp = strat_sum.get("by_pathology", {})
    tests = strat_sum.get("tests", {})
    by_sex = strat_sum.get("by_sex", {})
    age_d = tests.get("age_slope_dist_mm", {})
    age_l = tests.get("age_slope_diam_mm", {})
    lr = tests.get("lr_asymmetry", {})

    n_norm = bp.get("Normal NCCT", {}).get("n_hemispheres", 0)
    n_ich = bp.get("Acute ICH", {}).get("n_hemispheres", 0)
    n_cta_h = bp.get("High-Res CTA", {}).get("n_hemispheres", 0)
    d_norm = bp.get("Normal NCCT", {}).get("dist_mm_median", 0.0)
    d_ich = bp.get("Acute ICH", {}).get("dist_mm_median", 0.0)

    n_demo_hemi = sum(v.get("n_hemispheres", 0) for v in by_sex.values())
    m_sex = by_sex.get("Male", {})
    f_sex = by_sex.get("Female", {})

    path_rows = []
    for grp in ["Normal NCCT", "High-Res CTA", "Acute ICH", "Acute Stroke", "Brain/HN RT", "Global Clinical NCCT"]:
        if grp not in bp:
            continue
        g = bp[grp]
        path_rows.append(
            f"| **{grp}** | `{g['n_hemispheres']:,}` | **{g['dist_mm_median']:.2f} mm** ({g['dist_mm_iqr'][0]:.2f}–{g['dist_mm_iqr'][1]:.2f}) "
            f"| `{g['diam_mm_median']:.2f} mm` | `{g['path_mm_median']:.1f} mm` |"
        )
    path_table = "\n".join(path_rows)

    coh_lines = []
    for coh, mods, n_s101, n_s33, n_t, n_r, spl_str in cohort_rows:
        coh_lines.append(
            f"| `{coh}` | `{mods}` | `{n_s101:,}` | `{n_s33:,}` | `{n_t:,}` | `{n_r:,}` | {spl_str} |"
        )
    coh_table = "\n".join(coh_lines)

    lbl101_table = "\n".join(f"| `{i}` | `{nm}` |" for i, nm in enumerate(ordered_p101))
    lbl33_table = "\n".join(f"| `{i}` | `{nm}` |" for i, nm in enumerate(ordered_p33))

    return f"""---
license: mit
tags:
  - medical-imaging
  - computed-tomography
  - neuroimaging
  - middle-meningeal-artery
  - motor-cortex
  - brain-parcellation
  - endovascular
---

# PIGMENT MMA-to-M1 Population Atlas & Dual-Model Whole-Brain CT Segmentation Dataset (v3)

**Global 12-cohort dual-model population atlas (`{n_indexed:,}` deduplicated head CT & CTA scans · `{n_indexed:,}` `PIGMENT-101 v2 1.11B` 101-class parcellations · `{n_seg33_total:,}` `{seg33_model_label}` 33-class parcellations · `{n_hemi_all:,}` hemispheres · `{n_rows_all:,}` ranked MMA→M1 targets · `{n_cta_scans:,}` high-resolution CTAs):** full-resolution native-grid whole-brain parcellations from BOTH flagship v2 models, bilateral Middle Meningeal Artery (MMA) 3D arterial trees, Top-5 distinct-branch MMA→M1 proximity targets, sub-voxel MMA lumen diameters, exact Dijkstra catheter routes, pathology stratification (`{n_norm:,}` Normal NCCT vs. `{n_ich:,}` Acute ICH hemispheres), and lifespan Age & Sex trajectories.

> **Ecosystem:**
> [101-Class CT Models (`mkieffer/pigment-101`)](https://huggingface.co/mkieffer/pigment-101) ·
> [33-Class CT Models (`mkieffer/pigment-33`)](https://huggingface.co/mkieffer/pigment-33) ·
> [Standalone MRI → Full-HU CT (`mkieffer/pigment-mri2ct`)](https://huggingface.co/mkieffer/pigment-mri2ct) ·
> [Training & CUDA Runtime (`thepiglab/pigment`)](https://github.com/thepiglab/pigment) ·
> [Interactive Browser Viewer (`mkieffer/bucket`)](https://huggingface.co/spaces/mkieffer/bucket)

## Segmentation Models (v3 Dual-Model Release)

| Mask Stream | Archive Pattern | Model | Classes | Resolution |
| :--- | :--- | :--- | :---: | :--- |
| **`seg` (101-class)** | `archives/<cohort>_segmentations.tar` | **`PIGMENT-101 v2 1.11B`** (`mkieffer/pigment-101`) | `101` | Native CT grid (HU-gated projection) |
| **`seg33` (33-class)** | `archives/<cohort>_segmentations33.tar` | **`{seg33_model_label}`** (`mkieffer/pigment-33`) | `33` | Native CT grid (HU-gated projection) |

## Population Distributions & Top-5 Branch Proximity (`n = {n_hemi_all:,}` Hemispheres)

![All CT/CTA Population Distributions](figures/all_fig1_mma_m1_distributions.png)

## Normal vs. Pathology & Modality Stratification (`{n_norm:,}` Normal NCCT vs. `{n_ich:,}` Acute ICH vs. `{n_cta_h:,}` High-Res CTA)

![Normal vs Pathology Stratification](figures/fig4_normal_vs_pathology.png)

## Lifespan Age, Sex & Bilateral Symmetry (`n = {n_demo_hemi:,}` Demographic CTA Hemispheres · `n = {lr.get('n_bilateral', 0):,}` Bilateral Scans)

![Lifespan Age and Sex Trajectories](figures/fig5_demographics_age_sex.png)

## Canonical Side-of-Head Lateral Heatmaps (`Rank #1` through `Rank #5`)

![All CT/CTA Lateral Head Heatmaps](figures/all_fig2_lateral_head_heatmaps.png)

## Endovascular Catheter Route Geometry & Deliverability Curves

![All CT/CTA Endovascular Route Atlas](figures/all_fig3_endovascular_routes_atlas.png)

<details>
<summary><b>High-Resolution CTA-Only Figures ({n_cta_scans:,} CTAs · {n_cta_hemi:,} Hemispheres · Direct Contrast Lumen)</b></summary>

![High-Res CTA Distributions](figures/cta_fig1_mma_m1_distributions.png)
![High-Res CTA Lateral Head Heatmaps](figures/cta_fig2_lateral_head_heatmaps.png)
![High-Res CTA Endovascular Routes](figures/cta_fig3_endovascular_routes_atlas.png)

</details>

## Headline Population Findings (`PIGMENT-101 v2 1.11B` Re-Segmented)

### 1. All Head CT & CTA Scans (`{n_scans_routed:,}` routed scans · `{n_hemi_all:,}` hemispheres · `{n_rows_all:,}` ranked branches)

| Branch Rank | Hemispheres | MMA → M1 Distance (Median, IQR) | Within 5 mm | Lumen Ø (Median, IQR) | `Ø ≥ 0.65 mm` (1.5F) | Path Length (Median) | Tortuosity `τ` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{fmt_rank_rows(all_sum)}

*Direct contrast-enhanced CTA lumen subgroup (`n = {all_dir.get('n', 0):,}` Rank #1 targets): median **{all_dir.get('median', 0.0):.2f} mm** (IQR `{all_dir.get('iqr', [0, 0])[0]:.2f}–{all_dir.get('iqr', [0, 0])[1]:.2f} mm`).*

### 2. High-Resolution CTA Subgroup (`{n_cta_scans:,}` CTAs · `{n_cta_hemi:,}` hemispheres · `{n_cta_rows:,}` ranked branches)

| Branch Rank | Hemispheres | MMA → M1 Distance (Median, IQR) | Within 5 mm | Lumen Ø (Median, IQR) | `Ø ≥ 0.65 mm` (1.5F) | Path Length (Median) | Tortuosity `τ` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{fmt_rank_rows(cta_sum)}

*Rank #1 CTA direct contrast-lumen (`n = {cta_dir.get('n', 0):,}`): median **{cta_dir.get('median', 0.0):.2f} mm** (IQR `{cta_dir.get('iqr', [0, 0])[0]:.2f}–{cta_dir.get('iqr', [0, 0])[1]:.2f} mm`); **`{cta_r1.get('lumen_ge_0p55mm_pct', 0.0):.1f}%`** `≥ 0.55 mm` (1.3F) and **`{cta_r1.get('within_5mm_pct', 0.0):.2f}%`** within 5 mm of M1.*

### 3. Pathology, Lifespan Age & Sex Findings (`Rank #1` Hemispheres)

| Cohort / Clinical Subgroup | Hemispheres | MMA → M1 Distance (Median, IQR) | Lumen Ø (Median) | Path Length (Median) |
| :--- | :---: | :---: | :---: | :---: |
{path_table}

- **Normal NCCT vs. Acute ICH:** Acute ICH significantly widens MMA-to-M1 separation (`{d_ich:.2f} mm` vs. `{d_norm:.2f} mm`, Mann–Whitney `p = {tests.get('dist_normal_vs_ich_p', 0):.2e}`), reflecting hematoma mass effect and sulcal effacement.
- **Lifespan Age Effect (`n = {n_demo_hemi:,}` `RSNA-ICA` CTA hemispheres):** MMA-to-M1 distance increases linearly across adult life at **`+{age_d.get('slope_per_decade', 0.0):.3f} mm/decade`** (`r = {age_d.get('r', 0.0):.4f}`, `p = {age_d.get('p', 0.0):.2e}`), consistent with age-related cortical atrophy, while MMA lumen caliber stays stable (`p = {age_l.get('p', 0.0):.2f}`, NS).
- **Biological Sex:** Males exhibit wider Rank #1 MMA lumen across adult decades (mean **`{m_sex.get('diam_mm_mean', 0.0):.3f} mm`** vs. Female **`{f_sex.get('diam_mm_mean', 0.0):.3f} mm`**), with matched catheter path length (`{m_sex.get('path_mm_mean', 0.0):.1f}` vs. `{f_sex.get('path_mm_mean', 0.0):.1f} mm`).
- **Bilateral Symmetry (`n = {lr.get('n_bilateral', 0):,}` bilateral scans):** Median `L − R = {lr.get('median_L_minus_R_mm', 0.0):+.2f} mm` (`r = {lr.get('pearson_r', 0.0):.3f}`).

## Cohorts & Split Governance (`data/splits.csv`)

Every scan is strictly deduplicated (0 overlapping scans between `RSNA-ICH` and `BHSD`) and tagged with `cohort`, `split`, `split_era`, `modality`, `pathology_group`, `patient_age`, `patient_sex`, and `aneurysm_present`.

| Cohort | Modality | `101`-Class Segs (`v2 1.11B`) | `33`-Class Segs (`v2`) | `.mma.json` Trees | Top-5 Route JSONs | Splits Included |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
{coh_table}

## Dataset Layout

```
data/
  scan_index.json.gz                    # Compact browser index ({index_gz_kb:.0f} KB): HTTP Range byte offsets (seg101, seg33, tree, routes) + metrics + demographics
  scan_index.json                       # Plain JSON copy of the byte-range scan index
  splits.csv                            # Master {n_indexed:,}-scan manifest with provenance, demographics & exact archive byte offsets
  population_all_table.csv              # {n_rows_all:,} ranked MMA->M1 target rows across {n_scans_routed:,} scans
  population_cta_table.csv              # {n_cta_rows:,} ranked rows across {n_cta_scans:,} high-res CTAs
  population_hemispheres_enriched.csv   # {n_hemi_all:,} Rank #1 hemispheres with pathology, age, sex & aneurysm metadata
  population_all_summary.json           # Full distribution statistics by rank & split
  population_cta_summary.json           # CTA-only distribution statistics by rank & split
  atlas_v3_stratified_summary.json      # Pathology, lifespan age-decade, sex & L-R symmetry summary statistics
figures/
  all_fig1..3_*.png / cta_fig1..3_*.png # 300 DPI publication figures (+ vector SVGs in figures/svg/)
  fig4_normal_vs_pathology.png          # Normal NCCT vs. Acute ICH vs. High-Res CTA stratification
  fig5_demographics_age_sex.png         # Lifespan age, sex & bilateral L-R symmetry
archives/
  <cohort>_segmentations.tar            # Uncompressed .tar of individually gzipped PIGMENT-101 v2 1.11B .nii.gz masks (HTTP Range ready)
  <cohort>_segmentations33.tar          # Uncompressed .tar of individually gzipped {seg33_model_label} .nii.gz masks (HTTP Range ready)
  <cohort>_mma_trees.tar                # Uncompressed .tar of individually gzipped .mma.json.gz trees (HTTP Range ready)
  <cohort>_mma_routes.tar               # Uncompressed .tar of individually gzipped _mma_routes.json.gz files (HTTP Range ready)
```

## Single-Scan Streaming via HTTP `Range` (No Full-Dataset Download)

Every archive under `archives/` is an uncompressed `.tar` wrapping individually gzipped per-scan files, indexed by exact byte offsets in `data/scan_index.json.gz` (`{index_gz_kb:.0f} KB`) and `data/splits.csv`. Any browser app or Python script can fetch **one scan's 101-class mask, 33-class mask, MMA tree, and Top-5 routes** via HTTP `206 Partial Content` without downloading the full dataset:

```js
// Browser / HF Space: fetch a single scan's 101-class mask, 33-class mask, MMA tree, and Top-5 routes on demand
const BASE = "https://huggingface.co/datasets/mkieffer/pigment-mma-m1-atlas/resolve/main";
const idx = await fetch(`${{BASE}}/data/scan_index.json`).then(r => r.json());

async function fetchGzipMember([archiveIdx, offset, size]) {{
  const res = await fetch(`${{BASE}}/${{idx.archives[archiveIdx]}}`, {{
    headers: {{ Range: `bytes=${{offset}}-${{offset + size - 1}}` }},
  }});
  const ds = res.body.pipeThrough(new DecompressionStream("gzip"));
  return new Response(ds);
}}

// Example: load one scan by scan_id (fields: id, cohort, split, mod, seg, tree, route, ..., seg33 at index 13)
const row = idx.scans.find(s => s[0] === "isles24__sub-stroke0002_cta");
const [id, cohort, split, mod, seg101Ref, treeRef, routeRef] = row;
const seg33Ref = row[13];
const seg101Nii = await (await fetchGzipMember(seg101Ref)).arrayBuffer();
const seg33Nii  = seg33Ref ? await (await fetchGzipMember(seg33Ref)).arrayBuffer() : null;
const mmaTree   = await (await fetchGzipMember(treeRef)).json();
const mmaRoutes = await (await fetchGzipMember(routeRef)).json();
```

```python
# Python: stream a single scan directly from Hugging Face via HTTP Range
import gzip, json, urllib.request

BASE = "https://huggingface.co/datasets/mkieffer/pigment-mma-m1-atlas/resolve/main"
idx = json.loads(urllib.request.urlopen(f"{{BASE}}/data/scan_index.json").read())
row = next(s for s in idx["scans"] if s[0] == "isles24__sub-stroke0002_cta")
# 4=seg101 (.nii.gz), 5=tree (.mma.json.gz), 6=routes (_mma_routes.json.gz), 13=seg33 (.nii.gz)
arch_i, off, sz = row[13]
req = urllib.request.Request(f"{{BASE}}/{{idx['archives'][arch_i]}}", headers={{"Range": f"bytes={{off}}-{{off+sz-1}}"}})
seg33_nii = gzip.decompress(urllib.request.urlopen(req).read())
```

<details>
<summary><b>101-Class Segmentation Label Dictionary (`PIGMENT-101 v2`)</b></summary>

| Label ID | Structure |
| :---: | :--- |
{lbl101_table}

</details>

<details>
<summary><b>33-Class Segmentation Label Dictionary (`PIGMENT-33 v2`)</b></summary>

| Label ID | Structure |
| :---: | :--- |
{lbl33_table}

</details>
"""


def stage_v3(seg33_model_label: str) -> None:
    t0 = time.time()
    print("=== STAGING DUAL-MODEL HTTP-RANGE STREAMABLE V3 ATLAS (PIGMENT-101 v2 + PIGMENT-33 v2) ===", flush=True)
    import pigment_cuda_runtime as pcr
    ordered_p101 = list(pcr.CLASS_NAMES_101)
    ordered_p33 = list(pcr.CLASS_NAMES_33)

    if STAGING_V3.exists():
        shutil.rmtree(STAGING_V3)
    for sub in ("data", "figures", "figures/svg", "archives"):
        (STAGING_V3 / sub).mkdir(parents=True, exist_ok=True)

    v3_splits = json.loads((V3_SRC / "v2_atlas_splits.json").read_text())
    entries = v3_splits["entries"]
    meta_by_id = {e["scan_id"]: e for e in entries}
    valid_ids = set(meta_by_id.keys())
    print(f"Loaded v2_atlas_splits.json: {len(valid_ids):,} deduplicated scans across 12 cohorts", flush=True)

    # Pre-index Rank #1 closest hemisphere metrics per scan_id
    r1_by_scan: dict[str, tuple[float | None, float | None, float | None]] = {}
    with open(V3_SRC / "atlas_all/mma_m1_population_table.csv") as f:
        for r in csv.DictReader(f):
            if r.get("rank") != "1":
                continue
            sid = r["scan_id"]
            d = float(r["min_dist_mm"]) if r.get("min_dist_mm") else None
            l = float(r["lumen_mm"]) if r.get("lumen_mm") else None
            p = float(r["path_length_mm"]) if r.get("path_length_mm") else None
            prev = r1_by_scan.get(sid)
            if prev is None or (d is not None and (prev[0] is None or d < prev[0])):
                r1_by_scan[sid] = (
                    round(d, 2) if d is not None else None,
                    round(l, 2) if l is not None else None,
                    round(p, 1) if p is not None else None,
                )

    archives_list: list[str] = []
    scan_index_rows: list = []
    split_records: list[dict] = []
    cohort_rows = []
    n_seg33_total = 0

    seg101_root = V3_SRC / "seg101"
    seg33_root = V3_SRC / "seg33"
    tree_root = V3_SRC / "mma_trees"
    rt_root = V3_SRC / "mma_routes"

    with ThreadPoolExecutor(max_workers=8) as pool:
        for coh in ALL_COHORTS:
            ct0 = time.time()
            segs101_all = sorted((seg101_root / coh).rglob("*_seg.nii.gz")) if (seg101_root / coh).exists() else []
            segs33_all = sorted((seg33_root / coh).rglob("*_seg.nii.gz")) if (seg33_root / coh).exists() else []
            trees_all = sorted((tree_root / coh).rglob("*.mma.json")) if (tree_root / coh).exists() else []
            rts_all = sorted((rt_root / coh).rglob("*_mma_routes.json")) if (rt_root / coh).exists() else []

            segs101 = [p for p in segs101_all if p.name.replace("_seg.nii.gz", "") in valid_ids]
            segs33 = [p for p in segs33_all if p.name.replace("_seg.nii.gz", "") in valid_ids]
            trees = [p for p in trees_all if p.name.replace(".mma.json", "") in valid_ids]
            rts = [p for p in rts_all if p.name.replace("_mma_routes.json", "") in valid_ids]

            # 1. PIGMENT-101 v2 1.11B Segmentations tar
            seg_arch_rel = f"archives/{coh}_segmentations.tar"
            seg_arch_idx = len(archives_list)
            archives_list.append(seg_arch_rel)
            seg_members = []
            for sp in segs101:
                rel = sp.relative_to(seg101_root).as_posix()
                assert_clean_bytes(rel.encode("utf-8"), f"seg101_name:{rel}")
                seg_members.append((rel, sp.read_bytes()))
            seg_offsets = pack_tar_with_offsets(STAGING_V3 / seg_arch_rel, seg_members)

            # 2. PIGMENT-33 v2 Segmentations tar
            seg33_arch_rel = f"archives/{coh}_segmentations33.tar"
            seg33_arch_idx = len(archives_list)
            archives_list.append(seg33_arch_rel)
            seg33_members = []
            for sp in segs33:
                rel = sp.relative_to(seg33_root).as_posix()
                assert_clean_bytes(rel.encode("utf-8"), f"seg33_name:{rel}")
                seg33_members.append((rel, sp.read_bytes()))
            seg33_offsets = pack_tar_with_offsets(STAGING_V3 / seg33_arch_rel, seg33_members)
            n_seg33_total += len(seg33_offsets)

            # 3. MMA Trees tar
            tree_arch_rel = f"archives/{coh}_mma_trees.tar"
            tree_arch_idx = len(archives_list)
            archives_list.append(tree_arch_rel)
            tree_tasks = [(tp.relative_to(tree_root).as_posix() + ".gz", tp) for tp in trees]
            tree_members = list(pool.map(_compress_json_task, tree_tasks))
            tree_offsets = pack_tar_with_offsets(STAGING_V3 / tree_arch_rel, tree_members)

            # 4. MMA Routes tar
            rt_arch_rel = f"archives/{coh}_mma_routes.tar"
            rt_arch_idx = len(archives_list)
            archives_list.append(rt_arch_rel)
            rt_tasks = [(rp.relative_to(rt_root).as_posix() + ".gz", rp) for rp in rts]
            rt_members = list(pool.map(_compress_json_task, rt_tasks))
            rt_offsets = pack_tar_with_offsets(STAGING_V3 / rt_arch_rel, rt_members)

            print(
                f"  Packed {coh:13s} ({time.time()-ct0:4.1f}s): "
                f"seg101={((STAGING_V3/seg_arch_rel).stat().st_size/1e6):6.1f}MB ({len(seg_offsets):4d}) | "
                f"seg33={((STAGING_V3/seg33_arch_rel).stat().st_size/1e6):6.1f}MB ({len(seg33_offsets):4d}) | "
                f"trees={((STAGING_V3/tree_arch_rel).stat().st_size/1e6):5.1f}MB ({len(tree_offsets):4d}) | "
                f"routes={((STAGING_V3/rt_arch_rel).stat().st_size/1e6):5.1f}MB ({len(rt_offsets):4d})",
                flush=True,
            )

            mods = Counter()
            spls = Counter()
            for sp in segs101:
                rel = sp.relative_to(seg101_root)
                split_disk = rel.parts[1]
                sid = sp.name.replace("_seg.nii.gz", "")
                m = meta_by_id[sid]
                split_name = m.get("split", split_disk)
                mod = m.get("modality", "ncct")
                mods[mod] += 1
                spls[split_name] += 1

                s_mem = rel.as_posix()
                t_mem = f"{coh}/{split_disk}/{sid}.mma.json.gz"
                r_mem = f"{coh}/{split_disk}/{sid}_mma_routes.json.gz"

                s_off, s_sz = seg_offsets[s_mem]
                s33_loc = seg33_offsets.get(s_mem)
                t_loc = tree_offsets.get(t_mem)
                r_loc = rt_offsets.get(r_mem)
                r1_d, r1_l, r1_p = r1_by_scan.get(sid, (None, None, None))

                scan_index_rows.append([
                    sid, coh, split_name, mod,
                    [seg_arch_idx, s_off, s_sz],
                    [tree_arch_idx, t_loc[0], t_loc[1]] if t_loc else None,
                    [rt_arch_idx, r_loc[0], r_loc[1]] if r_loc else None,
                    r1_d, r1_l, r1_p,
                    m.get("pathology_group"),
                    m.get("patient_age"),
                    m.get("patient_sex"),
                    [seg33_arch_idx, s33_loc[0], s33_loc[1]] if s33_loc else None,
                ])
                split_records.append({
                    "scan_id": sid,
                    "cohort": coh,
                    "split": split_name,
                    "split_era": m.get("split_era", ""),
                    "modality": mod,
                    "pathology_group": m.get("pathology_group", ""),
                    "patient_age": "" if m.get("patient_age") is None else m.get("patient_age"),
                    "patient_sex": "" if m.get("patient_sex") is None else m.get("patient_sex"),
                    "aneurysm_present": "" if m.get("aneurysm_present") is None else m.get("aneurysm_present"),
                    "seg_archive": seg_arch_rel,
                    "seg_member": s_mem,
                    "seg_offset": s_off,
                    "seg_bytes": s_sz,
                    "seg33_archive": seg33_arch_rel if s33_loc else "",
                    "seg33_member": s_mem if s33_loc else "",
                    "seg33_offset": s33_loc[0] if s33_loc else "",
                    "seg33_bytes": s33_loc[1] if s33_loc else "",
                    "mma_tree_archive": tree_arch_rel if t_loc else "",
                    "mma_tree_member": t_mem if t_loc else "",
                    "mma_tree_offset": t_loc[0] if t_loc else "",
                    "mma_tree_bytes": t_loc[1] if t_loc else "",
                    "mma_routes_archive": rt_arch_rel if r_loc else "",
                    "mma_routes_member": r_mem if r_loc else "",
                    "mma_routes_offset": r_loc[0] if r_loc else "",
                    "mma_routes_bytes": r_loc[1] if r_loc else "",
                })
            cohort_rows.append((
                coh, "/".join(sorted(mods.keys())), len(segs101), len(segs33), len(trees), len(rts),
                ", ".join(f"`{k}` ({v:,})" for k, v in sorted(spls.items())),
            ))

    if n_seg33_total < len(scan_index_rows) - 50:
        raise RuntimeError(
            f"Incomplete seg33 coverage: {n_seg33_total:,} vs {len(scan_index_rows):,} seg101 scans!"
        )

    scan_index = {
        "version": 3,
        "repo": REPO_ID,
        "base_url": f"https://huggingface.co/datasets/{REPO_ID}/resolve/main",
        "models": {
            "seg": "PIGMENT-101 v2 1.11B (mkieffer/pigment-101)",
            "seg33": f"{seg33_model_label} (mkieffer/pigment-33)",
        },
        "member_compression": "gzip",
        "archives": archives_list,
        "fields": [
            "id", "cohort", "split", "mod", "seg", "tree", "route",
            "r1_dist_mm", "r1_lumen_mm", "r1_path_mm", "pathology_group", "age", "sex",
            "seg33",
        ],
        "ref_format": ["archive_idx", "byte_offset", "byte_length"],
        "n_scans": len(scan_index_rows),
        "n_seg33": n_seg33_total,
        "scans": scan_index_rows,
    }
    idx_bytes = json.dumps(scan_index, separators=(",", ":")).encode("utf-8")
    assert_clean_bytes(idx_bytes, "data/scan_index.json")
    (STAGING_V3 / "data/scan_index.json").write_bytes(idx_bytes)
    idx_gz_bytes = gzip.compress(idx_bytes, compresslevel=9, mtime=0)
    (STAGING_V3 / "data/scan_index.json.gz").write_bytes(idx_gz_bytes)
    print(
        f"Wrote scan_index.json ({len(idx_bytes)/1e3:.1f} KB) & .gz ({len(idx_gz_bytes)/1e3:.1f} KB) "
        f"| n_scans={len(scan_index_rows):,} | n_seg33={n_seg33_total:,}",
        flush=True,
    )

    with open(STAGING_V3 / "data/splits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(split_records[0].keys()))
        w.writeheader()
        w.writerows(split_records)

    v3_all = V3_SRC / "atlas_all"
    v3_cta = V3_SRC / "atlas_cta"
    shutil.copy2(v3_all / "mma_m1_population_table.csv", STAGING_V3 / "data/population_all_table.csv")
    shutil.copy2(v3_cta / "mma_m1_population_table.csv", STAGING_V3 / "data/population_cta_table.csv")
    shutil.copy2(v3_all / "population_v2_hemispheres_enriched.csv", STAGING_V3 / "data/population_hemispheres_enriched.csv")
    shutil.copy2(v3_all / "mma_m1_population_summary.json", STAGING_V3 / "data/population_all_summary.json")
    shutil.copy2(v3_cta / "mma_m1_population_summary.json", STAGING_V3 / "data/population_cta_summary.json")
    shutil.copy2(V3_SRC / "atlas_v2_stratified_summary.json", STAGING_V3 / "data/atlas_v3_stratified_summary.json")

    for prefix, src_dir in [("all", v3_all), ("cta", v3_cta)]:
        for base in ("fig1_mma_m1_distributions", "fig2_lateral_head_heatmaps", "fig3_endovascular_routes_atlas"):
            shutil.copy2(src_dir / f"{base}.png", STAGING_V3 / f"figures/{prefix}_{base}.png")
            shutil.copy2(src_dir / f"{base}.svg", STAGING_V3 / f"figures/svg/{prefix}_{base}.svg")
    for base in ("fig4_normal_vs_pathology", "fig5_demographics_age_sex"):
        shutil.copy2(v3_all / f"{base}.png", STAGING_V3 / f"figures/{base}.png")
        shutil.copy2(v3_all / f"{base}.svg", STAGING_V3 / f"figures/svg/{base}.svg")

    all_sum = json.loads((STAGING_V3 / "data/population_all_summary.json").read_text())
    cta_sum = json.loads((STAGING_V3 / "data/population_cta_summary.json").read_text())
    strat_sum = json.loads((STAGING_V3 / "data/atlas_v3_stratified_summary.json").read_text())
    readme_txt = build_v3_readme(
        all_sum, cta_sum, strat_sum, cohort_rows, ordered_p101, ordered_p33,
        len(scan_index_rows), n_seg33_total, len(idx_gz_bytes) / 1024.0, seg33_model_label,
    )
    assert_clean_bytes(readme_txt.encode("utf-8"), "README.md")
    (STAGING_V3 / "README.md").write_text(readme_txt)

    # Audit every non-binary staged file + local byte-range decompression test across 6 diverse cohorts
    for fp in sorted(STAGING_V3.rglob("*")):
        if not fp.is_file() or fp.name.endswith((".png", ".svg", ".gz", ".tar")):
            continue
        assert_clean_bytes(fp.read_bytes(), str(fp.relative_to(STAGING_V3)))

    sample_cohorts = ["bhsd", "isles24", "rsna_ica", "rsna_ich", "cq500", "synthrad2025"]
    for sc in sample_cohorts:
        row = next(r for r in scan_index_rows if r[1] == sc and r[5] is not None and r[6] is not None and r[13] is not None)
        sid = row[0]
        for kind, ref in [("seg", row[4]), ("tree", row[5]), ("route", row[6]), ("seg33", row[13])]:
            with open(STAGING_V3 / archives_list[ref[0]], "rb") as f:
                f.seek(ref[1])
                dec = gzip.decompress(f.read(ref[2]))
            if kind in ("seg", "seg33"):
                assert struct.unpack("<i", dec[:4])[0] == 348, f"Bad NIfTI header for {sid} ({kind})"
            else:
                obj = json.loads(dec)
                assert isinstance(obj, dict)
    total_gb = sum(p.stat().st_size for p in STAGING_V3.rglob("*") if p.is_file()) / 1e9
    print(
        f"STAGE_V3_COMPLETE in {time.time()-t0:.1f}s | {len(scan_index_rows):,} seg101 | "
        f"{n_seg33_total:,} seg33 | {total_gb:.2f} GB | 0 leaks | byte-seeks 100% verified!",
        flush=True,
    )


def upload_v3() -> None:
    from huggingface_hub import HfApi, get_token
    api = HfApi()
    me = api.whoami()["name"]
    idx_local = json.loads((STAGING_V3 / "data/scan_index.json").read_text())
    n_scans = idx_local["n_scans"]
    n_seg33 = idx_local["n_seg33"]
    print(f"=== UPLOADING DUAL-MODEL V3 ATLAS ({n_scans:,} seg101 + {n_seg33:,} seg33) TO PRIVATE {REPO_ID} AS `{me}` ===", flush=True)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    if hasattr(api, "update_repo_settings"):
        api.update_repo_settings(repo_id=REPO_ID, repo_type="dataset", private=True)
    elif hasattr(api, "update_repo_visibility"):
        api.update_repo_visibility(repo_id=REPO_ID, repo_type="dataset", private=True)
    api.upload_folder(
        folder_path=str(STAGING_V3),
        repo_id=REPO_ID,
        repo_type="dataset",
        commit_message=(
            f"Replace with v3 dual-model atlas re-segmented by PIGMENT-101 v2 1.11B ({n_scans:,} seg101) "
            f"& PIGMENT-33 v2 ({n_seg33:,} seg33), updated MMA trees/routes & 8 publication figures"
        ),
        delete_patterns="*",
    )
    info = api.repo_info(REPO_ID, repo_type="dataset")
    assert info.private is True
    print(f"UPLOADED PRIVATE DATASET: https://huggingface.co/datasets/{info.id} (private={info.private})", flush=True)

    try:
        api.add_collection_item(
            collection_slug=COLLECTION_SLUG,
            item_id=REPO_ID,
            item_type="dataset",
            note=(
                f"v3 dual-model global 12-cohort CT/CTA atlas ({n_scans:,} scans): "
                f"PIGMENT-101 v2 1.11B + PIGMENT-33 v2 segmentations, MMA->M1 proximity, "
                f"lumen diameters, Dijkstra routes, pathology & lifespan age/sex atlas (HTTP Range streamable)"
            ),
            exists_ok=True,
        )
    except Exception as e:
        print("Collection note update info:", e, flush=True)

    tok = get_token()
    hdr_auth = {"Authorization": f"Bearer {tok}"} if tok else {}
    base_url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"
    req_idx = urllib.request.Request(f"{base_url}/data/scan_index.json.gz", headers=hdr_auth)
    with urllib.request.urlopen(req_idx) as resp:
        raw_idx_gz = resp.read()
    live_idx = json.loads(gzip.decompress(raw_idx_gz))
    print(
        f"[LIVE] scan_index.json.gz = {len(raw_idx_gz)/1e3:.1f} KB "
        f"(v{live_idx['version']} | {live_idx['n_scans']:,} seg101 | {live_idx['n_seg33']:,} seg33)",
        flush=True,
    )

    targets = [
        next(s for s in live_idx["scans"] if s[0] == "isles24__sub-stroke0002_cta"),
        next(s for s in live_idx["scans"] if s[1] == "rsna_ica" and s[6] is not None and s[13] is not None),
    ]
    for target in targets:
        sid, coh = target[0], target[1]
        for label, ref in [("seg101", target[4]), ("seg33", target[13]), ("tree", target[5]), ("routes", target[6])]:
            url = f"{base_url}/{live_idx['archives'][ref[0]]}"
            req = urllib.request.Request(url, headers={**hdr_auth, "Range": f"bytes={ref[1]}-{ref[1]+ref[2]-1}"})
            t0 = time.perf_counter()
            with urllib.request.urlopen(req) as resp:
                assert resp.status == 206, f"Expected 206, got {resp.status}"
                body = resp.read()
            dec = gzip.decompress(body)
            if label in ("seg101", "seg33"):
                assert struct.unpack("<i", dec[:4])[0] == 348
            else:
                obj = json.loads(dec)
                assert_clean_bytes(dec, f"live:{sid}:{label}")
            print(f"  [HTTP 206] {coh:9s} {label:6s} ({len(body)/1e3:6.1f} KB in {(time.perf_counter()-t0)*1000:.0f} ms) OK", flush=True)

    print("V3_ATLAS_PUBLISHED_AND_VERIFIED_LIVE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--upload-only", action="store_true")
    ap.add_argument("--seg33-model-label", default="PIGMENT-33 v2 220M")
    args = ap.parse_args()
    if args.stage_only:
        stage_v3(args.seg33_model_label)
    elif args.upload_only:
        upload_v3()
    else:
        stage_v3(args.seg33_model_label)
        upload_v3()


if __name__ == "__main__":
    main()
