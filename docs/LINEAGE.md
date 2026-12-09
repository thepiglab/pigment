# PIGMENT Model & Synthesizer Lineage Ledger

This ledger tracks the exact provenance between every **MRI → CT synthesizer generation (`v3`, `v4`, `v5`)** and every **CT parcellation model (`PIGMENT-101`, `PIGMENT-33`, and edge distillations)** so it is always unambiguous which synthesizer generated which training data and which models are newer standalone releases.

---

## Lineage Diagram

```mermaid
flowchart TB
    subgraph SYN["MRI → CT Synthesizer Generations"]
        M3["MRI2CT v3 (9.5M, legacy)<br/>Label-dependent · Brain-window only"]
        M4S["MRI2CT v4-Synth (28.6M)<br/>Label-guided · 4 Styles · Full-HU"]
        M4F["MRI2CT v4-FullHU (28.6M) & v4-Lite (10.4M)<br/>Standalone Label-Free · 128×160×96"]
        M5["MRI2CT v5 Sub-mm 0.67mm & FLUX.2 Suite<br/>v5-PhotoClean / v5-Sharp / v5-PhotoSharp (29M)<br/>v5-WM-Refine (240M Hann 3D DiT) · v5-FLUX.2-LoRA (4B)"]
        M5B["MRI2CT v5-Browser (10.4M FP32/FP16 ONNX)<br/>Standalone Client-Side WebGPU / WASM"]
    end

    subgraph POOLS["Train-Only Synthetic CT Pools (Zero Holdout Overlap)"]
        P3["synth_ct_v3<br/>(3 styles)"]
        P4["synth_ct_v4<br/>(3,768 scans · 4 styles incl. H&N)"]
        P5["synth_ct_v5<br/>(3,768 scans · 50% v5-Sharp + 50% v5-PhotoSharp)"]
    end

    subgraph SEG["CT Parcellation Models (CT-Only Input at Inference)"]
        V1["PIGMENT-101 v1 (57M / 229M / 500M / 1.11B)<br/>PIGMENT-33 (55M / 123.5M / 220M)<br/>v1 Edge: 14M CPU · 9.5M WASM"]
        V2["PIGMENT-101 v2 (57M / 229M / 1.11B)<br/>+ 5,746 real pseudo-CTs + SynthRAD2025"]
        V2E["PIGMENT-101 v2 Edge (Re-Distilled)<br/>v2 14M CPU ONNX · v2 9.5M Browser WASM"]
        P33V2["PIGMENT-33 v2 Complete Suite<br/>55M · 123.5M Flagship · 220M · 14M CPU · 9.5M WASM"]
        V3A["PIGMENT-101 v3 Ablation (57M)<br/>Controlled v4 vs v5 synth-CT test"]
        AT3["Population Atlas v3 (11,736 scans · 12 cohorts)<br/>PIGMENT-101 v2 1.11B (seg101) + PIGMENT-33 v2 123.5M (seg33)"]
    end

    M3 --> P3 --> V1
    M4S --> P4 --> V2
    M4F -. "Coarse global prior" .-> M5
    M4S -. "Coarse prior for train-only pool" .-> P5
    M5 --> P5
    V2 -. "1.11B Teacher KD" .-> V2E
    P5 --> V2E
    P5 --> P33V2
    P5 --> V3A
    V2 --> AT3
    P33V2 --> AT3
```

---

## Exact Generation-by-Generation Provenance Table

| Generation / Artifact | Synthetic CT Pool Used | Real Paired CTs | Real Pseudo-Labeled CTs | Teacher / Parent | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`PIGMENT-101 v1`** (`57M`, `229M`, `500M`, `1.11B`) | **`synth_ct_v3`** (`MRI2CT v3`) | `v1` 3 cohorts (`ISLES-24`, `Sun Yat-sen`, `SynthRAD23`) | `MBH-Seg` only | — | Released (`mkieffer/pigment-101`) |
| **`PIGMENT-33`** (`55M`, `123.5M`, `220M`, `9.5M` WASM) | **`synth_ct_v3`** (`MRI2CT v3`) | `v1` 3 cohorts | `MBH-Seg` only | `123.5M` → `9.5M` WASM | Released (`mkieffer/pigment-33`) |
| **`PIGMENT-101 v1` Edge** (`14M` CPU `0.7583`, `9.5M` WASM `0.7234`) | **`synth_ct_v3`** (`MRI2CT v3`) | `v1` 3 cohorts | `MBH-Seg` only | `v1 1.11B` (`14M`) / `v1 229M` (`9.5M`) | Released (being superseded by `v2` Edge) |
| **`PIGMENT-101 v2`** (`57M`, `229M`, `1.11B`) | **`synth_ct_v4`** (`MRI2CT v4-Synth`, `3,768` scans) | `v2` 4 cohorts (`+SynthRAD2025` H&N) | `v2_real_pseudo` (`5,746` scans: `MBH-Seg`, `RSNA-ICA/ICH`, `CQ500`) | Warm-started from `v1` | **Active Flagship (`mkieffer/pigment-101`)** |
| **`PIGMENT-101 v2` Edge** (`v2` `14M` CPU, `v2` `9.5M` WASM) | **`synth_ct_v5`** (`v5-Sharp` + `v5-PhotoSharp`, `3,768` scans) | `v2` 4 cohorts | `v2_real_pseudo` (`5,746` scans) | **`PIGMENT-101 v2 1.11B`** | **Released (`mkieffer/pigment-101`): `+1.15%` WASM / `+1.45%` CPU on unseen `SynthRAD2025` (`9/9` wins)** |
| **`PIGMENT-33 v2` GPU Suite** (`55M`, **`123.5M` Flagship**, `220M`) | **`synth_ct_v5`** (`v5-Sharp` + `v5-PhotoSharp`, `3,768` scans) | `v2` 4 cohorts | `v2_real_pseudo` (`5,745` scans, exact `101→33` LUT) | Warm-started from `v1` | **Active Flagship (`mkieffer/pigment-33`): `123.5M` leads all splits (`0.8696` `v1` locked / `0.7993` `SynthRAD2025` / `0.8018` `Mac32`)** |
| **`PIGMENT-33 v2` Edge** (`9.5M` WASM & `14M` CPU ONNX) | **`synth_ct_v5`** (`v5-Sharp` + `v5-PhotoSharp`, `3,768` scans) | `v2` 4 cohorts | `v2_real_pseudo` (`5,745` scans, exact `101→33` LUT) | **`PIGMENT-33 v2 123.5M`** (`14M`) / `220M` (`9.5M`) | **Released (`mkieffer/pigment-33`): `9.5M` WASM (`0.8564` / `0.7940`) & `14M` CPU (`0.8652` / `0.7984`, `99.991%` ORT parity)** |
| **`PIGMENT-101 v3` Ablation** (`57M`) | **`synth_ct_v5`** (`v5-Sharp` + `v5-PhotoSharp`) | `v2` 4 cohorts | `v2_real_pseudo` (`5,746` scans) | Warm-started from `v2 57M` | **Completed: Statistical tie vs `v2 57M` (`-0.01%` `n=142` $p=0.97$; `+0.09%` `n=9` $p=0.73$)** |
| **Population Atlas `v3`** (`11,736` CT/CTA scans, `23,164` hemispheres) | — (inference only) | 12 global cohorts | — | **`PIGMENT-101 v2 1.11B`** (`seg101`) + **`PIGMENT-33 v2 123.5M`** (`seg33`) | **Published (`mkieffer/pigment-mma-m1-atlas`, HTTP `206` streamable)** |

---

## MRI → CT Synthesizer Versions At a Glance

| Synthesizer | Role | Used to Train `PIGMENT-101`? |
| :--- | :--- | :--- |
| **`MRI2CT v3`** (`9.5M`, legacy) | Historical Brain-window synthesizer (requires FreeSurfer labels) | **Yes → trained `PIGMENT-101 v1` & `PIGMENT-33`** |
| **`MRI2CT v4-Synth`** (`28.6M`) | Label-guided 4-style Full-HU synthetic CT generator | **Yes → trained `PIGMENT-101 v2` (`57M`, `229M`, `1.11B`)** |
| **`MRI2CT v4-FullHU` / `v4-Lite`** (`28.6M` / `10.4M`) | Standalone label-free `128×160×96` Full-HU CT model & coarse prior for `v5` | Coarse global prior for `v5` |
| **`MRI2CT v5-PhotoClean` / `v5-Sharp` / `v5-PhotoSharp`** (`29M`, `0.67 mm`) | Standalone native sub-mm Full-HU CT champions (`v5-PhotoClean`: `72.0 HU` Head / `7.58 HU` Brain / `0.8046` Judge, speckle-free) | **No (not in `v1`/`v2` server models)**; `v5-Sharp + v5-PhotoSharp` generated `synth_ct_v5` for **`v2` Edge KD** (`+1.15%`/`+1.45%` on unseen H&N) & `57M` `v3` ablation |
| **`MRI2CT v5-WM-Refine`** (`240M` `FLUX.2` 3D DiT, Hann Zero-Drift) | Native `0.67 mm` `v5-Sharp` prior + Hann-overlap zero-drift `FLUX.2` 3D World Model (`Head 86.0 / K=2 82.8 HU`, `Judge M1 = 0.8520` [`+3.11%`], real-CT 3D texture) | **No** (standalone photorealistic synthesis) |
| **`MRI2CT v5-FLUX.2-LoRA-3D`** (`4B` + `r=64` LoRA) | Pre-trained Black Forest Labs `FLUX.2-klein-base-4B` (Apache 2.0) LoRA adapter | **No** (standalone synthesis & benchmark) |
| **`MRI2CT v5-Browser`** (`10.4M`, `65.3 MB` FP32 / `32.8 MB` FP16 ONNX) | Standalone single-pass high-frequency model for zero-server browser WebGPU/WASM Space (`Head 64.35 / Brain 7.47 HU / Judge 0.8013`) | **No** (client-side browser deployment) |
