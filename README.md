# PIGMENT

**Whole-brain head CT parcellation (`101` & `33` structures), sub-millimeter 3D T1w MRI → Full-HU CT synthesis (`MRI2CT v4 / v5` + Black Forest Labs `FLUX.2`), SOTA 3D U-Net distillation, custom fused CUDA inference, and `11,730`-scan population MMA-to-M1 endovascular route analysis.**

- **Interactive Spaces:** [3D CT & MMA Viewer (`mkieffer/bucket`)](https://huggingface.co/spaces/mkieffer/bucket) · [Live MRI → Full-HU CT (`mkieffer/pigment-mri2ct`)](https://huggingface.co/spaces/mkieffer/pigment-mri2ct) · [GitHub Pages Viewer](https://thepiglab.github.io/bucket/) ([thepiglab/bucket](https://github.com/thepiglab/bucket))
- **Model Weights & Atlas (Hugging Face):** [`mkieffer/pigment-101`](https://huggingface.co/mkieffer/pigment-101) · [`mkieffer/pigment-33`](https://huggingface.co/mkieffer/pigment-33) · [`mkieffer/pigment-mri2ct`](https://huggingface.co/mkieffer/pigment-mri2ct) · [`mkieffer/pigment-mma-m1-atlas`](https://huggingface.co/datasets/mkieffer/pigment-mma-m1-atlas)
- **Model & Synthesizer Provenance:** See [docs/LINEAGE.md](docs/LINEAGE.md) for the exact mapping of which `MRI2CT` generation (`v3`, `v4`, `v5`) trained each `PIGMENT` release.

## Inference Tracks

```mermaid
flowchart LR
    CT["Raw Head CT / CTA (.nii.gz)"] --> PREP["Skull-Anchored Box + 5-ch CT Physics"]
    PREP --> PARC["PIGMENT-101 / 33 (CUDA 57M-1.11B · CPU 14M · WASM 9.5M)"]
    PARC --> PROJ["Native Full-Res HU-Gated Parcellation"]
    PROJ --> MMA["Rust MMA Tracer + 2D PSF Lumen + Dijkstra Routes"]
    MMA --> ATLAS["11,730-Scan Population MMA-to-M1 Atlas"]

    MRI["Raw 3D T1w MRI (.nii.gz) + Style (0..3)"] --> M2C["PIGMENT-MRI2CT v4 (28.6M PT · 10.4M ONNX)"]
    M2C --> SCT4["Full-HU CT Prior (-1024..+2048 HU)"]
    SCT4 --> V5["v5 Sub-mm 0.67mm Refiners (PhotoSharp 3D U-Net · FLUX.2 3D World Model DiT · FLUX.2-klein-4B LoRA)"]
    V5 --> SCT5["High-Fidelity Sub-mm Clinical Head CT"]
```

---

## End-to-End Annotation & Training Pipeline

Standard head CT lacks the soft-tissue contrast needed to trace fine cortical gyri or deep nuclei by hand. **PIGMENT solves this by generating ground-truth annotations offline from co-registered brain MRIs, while training and running all parcellation models strictly on CT alone.**

```mermaid
flowchart TB
    subgraph S1["1. Paired CT + T1w MRI (Gold Real-CT Supervision)"]
        P_MRI["Paired T1w MRI (Sun Yat-sen, SynthRAD23/25, ISLES-24)"] --> FS1["FreeSurfer 8.1.0 SynthSeg (--parc --robust)"]
        FS1 --> LBL1["101-Class & 33-Class Anatomical Labels"]
        P_CT["Co-Registered Head CT"] --> PAIR["Paired CT + MRI-Derived Labels"]
        LBL1 --> PAIR
    end

    subgraph S2["2. Zero-Leakage Split Gate (train/leakage_guard.py)"]
        PAIR --> DEDUP["Patient Clustering + 3D Brain/Skull Biometric Dedup"]
        DEDUP --> TR_REAL["TRAIN Real CTs"]
        DEDUP --> VAL_TEST["100% Real-CT VAL & Locked Test (Strict Isolation)"]
    end

    subgraph S3["3. Train-Only Scale-Up (Never Touches VAL / Test)"]
        M_ONLY["Unpaired Brain MRIs (Mindboggle-101, IXI, NKI-Elderly)"] --> FS2["FreeSurfer SynthSeg Labels"]
        TR_REAL --> M2C_TR["Train PIGMENT-MRI2CT v4 (4 Scanner Styles, Full-HU)"]
        M2C_TR --> SYNTH["Synthesize Multi-Kernel CTs (train-only)"]
        M_ONLY --> SYNTH
        FS2 --> SYNTH

        U_CT["Unlabeled Clinical CTs & CTAs (MBH-Seg, RSNA-ICA/ICH, CQ500)"] --> BIO["Biometric Holdout Filter vs. VAL & Test"]
        BIO --> PSEUDO["Frozen 1.11B Teacher Mirror-TTA Pseudo-Labels (train-only)"]
    end

    subgraph S4["4. Frontier CT Parcellation & Edge Distillation"]
        TR_REAL --> FRONT["Train Frontier 3D U-Nets (57M -> 1.11B, CT-Only Input)"]
        SYNTH --> FRONT
        PSEUDO --> FRONT
        FRONT --> EVAL["Model Selection Strictly on Real-CT VAL"]
        VAL_TEST -.-> EVAL
        FRONT --> KD["Distillation (Logit-Std + CWD + DKD + MS-DS)"]
        KD --> DEPLOY["14M CPU ONNX · 9.5M Browser WASM · MMA-M1 Atlas"]
    end
```

### Modality & Annotation At a Glance

| Track | Model Input (Train & Inference) | Initial Ground-Truth Source | Validation & Locked Test |
| :--- | :--- | :--- | :--- |
| **`PIGMENT-101` & `PIGMENT-33`** | **Head CT / CTA only** (5-ch physics + skull box; zero MRI at inference) | Offline FreeSurfer 8.1.0 `mri_synthseg --parc --robust` on co-registered T1w MRIs, transferred onto the paired CT grid | **100% real paired CTs** (zero synthetic or pseudo-labeled scans) |
| **Train-Only Synthetic CTs** | **Head CT only** (synthesized across 4 scanner kernels) | FreeSurfer SynthSeg on unpaired T1w MRIs + `PIGMENT-MRI2CT v4` | Train split only |
| **Train-Only Real Pseudo-Labels** | **Real clinical NCCT & CTA** (normal, ICH, aneurysm, trauma) | Frozen single-teacher `PIGMENT-101 1.11B` Mirror-TTA | Train split only (biometric-filtered against all holdouts) |
| **`PIGMENT-MRI2CT v4`** | **Raw 3D T1w MRI + Style ID (`0..3`)** (label-free at inference) | Co-registered real Full-HU Head CT (`-1024..+2048 HU`) + frozen `PIGMENT-101` perceptual/seg supervision | **100% real paired CT+MRI** across unseen centers |

### Stage-by-Stage Training Scripts

| Stage | Goal | Key Details | Script |
| :---: | :--- | :--- | :--- |
| **0. Labels & Splits** | Generate offline MRI annotations & enforce zero leakage | FreeSurfer 8.1.0 SynthSeg → 101/33 taxonomy; patient clustering + 3D biometric brain/skull dedup | `train/prepare_ham101_dataset.py`, `train/leakage_guard.py` |
| **1. MRI → Full-HU CT (`v4`)** | Train standalone 4-style MRI-to-CT synthesizer | 5-stage Style-FiLM + SE + Bottleneck-MHSA 3D U-Net; Full-HU + Bone + Brain L1 + frozen `PIGMENT-101` perceptual loss | `train/train_mri2ct_v4.py` |
| **1b. Sub-mm High-Freq CT (`v5` & `FLUX.2`)** | Recover native `0.67 mm` CT grain, sulci & diploë | Native 3D Residual U-Net + Dual-Scale SN-PatchGAN + 3D FFT (`v5-PhotoSharp`); `kart-wm` 3D World Model DiT + Flow Bridge (`v5-WM-Bridge`); Zero-Drift 3D-Context `FLUX.2-klein-base-4B` LoRA (`v5-FLUX.2-LoRA-3D`) | `train/train_mri2ct_v5.py`, `train/train_mri2ct_v5_flux2_wm.py`, `train/train_mri2ct_v5_flux2_nonar.py`, `train/flux2_latents.py` |
| **2. Synthetic CTs** | Expand anatomical diversity across 4 CT kernels | Synthesize multi-style train-only CTs from unpaired labeled MRIs | `train/train_mri2ct_v4.py synthesize` |
| **3. Frontier CT Models** | Train flagship `57M → 1.11B` CT-only parcellation U-Nets | `resenc_ms`, `muP` + `NorMuon3D`, 5-ch CT physics, Hierarchical Marginal Dice, Spectral 3D Aug | `train/train_pigment101_frontier.py`, `train/train_v10_frontier.py` |
| **4. Real-CT Self-Training** | Broaden clinical CT/CTA generalization | Single-teacher `1.11B` Mirror-TTA pseudo-labels across multi-continent NCCT/CTA cohorts (biometric-guarded) | `pigment_cuda_runtime.py --mode batch` |
| **5. Edge Distillation** | Compress `1.11B` teacher into CPU & browser models | Beyer Consistent + Logit-Std + CWD + DKD + Multi-Scale DS + OOD BN freeze → `14M` ONNX & `9.5M` WASM | `train/distill_frontier_lab.py`, `export_onnx.py` |
| **6. Locked-Test Eval** | Zero-leakage `2×2` & sub-mm CT evaluation | Paired 10,000-resample bootstrap 95% CIs, Wilcoxon tests, 3D radial FFT PSD, and frozen `PIGMENT-101 229M` anatomical judge | `train/eval_2x2_benchmark.py`, `train/eval_mri2ct_v5_locked_test.py` |

---

## Model Families

| Family | Task | Key Capabilities | Variants | Deployment |
| :--- | :--- | :--- | :--- | :--- |
| **`PIGMENT-101`** | 101-class Head CT parcellation | BA4 (`M1_post`), `M1_ant`, S1, 4 ventricles, 16 subcortical nuclei, brainstem, cerebellum, 64 cortical gyri | `1.11B`, `500M`, `229M`, `57M`, `14M` CPU (`27 MB`), Browser WASM (`18.5 MB`) | GPU servers, CPU, WebAssembly |
| **`PIGMENT-33`** | 33-class Head CT parcellation | BA4 (`M1_post`), `M1_ant`, S1, Broca, Wernicke, SMA, Insula, Deep GM, Ventricles, WM, Brainstem/Cerebellum | `220M`, `123.5M`, `55M`, Browser WASM (`19.0 MB`) | High-throughput M1 / browser |
| **`PIGMENT-MRI2CT v4 & v5`** | Standalone 3D T1w MRI → Full-HU CT | Label-free `-1024..+2048 HU` synthesis (`128×160×96` v4 + `0.67 mm` `224×256×160` v5 & Black Forest Labs `FLUX.2` 3D World Model / LoRA) | `v4` (`28.6M` / `10.4M` ONNX), `v5-PhotoSharp` (`29M`), `v5-WM-Bridge` (`240M` `FLUX.2` 3D DiT), `v5-FLUX.2-LoRA-3D` (`4B` + `186 MB` LoRA) | PyTorch GPU/CPU, ONNXRuntime, HF Space |

### `PIGMENT-101 v1` vs. `v2` Official `2×2` Locked Test Benchmark

Evaluated strictly on isolated held-out real Head CTs (**0 patient or biometric overlap**): `v1` Old Locked Test (`n = 142`: ISLES-24, Sun Yat-sen, SynthRAD2023) and `v2` New Locked Test (`n = 9`: unseen SynthRAD2025 Head & Neck RT).

![PIGMENT-101 v1 vs v2 Locked Test 2x2 Benchmark](docs/fig_pigment101_v1_vs_v2_2x2.png)

| Model | Params | `v1` Test (`n=142`) `Mac100` | `v1` `M1` / `BA4` | Unseen H&N (`n=9`) `Mac100` | Unseen H&N `M1` / `BA4` | `ISLES-24` | `Sun Yat-sen` | `SynthRAD23` | `SynthRAD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1 57M` | `57.2M` | `0.7649` | `0.8599 / 0.8173` | `0.6656` | `0.7916 / 0.7389` | `0.7076` | `0.7931` | `0.7940` | `0.6656` |
| **`v2 57M`** | `57.2M` | **`0.7658`** | **`0.8617 / 0.8194`** | **`0.6983` (+3.3%)** | **`0.8029 / 0.7476`** | **`0.7101`** | **`0.7933`** | **`0.7941`** | **`0.6983`** |
| `v1 229M` | `219.6M` | `0.7654` | `0.8597 / 0.8168` | `0.6819` | `0.7941 / 0.7420` | `0.7067` | `0.7913` | `0.7981` | `0.6819` |
| **`v2 229M`** | `219.6M` | **`0.7664`** | **`0.8604 / 0.8177`** | **`0.7039` (+2.2%)** | **`0.8079 / 0.7539`** | **`0.7086`** | **`0.7929`** | `0.7976` | **`0.7039`** |
| `v1 1.11B (s2)` | `1,111.4M` | `0.7684` | `0.8609 / 0.8188` | `0.6786` | `0.7942 / 0.7417` | `0.7084` | `0.7964` | `0.8004` | `0.6786` |
| **`v2 1.11B`** | `1,111.4M` | **`0.7687`** | **`0.8611 / 0.8190`** | **`0.7061` (+2.7%)** | **`0.8082 / 0.7551`** | **`0.7097`** | **`0.7967`** | `0.7998` | **`0.7061`** |
| `v1 14M CPU (SV)` | `13.8M` | `0.7555` | `0.8574 / 0.8135` | `0.6758` | `0.7915 / 0.7365` | `0.7011` | `0.7826` | `0.7828` | `0.6758` |

*Paired 10,000-resample bootstrap (`v2 1.11B` vs. `v1 1.11B s2`): zero regression on `v1` locked test (`ΔMac100 = +0.0005`, `95% CI [-0.0000, +0.0010]`, improved on `79/142` scans) and statistically significant gain on unseen `SynthRAD2025` (`ΔMac100 = +0.0274`, `95% CI [+0.0162, +0.0379]`, Wilcoxon `p = 0.0078`, improved on `8/9` scans; `VAL: +0.0224`, `p = 0.0039`, `9/9` scans).*

### `PIGMENT-MRI2CT v4` vs. `v5` Sub-mm & Black Forest Labs `FLUX.2` Locked Test Benchmark (`n = 91`)

Evaluated on strictly held-out multi-center paired CT+MRI cohorts (**0 patient overlap**): `v1` Old Locked Test (`n = 82`: Sun Yat-sen + SynthRAD2023) and `v2` Unseen Head & Neck (`n = 9`: SynthRAD2025) at native sub-millimeter `0.67 mm` (`224×256×160`). Anatomical preservation is scored by an **independent separate-family frozen `PIGMENT-101 229M` judge** (`resenc_ms`, excluded from MRI2CT training).

![PIGMENT-MRI2CT v5 + FLUX.2 Locked Test Showcase](docs/fig1_v5_flux2_showcase_locked_test.png)

![2.5x Zoom High-Frequency Texture and 3D Radial FFT Power Spectrum](docs/fig2_v5_flux2_zoom_hf_texture.png)

| Model | Params | `All (n=91)` Head MAE | Brain MAE | Bone MAE | PSNR / 3D SSIM | HF-FFT Err | Sharpness (`GR`, `1.0`=CT) | Judge `Mac100 / M1` | Unseen `SynthRAD25` Brain MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4-FullHU` (Baseline) | `28.6M` | `74.2 HU` | `9.39 HU` | `222.1 HU` | `25.97 dB / 0.848` | `0.4289` | `0.253` | `0.8013 / 0.8919` | `11.61 HU` |
| `v5-Clean` (`0.67 mm`) | `29.0M` | `73.3 HU` | **`7.64 HU`** | **`221.9 HU`** | **`26.00 dB / 0.849`** | `0.4283` | `0.269` | `0.8017 / 0.8913` | **`5.45 HU` (-53%)** |
| **`v5-Sharp`** (`0.67 mm`, Best Judge) | `29.0M` | **`72.2 HU`** | `7.68 HU` | `231.3 HU` | `25.87 dB / 0.841` | `0.3798` | `0.365` | **`0.8046 / 0.8941`** | **`5.47 HU` (-53%)** |
| `v5-UltraSharp` (`0.67 mm`) | `29.0M` | `72.5 HU` | `8.02 HU` | `232.7 HU` | `25.86 dB / 0.840` | `0.3515` | `0.570` | `0.8001 / 0.8932` | `5.58 HU` (-52%) |
| **`v5-PhotoSharp`** (`0.67 mm` Fast Champion) | `29.0M` | `73.3 HU` | `8.19 HU` | `233.7 HU` | `25.79 dB / 0.839` | **`0.3500`** | **`0.640` (2.5×)** | `0.7993 / 0.8920` | `5.72 HU` (-51%) |
| **`v5-WM-Bridge`** (`kart-wm` 3D DiT on `FLUX.2`, `K=1`) | `239.7M` | `89.5 HU` | `9.56 HU` | `254.5 HU` | `24.27 dB / 0.810` | `0.3857` | **`0.901` (Real-CT PSD)** | `0.7314 / 0.8209` | `5.85 HU` (-50%) |
| `v5-WM-Bridge` (`K=2` Latent Ensemble) | `239.7M` | `86.5 HU` | `9.61 HU` | `244.3 HU` | `24.56 dB / 0.811` | `0.3989` | `0.897` | `0.6874 / 0.7682` | **`5.45 HU` (-53%)** |
| `v5-FLUX.2-LoRA-3D` (`FLUX.2-klein-4B` + `r=64` LoRA) | `3,972M` | `92.6 HU` | `10.63 HU` | `254.0 HU` | `24.31 dB / 0.768` | `0.4447` | `1.258` | `0.6700 / 0.7329` | `5.54 HU` (-52%) |

![v4 vs v5 vs FLUX.2 Locked Test Benchmark](docs/fig4_v5_flux2_benchmark.png)

*Legacy `128×160×96` `v3` vs. `v4` baseline comparison (`n = 82` old / `n = 9` unseen H&N): `v3` (label-dependent, Brain-window only) `5.99 / 7.37 HU` vs. standalone Full-HU `v4-Lite` (`10.4M` ONNX) `6.00 / 4.44 HU` and `v4-FullHU` (`28.6M`) `5.98 / 4.45 HU`.*

---

## Single-GPU CUDA Inference Profiles (`bf16` + `channels_last_3d` + `fused_ops=True`)

Measured steady-state at `160×192×128` input resolution with [pigment_cuda_runtime.py](pigment_cuda_runtime.py) + [csrc/pigment_fused_ops.cu](csrc/pigment_fused_ops.cu). Full tables & kernel parity in [docs/RUNTIME_PROFILES.md](docs/RUNTIME_PROFILES.md).

| Model | GPU | Mode | Optimal Batch | Latency | Throughput | Peak VRAM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`PIGMENT-101` 1.11B** | NVIDIA B200 (SM100) | Mirror-TTA | `2` | **830.1 ms/scan** | **4,337 scans/hr** | 24.3 GB |
| **`PIGMENT-101` 1.11B** | NVIDIA B200 (SM100) | Single-View | `2` | **425.1 ms/scan** | **8,469 scans/hr** | 22.7 GB |
| **`PIGMENT-101` 1.11B** | NVIDIA RTX PRO 6000 (SM120) | Mirror-TTA | `2` | **1,822.4 ms/scan** | **1,975 scans/hr** | 42.4 GB |
| **`PIGMENT-101` 1.11B** | NVIDIA RTX PRO 6000 (SM120) | Single-View | `2` | **934.0 ms/scan** | **3,854 scans/hr** | 42.4 GB |
| **`PIGMENT-33` 123.5M** | NVIDIA B200 (SM100) | Mirror-TTA | `8` | **177.3 ms/scan** | **20,305 scans/hr** | 34.0 GB |
| **`PIGMENT-33` 123.5M** | NVIDIA RTX PRO 6000 (SM120) | Mirror-TTA | `4` | **339.0 ms/scan** | **10,619 scans/hr** | 22.8 GB |

**Fused CUDA Kernel Parity vs FP32 PyTorch:** `build_5ch_max_diff = 0.0`, `tta_argmax_match = 99.99998%–100.0%`, `tta_m1_prob_max_diff = 6.1e-5` (1 FP16 ULP), `sample_master_5ch = 0.14–0.20 ms`, `project_fullres = 0.10–0.13 ms`.

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `pigment_cuda_runtime.py` | Standalone single-scan, batched async, and benchmark CUDA inference engine (`nibabel` or pure-NumPy NIfTI-1 I/O) |
| `csrc/pigment_fused_ops.cu` | Custom fused CUDA C++ kernels auto-compiled per GPU SM (`ninja` or direct `nvcc`) |
| `mri2ct_infer.py` | Standalone 3D T1w MRI → Full-HU (`-1024..+2048 HU`) Head CT CLI (`v4` ONNX/PyTorch, `v5` sub-mm `0.67 mm`, and `FLUX.2` LoRA) |
| `export_onnx.py` | FP32/FP16 ONNX exporter + ONNXRuntime parity verifier (`FrontierUNet3D` & `M1U3` v4) |
| `build_mma_m1_population_atlas.py` | Split-aware population stats aggregator + 300 DPI PNG/SVG publication figure generator |
| `train/train_mri2ct_v4.py` | `PIGMENT-MRI2CT v4` trainer (Full-HU + PixelPort-101 supervision) & multi-style synthetic CT generator |
| `train/train_mri2ct_v5.py` | Native `0.67 mm` `224×256×160` 3D Residual U-Net + Dual-Scale SN-PatchGAN + 3D Radial FFT trainer |
| `train/flux2_latents.py` | Invertible 3-window Clinical RGB ↔ Full-HU (`flux_rgb_to_hu_v2`) + Black Forest Labs `AutoencoderKLFlux2` cache builder |
| `train/train_mri2ct_v5_flux2_wm.py` | `kart-wm`-inspired `240M` 3D Slice-Sequence World Model DiT + Rectified Flow Bridge on `FLUX.2` latents |
| `train/train_mri2ct_v5_flux2_nonar.py` | Zero-Drift Non-AR 3D-Context `FLUX.2-klein-base-4B` LoRA / Bridge trainer (helper: `train/train_mri2ct_v5_flux2_lora.py`) |
| `train/eval_2x2_benchmark.py` | Zero-leakage `2×2` locked-test evaluator for `PIGMENT-101` (10k bootstrap CIs + Wilcoxon tests) |
| `train/eval_mri2ct_v5_locked_test.py` | Sub-millimeter locked-test evaluator, 3D radial FFT PSD & publication figure generator for `MRI2CT v4 / v5 / FLUX.2` |
| `slurm/` | Anonymized, cluster-agnostic HPC SLURM job templates (`*.sbatch.template`) for all training & batch inference stages |
| `train/train_pigment101_frontier.py` | `PIGMENT-101` full-res 3D U-Net trainer (`resenc_ms`, `muP`, `NorMuon`, Hierarchical Marginal Dice) |
| `train/train_pigment33_v2.py` | `PIGMENT-33 v2` full-res 3D U-Net trainer (`55M`, `123.5M` Flagship, `220M`; 4-cohort + `synth_ct_v5` + exact `101→33` LUT) |
| `train/eval_p33_2x2.py` | Zero-leakage `2×2` locked-test evaluator for the `PIGMENT-33` `v1` vs. `v2` suite |
| `train/train_v10_frontier.py` | Legacy `PIGMENT-33 v1` full-res 3D U-Net trainer |
| `train/distill_frontier_lab.py` | Controlled U-Net distillation engine (Beyer Consistent, Logit-Std, CWD, DKD, Multi-Scale DS, `--freeze-ood-bn`) |
| `train/build_v3_atlas_and_stratified_figs.py` | Dual-model `v3` global 12-cohort population atlas aggregator + pathology & lifespan age/sex figure builder |
| `train/repack_streamable_atlas_v3.py` | HTTP `206` byte-range streamable dual-model `.tar` repacker (`seg101` + `seg33` + MMA trees/routes) |
| `train/optimizers_v10.py` | `Muon3D`, `NorMuon3D`, `SOAP3D`, and exact `muP` parameter groups |
| `train/leakage_guard.py` | Deterministic patient-level split governance (`train` / `val` / `locked_test`) |
| `docs/RUNTIME_PROFILES.md` | Full single-GPU CUDA & Rust CPU profiling tables |

## Quick Start

```bash
pip install -r requirements.txt

# 1. Standalone T1w MRI -> Full-HU Head CT synthesis (ONNX CPU or PyTorch GPU, no labels needed)
python3 mri2ct_infer.py \
  --input subject_T1w.nii.gz --output subject_synth_ct_hu.nii.gz \
  --model onnx/pigment_mri2ct_lite_10.4m.onnx --style 2

# 2. Benchmark active GPU & verify fused CUDA kernel parity for CT parcellation
python3 pigment_cuda_runtime.py --mode bench --ckpt pigment101_1.1B.pt --bench-batches 1,2,4

# 3. High-throughput batched CT segmentation + Rust MMA route batch manifest
python3 pigment_cuda_runtime.py --mode batch \
  --ckpt pigment101_1.1B.pt --inputs /path/to/cts/ --out-dir ./segs \
  --batch 0 --label-scheme atlas \
  --emit-mma-manifest ./mma_manifest.jsonl --route-out-dir ./routes

# 4. Export compact CPU / browser checkpoint to ONNX + verify ONNXRuntime parity
python3 export_onnx.py --ckpt pigment101_cpu14m_f16.pt --out onnx/pigment101_cpu14m.onnx --verify

# 5. Aggregate Rust mma-m1-dist --routes outputs into population CSV, summary JSON & figures
python3 build_mma_m1_population_atlas.py --input-dir ./routes --splits ./splits.json --out-dir ./atlas
```

## Overnight Refinements & v2 Edge Distillation (`PIGMENT-101 v2` Edge, `v5-PhotoClean`, `v5-WM-Refine`)

- **`PIGMENT-101 v2` `9.5M` Browser WASM (`19.0 MB` FP16 `.bin` / `36.4 MB` ONNX, `99.9999%` ORT parity):** Re-distilled from `v2 1.11B` + `synth_ct_v5` + `5,746` real clinical CT/CTA volumes → **`+1.15%`** on unseen `SynthRAD2025` locked test (`0.6606 → 0.6721`, 95% CI `[+0.74%, +1.62%]`, Wilcoxon $p=0.0039$, **`9/9` wins**), higher `M1` on both `v1` (`0.8485`) and `SynthRAD2025` (`0.7972`).
- **`PIGMENT-101 v2` `14M` CPU ONNX (`75.0 MB` ONNX, `99.987%` ORT parity):** **`+1.45%`** on unseen `SynthRAD2025` locked test (`0.6772 → 0.6917`, **`9/9` wins**; within `0.66%` of the `57M` `160³` GPU model on CPU-only).
- **Controlled `57M` `v3` Ablation (`synth_ct_v4` vs. `synth_ct_v5`):** Statistical tie on locked test (`n=142`: `0.7656` vs. `0.7658`, $p=0.97$; unseen `SynthRAD2025` `n=9`: `0.6992` vs. `0.6983`, $p=0.73$), confirming `v2 1.11B` is already saturated on real CT + `v4` synthetic CT diversity.
- **`MRI2CT v5-PhotoClean` (`28.6M`, `0.67 mm`):** New overall quantitative record on the 91-scan locked test (**`Head 72.0 HU`**, **`Brain 7.58 HU`**, `PSNR 25.91 dB`, `SSIM 0.8415`, **`Judge 0.8046 / M1 0.8933`**), eliminating tumor speckle artifacts.
- **`MRI2CT v5-WM-Refine` (`240M` `FLUX.2` 3D World Model, Hann Zero-Drift on `v5-Sharp` Priors):** Slashes Head MAE by **`-3.5 HU`** (`K=1`: `86.0 HU`) / **`-6.7 HU`** (`K=2`: `82.8 HU`) and boosts **`Judge M1` by `+3.11%` (`0.8209 → 0.8520`)** while preserving authentic 3D clinical CT micro-texture and zero coronal/sagittal slice flicker.

- **`PIGMENT-33 v2` Complete Suite (`55M`, `123.5M` Flagship, `220M`, `14M` CPU ONNX, `9.5M` Browser WASM):** Every `v2` tier strictly beats its `v1` baseline across both legacy (`n=142`) and unseen `SynthRAD2025` Head & Neck RT (`n=9`) locked tests: **`v2 123.5M` Flagship** leads all splits (`0.8696` `v1` locked / `0.8018` `Mac32` / **`0.7993`** `SynthRAD2025`), followed by `v2 220M` (`0.8688` / `0.7967`) and `v2 55M` (`0.8687` / `0.7989`). Re-distilled **`v2 14M` CPU ONNX** (from `v2 123.5M` + `synth_ct_v5`, `99.991%` ORT parity) hits `0.8652` `v1` / `0.7984` `SynthRAD2025` (beating `v1 220M` at `16×` fewer parameters), and **`v2 9.5M` Browser WASM** (`19.0 MB`, `99.998%` ORT parity) hits `0.8564` `v1` / `0.7940` `SynthRAD2025`.
- **Dual-Model `v3` Population Atlas (`mkieffer/pigment-mma-m1-atlas`):** Re-segmented across all 12 global cohorts (`11,736` deduplicated CT/CTA scans, `23,164` hemispheres, `113,795` ranked targets, `1,740` high-res CTAs) with BOTH **`PIGMENT-101 v2 1.11B`** (`seg101`, updated MMA trees/routes & 8 publication figures) AND **`PIGMENT-33 v2 123.5M`** (`seg33`), live-verified for HTTP `206` single-scan byte-range streaming.
- **`MRI2CT v5-WM-Refine-v2` (`240M` `FLUX.2` 3D World Model, $\sigma=0.12$ Hann Zero-Drift):** New `FLUX.2` 3D champion on all 91 locked-test scans — **`Head 84.2 HU`** (`K=2`: **`81.3 HU`**, `-8.2 HU` vs. original), **`Brain 8.65 / 8.56 HU`**, **`PSNR 24.69 / 24.98 dB`**, **`SSIM 0.8242 / 0.8267`**, **`HF-FFT 0.3521`**, **`Judge Mac100 = 0.7517` (`+2.03%`) / `M1 = 0.8655` (`+4.46%`)**.

![v5-PhotoClean and v5-WM-Refine 91-Scan Locked-Test Visual Audit](docs/wm_and_photoclean_audit.png)

![v5-WM-Refine-v2 91-Scan Locked-Test Visual Audit](docs/wm_refine_v2_audit.png)
