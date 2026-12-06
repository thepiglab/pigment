# PIGMENT CUDA & Rust Inference Runtime Profiles

Standalone, hardware-portable inference runtimes for whole-brain head CT segmentation (`PIGMENT-101` 1.11B / `pigment-33` 123.5M) and real-time CPU Middle Meningeal Artery (MMA) tracing, Top-K distinct-branch proximity ranking, sub-voxel lumen diameter estimation, and exact Dijkstra endovascular route planning.

## Components

- **Custom Fused CUDA Kernels:** `csrc/pigment_fused_ops.cu` (auto-compiled per GPU SM via `ninja` or direct `nvcc -shared`, with exact PyTorch fallback)
  - `sample_master_5ch_cuda`: exact area-averaged $k_x \times k_y \times k_z$ trilinear resampling from native RAS+ CT HU volumes onto the canonical skull-anchored master grid + 3/5-channel CT physics windows directly in `bf16` / `channels_last_3d` (`NDHWC`).
  - `build_5ch_from_m2_cuda`: fused `[B, 2, X, Y, Z]` → `[B, 3/5, X, Y, Z]` physics builder.
  - `fused_tta_reduce_cuda`: zero-allocation register-resident softmax + optional X-mirror TTA + L↔R class flip directly from `NDHWC`/`NCDHW` logits into `(argmax_u8, m1_probs_f16, ba4_probs_f16)`.
  - `project_fullres_native_cuda`: full native-resolution HU-gated projection (trilinear M1 crowns + nearest whole-brain parcellation) directly back onto raw CT grids up to 100M+ voxels.
- **CUDA Inference Engine:** `pigment_cuda_runtime.py` (`--mode single`, `--mode batch`, `--mode bench`; supports `nibabel` or built-in pure-NumPy NIfTI-1 canonical RAS+ I/O).
- **Rust CPU MMA/M1 Router & Diameter Engine:** `tools/mma/src/routing.rs`, `tools/mma/src/diameter.rs`, `tools/mma/src/distance.rs`, and `mma-m1-dist` CLI (`--routes --top-k K`, `--batch manifest.jsonl`).
- **Population Atlas & Figure Generator:** `build_mma_m1_population_atlas.py`.

---

## Single-GPU CUDA Inference Profiles (`bf16` + `channels_last_3d` + `fused_ops=True`)

All numbers below are single-GPU steady-state forward + fused post-processing measurements at `160×192×128` input resolution.

### 1. `PIGMENT-101` 1.11B (`1,111.24M` params, `101` classes, `resenc_ms`, `width=4.5x`)

| GPU | Arch / VRAM | Mode | Batch | Latency (ms/scan) | Throughput (scans/min) | Throughput (scans/hr) | Peak VRAM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA B200** | SM100 / 178.4 GB | Mirror-TTA | 1 | 892.7 | 67.2 | **4,033** | 13.19 GB |
| **NVIDIA B200** | SM100 / 178.4 GB | Mirror-TTA | **2** | **830.1** | **72.3** | **4,337** | **24.27 GB** |
| **NVIDIA B200** | SM100 / 178.4 GB | Mirror-TTA | 4 | 887.4 | 67.6 | 4,057 | 54.87 GB |
| **NVIDIA B200** | SM100 / 178.4 GB | Single-View | 1 | 457.0 | 131.3 | 7,878 | 12.41 GB |
| **NVIDIA B200** | SM100 / 178.4 GB | Single-View | **2** | **425.1** | **141.1** | **8,469** | **22.72 GB** |
| **NVIDIA RTX PRO 6000** | SM120 / 95.0 GB | Mirror-TTA | 1 | 1,909.4 | 31.4 | 1,885 | 26.48 GB |
| **NVIDIA RTX PRO 6000** | SM120 / 95.0 GB | Mirror-TTA | **2** | **1,822.4** | **32.9** | **1,975** | **42.41 GB** |
| **NVIDIA RTX PRO 6000** | SM120 / 95.0 GB | Mirror-TTA | 4 | 1,898.8 | 31.6 | 1,896 | 63.02 GB |
| **NVIDIA RTX PRO 6000** | SM120 / 95.0 GB | Single-View | 1 | 955.9 | 62.8 | 3,766 | 26.48 GB |
| **NVIDIA RTX PRO 6000** | SM120 / 95.0 GB | Single-View | **2** | **934.0** | **64.2** | **3,854** | **42.41 GB** |

### 2. `pigment-33` 123.5M (`123.50M` params, `33` classes, `resenc_ms`, `width=1.5x`)

| GPU | Arch / VRAM | Mode | Batch | Latency (ms/scan) | Throughput (scans/min) | Throughput (scans/hr) | Peak VRAM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA B200** | SM100 / 178.4 GB | Mirror-TTA | 1 | 314.1 | 191.0 | 11,460 | 5.65 GB |
| **NVIDIA B200** | SM100 / 178.4 GB | Mirror-TTA | 2 | 233.2 | 257.3 | 15,439 | 11.04 GB |
| **NVIDIA B200** | SM100 / 178.4 GB | Mirror-TTA | 4 | 193.1 | 310.7 | 18,640 | 19.94 GB |
| **NVIDIA B200** | SM100 / 178.4 GB | Mirror-TTA | **8** | **177.3** | **338.4** | **20,305** | **34.00 GB** |
| **NVIDIA RTX PRO 6000** | SM120 / 95.0 GB | Mirror-TTA | 1 | 423.0 | 141.8 | 8,510 | 6.59 GB |
| **NVIDIA RTX PRO 6000** | SM120 / 95.0 GB | Mirror-TTA | 2 | 367.4 | 163.3 | 9,798 | 12.92 GB |
| **NVIDIA RTX PRO 6000** | SM120 / 95.0 GB | Mirror-TTA | **4** | **339.0** | **177.0** | **10,619** | **22.76 GB** |

---

## Custom Fused CUDA Kernel Parity & Microbenchmarks

Verified directly against exact FP32 PyTorch reference implementations on both SM100 (B200) and SM120 (RTX PRO 6000):

| Metric | NVIDIA B200 (SM100) | NVIDIA RTX PRO 6000 (SM120) |
| :--- | :---: | :---: |
| `build_5ch_from_m2_cuda` max abs diff | **`0.0`** (exact) | **`0.0`** (exact) |
| `fused_tta_reduce_cuda` argmax exact match (`101` cls) | **`99.99998%`** | **`100.00000%`** |
| `fused_tta_reduce_cuda` M1 prob max abs diff (`fp16`) | **`6.1e-5`** (1 ULP) | **`6.1e-5`** (1 ULP) |
| `fused_tta_reduce_cuda` BA4 prob max abs diff (`fp16`) | **`1.2e-4`** | **`6.1e-5`** |
| `sample_master_5ch_cuda` (`256×256×192`, `k=2×2×2`) | **`0.20 ms`** | **`0.14 ms`** |
| `project_fullres_native_cuda` (`256×256×192`) | **`0.13 ms`** | **`0.10 ms`** |

### Full-Cohort `1.11B` End-to-End CUDA Runtime vs Native PyTorch Parity (`107` Held-Out Validation Scans)

| Validation Metric (`107` Real Head CT/CTA Scans) | Native PyTorch Reference | Fused CUDA Runtime | Difference |
| :--- | :---: | :---: | :---: |
| **`Mac100` Cohort-Balanced Dice (Mirror-TTA)** | **`0.77310`** | **`0.77313`** | **`+0.00003`** |
| **`M1` Full-Crown Dice (Mirror-TTA)** | **`0.85394`** | **`0.85393`** | **`-0.00001`** |
| **Voxel-wise Argmax Match (`15` multi-cohort CTs)** | — | **`99.9539%`** | `mean \|Δp(M1)\| = 1.0e-5` |

### Compact ONNXRuntime Parity (`export_onnx.py --verify`)

| Exported Model | Size | Max Logit Diff | Mean Logit Diff | Argmax Exact Match |
| :--- | :---: | :---: | :---: | :---: |
| `pigment101_14m_cpu.onnx` (`13.7M`, `101` cls, FP16→FP32) | `75 MB` | `1.51` | `6.2e-2` | **`99.9494%`** |
| `pigment101_browser_9.5m.onnx` (`9.5M`, `101` cls) | `37 MB` | `7.1e-3` | `8.1e-5` | **`99.9997%`** |
| `pigment33_browser_9.5m.onnx` (`9.5M`, `33` cls) | `37 MB` | `2.9e-3` | `6.2e-5` | **`99.9995%`** |

---

## End-to-End Pipeline & Rust CPU Runtime Profile (`0.40 mm` Ultra-Thin CTAs)

Tested end-to-end on 8 native `0.40 mm` head CTAs (`~105M` voxels per scan, 16 hemispheres, 80 ranked targets):

1. **End-to-End GPU Batch (`1.11B` Mirror-TTA + gzip NIfTI load + skull box + GPU master resample + full-res `105M`-voxel projection + gzip NIfTI write):**
   - `8/8` succeeded (`0` failures) in **`30.8 s`** total wallclock on a single B200 (`bs=2`, including initial cuDNN warmup).
2. **Rust CPU `mma-m1-dist --batch --routes --top-k 5` (gzip load + live bilateral MMA tracing from foramen spinosum + single-pass parallel `∂M1` BVH + Top-5 distinct-branch ranking + cached-trunk 5-station anisotropic-PSF sub-voxel lumen diameter at every ranked target + exact single-source Dijkstra catheter routes + JSON export):**
   - **Ultra-thin `0.40 mm` CTA batch (`8` scans, `12` threads):** **`5.23 s`** total (**`1.53 scans/s` ≈ `5,500 scans/hr`**; `0.74 s` live MMA trace + `226.8 ms` fused distance/Top-5/10× diameter/10× Dijkstra).
   - **Mixed clinical CT/CTA cohort (`3,177` scans, `10`-thread workers):** **`5.3–6.3 scans/s`** per worker (**`19,000–22,600 scans/hr`** on 10 CPU cores).

---

## Quick Usage

```bash
# 1. Benchmark active GPU & verify fused CUDA op parity
python3 pigment_cuda_runtime.py --mode bench --ckpt <model.pt> --bench-batches 1,2,4

# 2. High-throughput batched CT segmentation + Rust batch manifest export
python3 pigment_cuda_runtime.py --mode batch \
  --ckpt <model.pt> --inputs /path/to/scans/ --out-dir ./segs \
  --batch 0 --label-scheme atlas \
  --emit-mma-manifest ./mma_manifest.jsonl --route-out-dir ./routes

# 3. Parallel Rust CPU MMA tracing + Top-5 branch ranking + per-target diameters + Dijkstra routes
mma-m1-dist --batch ./mma_manifest.jsonl --routes --top-k 5 --max-dist-mm 25.0 --min-sep-mm 4.0 --threads 16

# 4. Population statistics CSV/JSON + 3 publication figures (distributions, lateral heatmaps, routes)
python3 build_mma_m1_population_atlas.py \
  --input-dir ./routes --splits ./splits.json --out-dir ./atlas_figures
```
