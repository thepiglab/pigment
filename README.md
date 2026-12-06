# PIGMENT

**Whole-brain head CT parcellation (`101` & `33` structures), SOTA 3D U-Net distillation, fused Blackwell/Hopper CUDA inference, and population MMA-to-M1 endovascular route analysis.**

- **Interactive Browser Viewer (Rust → WASM):** [thepiglab/bucket](https://github.com/thepiglab/bucket) · [Try it live (GitHub Pages)](https://thepiglab.github.io/bucket/) · [Hugging Face Space (`mkieffer/bucket`)](https://huggingface.co/spaces/mkieffer/bucket)
- **Model Weights & Population Atlas (Hugging Face):** [`mkieffer/pigment-101`](https://huggingface.co/mkieffer/pigment-101) · [`mkieffer/pigment-33`](https://huggingface.co/mkieffer/pigment-33) · [`mkieffer/pigment-mma-m1-atlas`](https://huggingface.co/datasets/mkieffer/pigment-mma-m1-atlas)

```
Raw Head CT/CTA (.nii.gz)
   │
   ├─► Skull-Anchored Canonical Box + 5-ch CT Physics (0.14–0.20 ms GPU fused kernel)
   │      └─► FrontierUNet3D (57M → 1.11B)  ──or──  Distilled 14M CPU / 18.5 MB WASM
   │             └─► Fused Register-Resident Softmax + Mirror-TTA (0 GB prob overhead)
   │                    └─► Full-Res Native HU-Gated Projection (0.10–0.13 ms GPU)
   │
   └─► Rust MMA Tree Tracer + Top-K Branch Ranker + 2D PSF Lumen Ø + Dijkstra Routes
          └─► Population Atlas CSV + Distribution / Lateral-Head Heatmap / Route Figures
```

## Model Families

| Family | Classes | Key Structures | Variants | Target Deployment |
| :--- | :---: | :--- | :--- | :--- |
| **`PIGMENT-101`** | **101** | BA4 (`M1_post`), `M1_ant`, S1, all 4 ventricles, all 16 subcortical nuclei, brainstem, cerebellum WM/cortex, all 64 Desikan-Killiany cortical gyri | `1.11B`, `500M`, `229M`, `57M`, `14M` CPU (`27 MB`), Browser WASM (`18.5 MB`) | GPU servers, CPU workstations, WebAssembly browsers |
| **`pigment-33`** | **33** | BA4 (`M1_post`), `M1_ant`, S1, Broca, Wernicke, SMA, Insula, Deep GM, Ventricles, WM, Brainstem/Cerebellum | `123.5M`, Browser WASM (`19.0 MB`) | High-throughput M1/eloquent cortex & browser viewer |

## Single-GPU CUDA Inference Profiles (`bf16` + `channels_last_3d` + `fused_ops=True`)

Measured steady-state at `160×192×128` input resolution with [pigment_cuda_runtime.py](pigment_cuda_runtime.py) + [csrc/pigment_fused_ops.cu](csrc/pigment_fused_ops.cu). Full tables & kernel parity in [docs/RUNTIME_PROFILES.md](docs/RUNTIME_PROFILES.md).

| Model | GPU | Mode | Optimal Batch | Latency | Throughput | Peak VRAM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`PIGMENT-101` 1.11B** | NVIDIA B200 (SM100) | Mirror-TTA | `2` | **830.1 ms/scan** | **4,337 scans/hr** | 24.3 GB |
| **`PIGMENT-101` 1.11B** | NVIDIA B200 (SM100) | Single-View | `2` | **425.1 ms/scan** | **8,469 scans/hr** | 22.7 GB |
| **`PIGMENT-101` 1.11B** | NVIDIA RTX PRO 6000 (SM120) | Mirror-TTA | `2` | **1,822.4 ms/scan** | **1,975 scans/hr** | 42.4 GB |
| **`PIGMENT-101` 1.11B** | NVIDIA RTX PRO 6000 (SM120) | Single-View | `2` | **934.0 ms/scan** | **3,854 scans/hr** | 42.4 GB |
| **`pigment-33` 123.5M** | NVIDIA B200 (SM100) | Mirror-TTA | `8` | **177.3 ms/scan** | **20,305 scans/hr** | 34.0 GB |
| **`pigment-33` 123.5M** | NVIDIA RTX PRO 6000 (SM120) | Mirror-TTA | `4` | **339.0 ms/scan** | **10,619 scans/hr** | 22.8 GB |

**Fused CUDA Kernel Parity vs FP32 PyTorch:** `build_5ch_max_diff = 0.0`, `tta_argmax_match = 99.99998%–100.0%`, `tta_m1_prob_max_diff = 6.1e-5` (1 FP16 ULP), `sample_master_5ch = 0.14–0.20 ms`, `project_fullres = 0.10–0.13 ms`.

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `pigment_cuda_runtime.py` | Standalone single-scan, batched async, and benchmark CUDA inference engine (`nibabel` or zero-dep pure-NumPy NIfTI-1 I/O) |
| `csrc/pigment_fused_ops.cu` | Custom fused CUDA C++ kernels auto-compiled per GPU SM (`ninja` or direct `nvcc`) |
| `export_onnx.py` | FP32/FP16 ONNX exporter + ONNXRuntime parity verifier (`FrontierUNet3D` & `M1U3` v4) |
| `build_mma_m1_population_atlas.py` | Split-aware population stats aggregator + 300 DPI PNG/SVG publication figure generator |
| `train/train_pigment101_frontier.py` | `PIGMENT-101` full-res 3D U-Net trainer (`resenc_ms`, `muP`, `NorMuon`, Hierarchical Marginal Dice) |
| `train/train_v10_frontier.py` | `pigment-33` full-res 3D U-Net trainer |
| `train/distill_frontier_lab.py` | Controlled U-Net distillation engine (Beyer Consistent, Logit-Std, CWD, DKD, Multi-Scale DS, `--freeze-ood-bn`) |
| `train/optimizers_v10.py` | `Muon3D`, `NorMuon3D`, `SOAP3D`, and exact `muP` parameter groups |
| `train/leakage_guard.py` | Deterministic patient-level split governance (`train` / `val` / `locked_test`) |
| `docs/RUNTIME_PROFILES.md` | Full single-GPU CUDA & Rust CPU profiling tables |

## Quick Start

```bash
pip install -r requirements.txt

# 1. Benchmark active GPU & verify fused CUDA kernel parity
python3 pigment_cuda_runtime.py --mode bench --ckpt pigment101_1.1B.pt --bench-batches 1,2,4

# 2. High-throughput batched CT segmentation + Rust MMA route batch manifest
python3 pigment_cuda_runtime.py --mode batch \
  --ckpt pigment101_1.1B.pt --inputs /path/to/cts/ --out-dir ./segs \
  --batch 0 --label-scheme atlas \
  --emit-mma-manifest ./mma_manifest.jsonl --route-out-dir ./routes

# 3. Export compact CPU / browser checkpoint to ONNX + verify ONNXRuntime parity
python3 export_onnx.py --ckpt pigment101_cpu14m_f16.pt --out onnx/pigment101_cpu14m.onnx --verify

# 4. Aggregate Rust mma-m1-dist --routes outputs into population CSV, summary JSON & figures
python3 build_mma_m1_population_atlas.py --input-dir ./routes --splits ./splits.json --out-dir ./atlas
```
