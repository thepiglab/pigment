# Anonymized HPC SLURM Job Templates

Generic, cluster-agnostic SLURM submission templates for running the full PIGMENT training, synthesis, and inference pipelines on any GPU-enabled HPC system.

## Usage

1. Copy the desired `.sbatch.template` file to a local `.sbatch` file (note: `*.sbatch` is gitignored so your site-specific credentials and paths stay out of version control).
2. Replace every `<PLACEHOLDER>` (`<ACCOUNT>`, `<PARTITION>`, `<QOS>`, `<NUM_GPUS>`, `<CPUS_PER_TASK>`, `<MEM>`, `<TIME>`, `<PYTHON_BIN>`, `<WORK_DIR>`, `<DATA_DIR>`, `<OUT_DIR>`) with values appropriate for your cluster.
3. Submit with `sbatch your_job.sbatch`.

| Template | Stage |
| :--- | :--- |
| `train_pigment101.sbatch.template` | Multi-GPU DDP training for `PIGMENT-101` (`57M`–`1.11B`) via `torchrun` |
| `train_pigment33_v2.sbatch.template` | Full-resolution `PIGMENT-33 v2` (`55M`, `123.5M` flagship, `220M`) training |
| `distill_edge_models.sbatch.template` | Edge distillation for `9.5M` Browser WASM and `14M` CPU ONNX tiers (`PIGMENT-101` & `PIGMENT-33`) |
| `train_mri2ct_v4.sbatch.template` | Standalone `PIGMENT-MRI2CT v4` (`128×160×96`) Full-HU 3D U-Net training |
| `train_mri2ct_v5.sbatch.template` | Sub-millimeter (`0.67 mm`) `PIGMENT-MRI2CT v5` 3D U-Net + Dual-Scale SN-PatchGAN |
| `train_mri2ct_v5_browser.sbatch.template` | Single-pass `10.4M` `PIGMENT-MRI2CT v5-Browser` WebGPU/WASM ONNX training & export |
| `train_mri2ct_flux2_wm.sbatch.template` | `kart-wm`-inspired 3D Slice-Sequence World Model DiT on `FLUX.2` latents |
| `train_mri2ct_flux2_lora.sbatch.template` | Zero-Drift Non-AR 3D-Context `FLUX.2-klein-base-4B` LoRA fine-tuning |
| `batch_infer_atlas.sbatch.template` | High-throughput batched CUDA CT parcellation + MMA route manifest export |
| `repack_atlas_v3.sbatch.template` | CPU-only dual-model `v3` atlas figure aggregation & HTTP-Range `.tar` staging |
