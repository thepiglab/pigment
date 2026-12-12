# PIGMENT

Code that trains and runs three kinds of network on head scans, and the pipeline that ran them
over 11,736 public scans.

![The labelled brain turning, then single structures picked out from the legend](docs/brain.webp)

| | does | weights and scores | try it |
|---|---|---|---|
| **PIGMENT-101** | labels 100 brain structures on a head CT | [model card](https://huggingface.co/mkieffer/pigment-101) | [in the browser](https://thepiglab.github.io/bucket/) |
| **PIGMENT-33** | labels the motor cortex and 15 more structures | [model card](https://huggingface.co/mkieffer/pigment-33) | [in the browser](https://thepiglab.github.io/bucket/) |
| **PIGMENT-MRI2CT** | turns a T1 brain MRI into a head CT | [model card](https://huggingface.co/mkieffer/pigment-mri2ct) | |
| **artery atlas** | how close the middle meningeal artery comes to the motor cortex, on 11,736 scans | [dataset card](https://huggingface.co/datasets/mkieffer/pigment-mma-m1-atlas) | |

Everything in one place: [PIGMENT collection](https://huggingface.co/collections/mkieffer/pigment-head-ct-parcellation-and-mma-m1-atlas-6b15cecfb7a2319cda537779).
The browser viewer and the artery tracer are in [thepiglab/bucket](https://github.com/thepiglab/bucket).

## How the labels are made

CT does not show the brain's folds well enough to label them by hand. So the labels come from
MRI: a patient with both scans has the MRI labelled automatically, and the labels are moved
onto the CT. The networks then learn from the CT alone.

```mermaid
flowchart LR
    MRI["patient's MRI"] --> SS["FreeSurfer SynthSeg labels it"]
    SS --> MOVE["labels moved onto the same patient's CT"]
    CT["patient's CT"] --> MOVE
    MOVE --> TRAIN["train: CT in, labels out"]
    MORE["MRI-only patients"] --> M2C["MRI2CT makes a CT for each"] --> TRAIN
    REAL["unlabelled clinical CTs"] --> BIG["largest network labels them"] --> TRAIN
    TRAIN --> SMALL["distil into CPU and browser sizes"]
```

Test scans are real CTs from patients kept out of every training step
(`train/leakage_guard.py`).

## Scores

```text
Dice, mean of 100 structures, 142 held-out scans (bar: 0 to 1)

 1.11 B  GPU      ██████████████████████████████▋           0.769
  220 M  GPU      ██████████████████████████████▋           0.766
   57 M  GPU      ██████████████████████████████▋           0.766
 13.8 M  CPU      ██████████████████████████████▎           0.756
  9.5 M  browser  ████████████████████████████▋             0.718
```

```text
Dice, motor cortex, 142 held-out scans (bar: 0 to 1)

  124 M  GPU      ██████████████████████████████████▊       0.870
  220 M  GPU      ██████████████████████████████████▊       0.869
   55 M  GPU      ██████████████████████████████████▋       0.869
 13.7 M  CPU      ██████████████████████████████████▌       0.865
  9.5 M  browser  ██████████████████████████████████▎       0.856
```

![Slices of an MRI, the CT made from it, and the patient's real CT](docs/mri2ct_brain.webp)

```text
Mean error inside the brain, HU, 91 held-out scans (lower is better; bar: 0 to 12)

v5-PhotoClean      █████████████████████████▎                7.6
v5-Sharp           █████████████████████████▌                7.7
v5-PhotoSharp      ███████████████████████████▎              8.2
v5-WM-Refine-v2    ████████████████████████████▊             8.7
v5-FLUX.2-LoRA-3D  ███████████████████████████████████▍      10.6
v4-FullHU          ███████████████████████████████▎          9.4
```

The reference labels are automatic (made from each patient's MRI), not drawn by an expert.
The model cards have the per-structure numbers and what changed between versions;
[docs/LINEAGE.md](docs/LINEAGE.md) records which data trained which model.

## Run it

```bash
pip install -r requirements.txt

# label head CTs (weights: huggingface.co/mkieffer/pigment-101 or pigment-33)
python3 pigment_cuda_runtime.py --mode batch \
  --ckpt pytorch/pigment101_57M_v2_bf16.pt --inputs /path/to/head_cts/ --out-dir ./segs

# MRI to CT (weights: huggingface.co/mkieffer/pigment-mri2ct)
python3 mri2ct_infer.py --input subject_T1w.nii.gz --output synth_ct.nii.gz \
  --prior-model pytorch/pigment_mri2ct_fullhu_28.6m.pt \
  --model pytorch/pigment_mri2ct_v5_photoclean_29m_bf16.pt --style 2

# check a GPU's speed and that the fused kernels match PyTorch
python3 pigment_cuda_runtime.py --mode bench --ckpt pytorch/pigment101_57M_v2_bf16.pt

# export a small model to ONNX and check it against PyTorch
python3 export_onnx.py --ckpt pytorch/pigment101_v2_cpu_14m_f16.pt --out pigment101_cpu.onnx --verify
```

Speed on one GPU, 160 × 192 × 128 input (full tables: [docs/RUNTIME_PROFILES.md](docs/RUNTIME_PROFILES.md)):

| model | GPU | mode | batch | time per scan | scans per hour | memory |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| PIGMENT-101 1.11B | NVIDIA B200 (SM100) | scan + mirror image | 2 | 830.1 ms | 4,337 | 24.3 GB |
| PIGMENT-101 1.11B | NVIDIA B200 (SM100) | one pass | 2 | 425.1 ms | 8,469 | 22.7 GB |
| PIGMENT-101 1.11B | NVIDIA RTX PRO 6000 (SM120) | scan + mirror image | 2 | 1,822.4 ms | 1,975 | 42.4 GB |
| PIGMENT-101 1.11B | NVIDIA RTX PRO 6000 (SM120) | one pass | 2 | 934.0 ms | 3,854 | 42.4 GB |
| PIGMENT-33 123.5M | NVIDIA B200 (SM100) | scan + mirror image | 8 | 177.3 ms | 20,305 | 34.0 GB |
| PIGMENT-33 123.5M | NVIDIA RTX PRO 6000 (SM120) | scan + mirror image | 4 | 339.0 ms | 10,619 | 22.8 GB |

## Train it

| step | what | script |
|---|---|---|
| 0 | labels from MRI, and the patient-level train / validation / test split | `train/prepare_ham101_dataset.py`, `train/leakage_guard.py` |
| 1 | MRI → CT, coarse | `train/train_mri2ct_v4.py` |
| 1b | MRI → CT, 0.67 mm | `train/train_mri2ct_v5.py`, `train/train_mri2ct_v5_flux2_wm.py`, `train/train_mri2ct_v5_flux2_nonar.py` |
| 2 | synthetic CTs from MRI-only patients | `train/synthesize_synth_ct_v5.py` |
| 3 | the labelling networks | `train/train_pigment101_frontier.py`, `train/train_pigment33_v2.py` |
| 4 | label unlabelled clinical CTs with the largest network, train on them too | `pigment_cuda_runtime.py --mode batch` |
| 5 | distil into the CPU and browser sizes | `train/distill_frontier_lab.py`, `export_onnx.py` |
| 6 | score on the held-out scans | `train/eval_2x2_benchmark.py`, `train/eval_p33_2x2.py`, `train/eval_mri2ct_v5_locked_test.py` |
| 7 | the atlas: trace the artery on every scan, gather the numbers, draw the figures | `build_mma_m1_population_atlas.py`, `train/build_v3_atlas_and_stratified_figs.py`, `train/repack_streamable_atlas_v3.py` |

![The inside of the skull, then the artery traced and the motor cortex found](docs/mma.webp)

Job templates for a Slurm cluster are in `slurm/`.

## Files

<details>
<summary>What each file is for</summary>

| path | what |
|---|---|
| `pigment_cuda_runtime.py` | labels scans on a GPU: one scan, a folder, or a speed test |
| `csrc/pigment_fused_ops.cu` | the fused GPU kernels it compiles on first run |
| `mri2ct_infer.py` | MRI in, CT out |
| `export_onnx.py` | writes the ONNX files and checks them against PyTorch |
| `build_mma_m1_population_atlas.py` | gathers the artery measurements and draws the atlas figures |
| `train/` | every data-prep, training, distilling, and scoring script in the table above, plus `optimizers_v10.py` and `flux2_latents.py` |
| `classical/` | classical registration / MALF / template M1 segmentation baseline and Rust template exporter |
| `web_mri2ct/` | zero-server client-side WebGPU/WASM MRI → CT browser frontend (`index.html`, `app.js`, `style.css`, sample packer) |
| `benchmarks/` | locked-test `2×2` evaluation JSONs, `v3` atlas summaries, and single-GPU CUDA runtime profiles |
| `slurm/` | job templates, with no cluster names in them |
| `docs/LINEAGE.md` | which data trained which model |
| `docs/RUNTIME_PROFILES.md` | speed on each GPU and CPU tested |

</details>
