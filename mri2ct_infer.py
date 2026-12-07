#!/usr/bin/env python3
"""Standalone 3D T1w MRI -> Full-HU Head CT Inference (`pigment-mri2ct` v4, v5 & FLUX.2).

Supports four inference backends on any 3D T1w Brain MRI `.nii` / `.nii.gz` (label-free):
  1. `v4-onnx`       — Standalone 10.4M ONNXRuntime (CPU or CUDA, zero PyTorch required)
  2. `v4-pt`         — Standalone 28.6M Full-HU PyTorch 3D U-Net (`128x160x96`)
  3. `v5-photosharp` — Sub-millimeter (`224x256x160`, ~0.67mm) 29M Coarse-to-Fine 3D Residual U-Net
                       (takes frozen v4-FullHU prior + 16-bit T1w high-pass edges, ~0.35s GPU)
  4. `v5-flux2-lora` — Photorealistic Black Forest Labs `FLUX.2-klein-base-4B` (Apache 2.0) +
                       Zero-Drift Non-AR 3D-Context r=64 LoRA (`186 MB` adapter) + pinprick-free
                       3-window `flux_rgb_to_hu_v2` Full-HU decoder (`-1024..+2048 HU`)

Scanner styles:
  0 = Soft-tissue brain kernel (Sun Yat-sen CT-BRAIN)
  1 = Sharp bone kernel (Sun Yat-sen CT-BONE)
  2 = Brain radiotherapy CT (SynthRAD2023)
  3 = Head & neck radiotherapy CT (SynthRAD2025)
"""
import argparse
import math
import os
import time
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

LOW_SHAPE = (128, 160, 96)
HI_SHAPE = (224, 256, 160)
HU_MIN, HU_MAX = -1024.0, 2048.0

STYLE_NAMES = {
    0: "Brain Soft-Tissue Kernel",
    1: "Sharp Bone Kernel",
    2: "Brain RT CT",
    3: "Head & Neck RT CT",
}


def preprocess_t1_nifti(nifti_path, target_shape=LOW_SHAPE):
    """Load any T1w MRI NIfTI, canonicalize to RAS+, crop tight head bbox, and resample."""
    img = nib.as_closest_canonical(nib.load(nifti_path))
    arr = np.asarray(img.dataobj, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[..., 0]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    bg_thr = float(np.percentile(arr, 15)) + 1e-4 * float(arr.max() - arr.min())
    fg = arr > bg_thr
    if fg.sum() > 1000:
        coords = np.argwhere(fg)
        lo = np.maximum(0, coords.min(axis=0) - 4)
        hi = np.minimum(np.array(arr.shape), coords.max(axis=0) + 5)
    else:
        lo = np.zeros(3, dtype=int)
        hi = np.array(arr.shape, dtype=int)

    crop = arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    pos = crop[crop > bg_thr]
    if pos.size > 100:
        p1, p99 = float(np.percentile(pos, 1.0)), float(np.percentile(pos, 99.2))
    else:
        p1, p99 = float(crop.min()), float(crop.max())
    norm = np.clip((crop - p1) / max(p99 - p1, 1e-5), 0.0, 1.0).astype(np.float32)

    def resample_to(sh):
        out = ndi.zoom(norm, [sh[i] / max(1, norm.shape[i]) for i in range(3)], order=1).astype(np.float32)
        if tuple(out.shape) != tuple(sh):
            tmp = np.zeros(sh, dtype=np.float32)
            s0, s1, s2 = [min(out.shape[i], sh[i]) for i in range(3)]
            tmp[:s0, :s1, :s2] = out[:s0, :s1, :s2]
            out = tmp
        return out

    t1_target = resample_to(target_shape)
    t1_low = t1_target if tuple(target_shape) == LOW_SHAPE else resample_to(LOW_SHAPE)
    meta = {
        "orig_shape": arr.shape,
        "affine": img.affine.copy(),
        "lo": lo,
        "hi": hi,
        "crop_shape": crop.shape,
    }
    return t1_target[None, None], t1_low[None, None], meta


def project_hu_to_native(hu_vol, meta):
    """Resample synthesized Full-HU volume back onto the input MRI's exact native grid."""
    crop_shape = meta["crop_shape"]
    zooms = [crop_shape[i] / hu_vol.shape[i] for i in range(3)]
    hu_crop = ndi.zoom(hu_vol.astype(np.float32), zooms, order=1)
    if tuple(hu_crop.shape) != tuple(crop_shape):
        tmp = np.full(crop_shape, HU_MIN, dtype=np.float32)
        s0, s1, s2 = [min(hu_crop.shape[i], crop_shape[i]) for i in range(3)]
        tmp[:s0, :s1, :s2] = hu_crop[:s0, :s1, :s2]
        hu_crop = tmp
    full = np.full(meta["orig_shape"], HU_MIN, dtype=np.float32)
    lo, hi = meta["lo"], meta["hi"]
    full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = hu_crop
    return np.clip(np.rint(full), HU_MIN, HU_MAX).astype(np.int16)


def infer_v4_onnx(onnx_path, t1_low, style_id):
    import onnxruntime as ort
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(onnx_path, providers=providers)
    ct_hu, _ = sess.run(None, {
        "t1_mri": t1_low.astype(np.float32),
        "style_id": np.array([int(style_id)], dtype=np.int64),
    })
    return ct_hu[0, 0]


def infer_v4_pt(ckpt_path, t1_low, style_id, dev):
    import torch
    from train.train_mri2ct_v4 import MRI2CTv4Net3D, blend_full_hu
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    net = MRI2CTv4Net3D(
        c=tuple(ck["channels"]),
        use_tissue=bool(ck.get("use_tissue", False)),
        n_styles=int(ck.get("n_styles", 4)),
    ).to(dev)
    net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    net.eval()
    with torch.no_grad():
        t1_t = torch.from_numpy(t1_low).to(dev)
        st_t = torch.tensor([int(style_id)], device=dev, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            hu_norm, m_win = net(t1_t, st_t, None)
        return blend_full_hu(hu_norm.float(), m_win.float())[0, 0].cpu().numpy()


def infer_v5_hires(v5_ckpt, prior_hu_128, t1_hi, style_id, dev, seed=42):
    import torch
    import torch.nn.functional as F
    from train.train_mri2ct_v5 import MRI2CTv5HiResNet3D, predict_full_hires
    ck = torch.load(v5_ckpt, map_location=dev, weights_only=False)
    use_noise = bool(ck.get("use_noise", True))
    net = MRI2CTv5HiResNet3D(c=tuple(ck["channels"]), use_noise=use_noise).to(dev)
    net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    net.eval()
    with torch.no_grad():
        t1_t = torch.from_numpy(t1_hi).to(dev)
        pr_128 = torch.from_numpy(prior_hu_128.astype(np.float32))[None, None].to(dev)
        pr_hi = F.interpolate(pr_128, size=HI_SHAPE, mode="trilinear", align_corners=False)
        hu_hi = predict_full_hires(net, t1_t, pr_hi, style_id, dev, noise_scale=1.0 if use_noise else 0.0, seed=seed)
        return hu_hi[0, 0].cpu().numpy()


def infer_v5_flux2_lora(lora_ckpt, prompts_pt, flux2_repo, prior_hu_128, t1_hi, style_id, dev, steps=14, seed=42):
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
    from train.flux2_latents import (
        decode_flux2_batch,
        encode_flux2_batch,
        flux_rgb_to_hu_v2,
        hu_to_flux_rgb,
        pad_to_256,
        t1_to_trislice_rgb,
        unpad_from_256,
    )
    from train.train_mri2ct_v5_flux2_lora import build_flux2_ids, inject_flux2_lora
    from train.train_mri2ct_v5_flux2_nonar import predict_volume_flux2_nonar

    vae = AutoencoderKLFlux2.from_pretrained(flux2_repo, subfolder="vae", torch_dtype=torch.bfloat16).to(dev).eval()
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(dev, vae.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(dev, vae.dtype)

    with torch.no_grad():
        t1_3d = torch.from_numpy(t1_hi[0, 0]).to(dev)
        pr_128 = torch.from_numpy(prior_hu_128.astype(np.float32))[None, None].to(dev)
        pr_3d = F.interpolate(pr_128, size=HI_SHAPE, mode="trilinear", align_corners=False)[0, 0]

        t1_rgb = pad_to_256(t1_to_trislice_rgb(t1_3d))
        pr_rgb = pad_to_256(hu_to_flux_rgb(pr_3d))
        t1_lat = encode_flux2_batch(vae, t1_rgb, bn_mean, bn_std, bs=64).cpu().numpy()
        pr_lat = encode_flux2_batch(vae, pr_rgb, bn_mean, bn_std, bs=64).cpu().numpy()

        ck = torch.load(lora_ckpt, map_location="cpu", weights_only=False)
        prompts_doc = torch.load(prompts_pt, map_location="cpu", weights_only=False)
        pe_all = prompts_doc["prompt_embeds"].to(dev, dtype=torch.bfloat16)
        txt_ids = prompts_doc["text_ids"][0].to(dev)
        img_ids = build_flux2_ids(16, 16, device=dev)

        tr = Flux2Transformer2DModel.from_pretrained(flux2_repo, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev)
        inject_flux2_lora(tr, rank=int(ck["rank"]), alpha=float(ck["alpha"]))
        for nm, p in tr.named_parameters():
            if nm in ck["lora_state"]:
                p.copy_(ck["lora_state"][nm].to(p.device, p.dtype))
        tr.eval()

        bsig = float(ck.get("bridge_sigma", 0.0))
        plat = predict_volume_flux2_nonar(
            tr, t1_lat, pr_lat, style_id, pe_all[style_id:style_id + 1],
            img_ids, txt_ids, dev, n_steps=steps, bs_z=32, seed=seed, bridge_sigma=bsig,
        )
        rgb = unpad_from_256(decode_flux2_batch(vae, plat, bn_mean, bn_std, bs=64))
        hu_z = flux_rgb_to_hu_v2(rgb)
        return hu_z[:, 0].permute(1, 2, 0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description="Synthesize Full-HU 3D Head CT from T1w MRI (pigment-mri2ct v4 / v5 / FLUX.2)")
    ap.add_argument("--input", required=True, help="Input T1w MRI NIfTI (.nii or .nii.gz)")
    ap.add_argument("--output", required=True, help="Output synthesized Full-HU CT NIfTI (.nii.gz)")
    ap.add_argument("--model", required=True, help="Primary model (.onnx, v4 .pt, v5 .pt, or FLUX.2 LoRA .pt)")
    ap.add_argument("--prior-model", default=None, help="v4-FullHU (.pt or .onnx) prior model required for v5 / FLUX.2")
    ap.add_argument("--mode", default="auto", choices=("auto", "v4", "v5-hires", "v5-flux2-lora"), help="Inference backend")
    ap.add_argument("--flux2-repo", default="black-forest-labs/FLUX.2-klein-base-4B", help="Base FLUX.2 Hugging Face repo or local dir")
    ap.add_argument("--prompts-pt", default="flux2/style_prompts.pt", help="Precomputed FLUX.2 radiology prompt embeddings")
    ap.add_argument("--steps", type=int, default=14, help="Heun ODE steps for FLUX.2 LoRA")
    ap.add_argument("--style", type=int, default=2, choices=(0, 1, 2, 3), help="CT scanner style (0..3)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", help="PyTorch device (auto, cuda, cpu)")
    a = ap.parse_args()

    t0 = time.time()
    mode = a.mode
    if mode == "auto":
        low_m = a.model.lower()
        if "flux2" in low_m or "lora" in low_m:
            mode = "v5-flux2-lora"
        elif "v5" in low_m or "photosharp" in low_m or "ultrasharp" in low_m or "sharp" in low_m:
            mode = "v5-hires"
        else:
            mode = "v4"

    target_shape = LOW_SHAPE if mode == "v4" else HI_SHAPE
    t1_target, t1_low, meta = preprocess_t1_nifti(a.input, target_shape=target_shape)

    if mode == "v4":
        if a.model.endswith(".onnx"):
            hu_pred = infer_v4_onnx(a.model, t1_low, a.style)
        else:
            import torch
            dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else ("cpu" if a.device == "auto" else a.device))
            hu_pred = infer_v4_pt(a.model, t1_low, a.style, dev)
    else:
        import torch
        dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else ("cpu" if a.device == "auto" else a.device))
        if not a.prior_model:
            raise ValueError("--prior-model (v4-FullHU .pt or v4-Lite .onnx) is required for v5 sub-mm / FLUX.2 inference")
        prior_128 = infer_v4_onnx(a.prior_model, t1_low, a.style) if a.prior_model.endswith(".onnx") else infer_v4_pt(a.prior_model, t1_low, a.style, dev)
        if mode == "v5-hires":
            hu_pred = infer_v5_hires(a.model, prior_128, t1_target, a.style, dev, seed=a.seed)
        else:
            hu_pred = infer_v5_flux2_lora(a.model, a.prompts_pt, a.flux2_repo, prior_128, t1_target, a.style, dev, steps=a.steps, seed=a.seed)

    hu_native = project_hu_to_native(hu_pred, meta)
    out_img = nib.Nifti1Image(hu_native, meta["affine"])
    out_img.header.set_data_dtype(np.int16)
    out_img.header.set_slope_inter(1.0, 0.0)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    nib.save(out_img, a.output)
    print(f"Synthesized Full-HU CT [{mode} | {STYLE_NAMES[a.style]}] -> {a.output} | shape={hu_native.shape} HU=[{hu_native.min()}, {hu_native.max()}] in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
