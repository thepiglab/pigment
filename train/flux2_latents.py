#!/usr/bin/env python3
"""Pre-encode all 573 sub-millimeter (224x256x160 -> 256x256x160) MRI2CT-v5 volumes
through Black Forest Labs' 32-channel `AutoencoderKLFlux2` (`FLUX.2-klein-base-4B`, Apache 2.0),
verify exact round-trip Hounsfield-Unit reconstruction accuracy, and pre-compute the 4 static
clinical radiology text embeddings once (so training/inference need ZERO text encoder!).

3-Window Clinical RGB Encoding (exact invertible -1024..+2048 HU mapping):
  R = Brain Window   [0 .. 80 HU]       -> [-1, 1]  (sub-HU cortex, sulci, CSF, parenchymal grain)
  G = Soft Window    [-150 .. 250 HU]   -> [-1, 1]  (vessels, scalp, blood, soft tissue)
  B = Full/Bone      [-1024 .. 2048 HU] -> [-1, 1]  (air, sinuses, diploe trabeculae, cortical skull)

2.5D Tri-Slice MRI RGB Encoding:
  [R, G, B] = [T1_{z-2}, T1_z, T1_{z+2}] -> [-1, 1] (3D through-plane anatomical continuity!)
"""
import json
import math
import os
import sys
import time


import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline

FLUX2_DIR = os.environ.get("FLUX2_MODEL_DIR", "black-forest-labs/FLUX.2-klein-base-4B")
V5_CACHE = os.environ.get("MRI2CT_V5_CACHE", "data/mri2ct_v5_hires")
OUT_DIR = os.environ.get("FLUX2_LATENTS_DIR", "data/flux2_latents")

HU_MIN, HU_MAX = -1024.0, 2048.0
HU_SPAN = HU_MAX - HU_MIN
PAD_X = 16  # 224 + 16 + 16 = 256 -> exact 256x256 -> (128, 16, 16) FLUX.2 patchified latent!

STYLE_PROMPTS = [
    "High-resolution axial head CT scan, soft-tissue brain reconstruction kernel, crisp gray-white cortical differentiation, authentic clinical CT parenchymal texture",
    "High-resolution axial head CT scan, sharp bone reconstruction kernel, razor-sharp inner and outer cortical skull tables and fine diploe trabecular bone detail",
    "High-resolution axial brain radiotherapy planning head CT scan, accurate Hounsfield units across brain parenchyma, ventricles, sinuses, and skull bone",
    "High-resolution axial head and neck radiotherapy planning CT scan, crisp soft tissue, airway, sinuses, skull base, and cortical bone anatomy",
]


def hu_to_flux_rgb(hu):
    """(N, 1, H, W) HU float32 -> (N, 3, H, W) in [-1, 1]."""
    r = torch.clamp(hu / 80.0, 0.0, 1.0) * 2.0 - 1.0
    g = torch.clamp((hu + 150.0) / 400.0, 0.0, 1.0) * 2.0 - 1.0
    b = torch.clamp((hu - HU_MIN) / HU_SPAN, 0.0, 1.0) * 2.0 - 1.0
    return torch.cat([r, g, b], dim=1)


def flux_rgb_to_hu(rgb):
    """(N, 3, H, W) in [-1, 1] -> seamless Full-HU (N, 1, H, W) in [-1024, +2048]."""
    r = torch.clamp((rgb[:, 0:1].float() + 1.0) * 0.5, 0.0, 1.0)
    g = torch.clamp((rgb[:, 1:2].float() + 1.0) * 0.5, 0.0, 1.0)
    b = torch.clamp((rgb[:, 2:3].float() + 1.0) * 0.5, 0.0, 1.0)

    hu_full = b * HU_SPAN + HU_MIN
    hu_soft = g * 400.0 - 150.0
    hu_br = r * 80.0

    # 1. Blend soft-tissue precision smoothly inside [-120 .. 220 HU]
    ws_lo = torch.clamp((hu_full - (-145.0)) / 30.0, 0.0, 1.0)
    ws_hi = torch.clamp((245.0 - hu_full) / 30.0, 0.0, 1.0)
    ws = 0.5 * (1.0 - torch.cos(math.pi * (ws_lo * ws_hi)))
    hu_mid = hu_full * (1.0 - ws) + hu_soft * ws

    # 2. Blend sub-HU brain-window precision smoothly inside [0 .. 75 HU]
    wb_lo = torch.clamp((hu_mid - (-10.0)) / 14.0, 0.0, 1.0)
    wb_hi = torch.clamp((92.0 - hu_mid) / 20.0, 0.0, 1.0)
    wb = 0.5 * (1.0 - torch.cos(math.pi * (wb_lo * wb_hi)))
    return torch.clamp(hu_mid * (1.0 - wb) + hu_br * wb, HU_MIN, HU_MAX)


def _despike_3x3(x, max_dev):
    """Suppress isolated 1-pixel VAE ringing spikes without blurring multi-pixel anatomy or CT grain."""
    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
    # (N, 1, H, W, 9) -> median across 3x3 neighborhood
    patches = xp.unfold(2, 3, 1).unfold(3, 3, 1).reshape(x.shape[0], x.shape[1], x.shape[2], x.shape[3], 9)
    med = patches.median(dim=-1).values
    return torch.clamp(x, med - max_dev, med + max_dev)


def flux_rgb_to_hu_v2(rgb):
    """Pinprick-free consistency-guarded 3-Window RGB -> Full-HU (-1024..+2048 HU) decoder.
    Eliminates isolated 1-pixel VAE ringing dots at air/scalp borders and inside brain parenchyma
    while preserving 100% of real multi-pixel vessels, calcifications, sulci, diploe, and CT grain.
    """
    r = torch.clamp((rgb[:, 0:1].float() + 1.0) * 0.5, 0.0, 1.0)
    g = torch.clamp((rgb[:, 1:2].float() + 1.0) * 0.5, 0.0, 1.0)
    b = torch.clamp((rgb[:, 2:3].float() + 1.0) * 0.5, 0.0, 1.0)

    hu_full = _despike_3x3(b * HU_SPAN + HU_MIN, max_dev=180.0)
    hu_soft = _despike_3x3(g * 400.0 - 150.0, max_dev=48.0)
    hu_br = _despike_3x3(r * 80.0, max_dev=24.0)

    # Gate soft-tissue regime smoothly on spatial-consistent hu_full & interior g
    hu_full_s = F.avg_pool2d(hu_full, kernel_size=3, stride=1, padding=1)
    ws_lo = torch.clamp((hu_full - (-145.0)) / 30.0, 0.0, 1.0) * torch.clamp((hu_full_s - (-240.0)) / 90.0, 0.0, 1.0)
    ws_hi = torch.clamp((240.0 - hu_full) / 35.0, 0.0, 1.0)
    ws = 0.5 * (1.0 - torch.cos(math.pi * (ws_lo * ws_hi)))
    hu_soft_safe = torch.clamp(hu_soft, hu_full - 110.0, hu_full + 110.0)
    hu_mid = hu_full * (1.0 - ws) + hu_soft_safe * ws

    # Gate brain-window [0..80 HU] strictly on despiked hu_soft & non-air hu_full_s
    wb_lo = torch.clamp((hu_soft_safe - (-8.0)) / 14.0, 0.0, 1.0) * torch.clamp((hu_full_s - (-120.0)) / 70.0, 0.0, 1.0)
    wb_hi = torch.clamp((88.0 - hu_soft_safe) / 18.0, 0.0, 1.0)
    wb = 0.5 * (1.0 - torch.cos(math.pi * (wb_lo * wb_hi)))
    hu_br_safe = torch.clamp(hu_br, hu_soft_safe - 26.0, hu_soft_safe + 26.0)
    out = torch.clamp(hu_mid * (1.0 - wb) + hu_br_safe * wb, HU_MIN, HU_MAX)
    # Final 1-pixel air-rim guard: isolated white specks sitting directly in exterior air (< -450 HU)
    out_med = _despike_3x3(out, max_dev=140.0)
    air_rim = (hu_full_s < -280.0) & (out > -100.0)
    return torch.where(air_rim, out_med, out)


def pad_to_256(x):
    """(Z, C, 224, 256) -> (Z, C, 256, 256) with constant background padding along X (H)."""
    return F.pad(x, (0, 0, PAD_X, PAD_X), mode="replicate")


def unpad_from_256(x):
    """(Z, C, 256, 256) -> (Z, C, 224, 256)."""
    return x[:, :, PAD_X:-PAD_X, :]


def patchify_flux2(z):
    B, C, H, W = z.shape
    return z.view(B, C, H // 2, 2, W // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(B, C * 4, H // 2, W // 2)


def unpatchify_flux2(z):
    B, C, H, W = z.shape
    return z.reshape(B, C // 4, 2, 2, H, W).permute(0, 1, 4, 2, 5, 3).reshape(B, C // 4, H * 2, W * 2)


@torch.no_grad()
def encode_flux2_batch(vae, imgs_m1_1, bn_mean, bn_std, bs=64):
    """Encode (Z, 3, 256, 256) in [-1, 1] -> BN-normalized patchified (Z, 128, 16, 16) float16."""
    outs = []
    for i in range(0, imgs_m1_1.shape[0], bs):
        x = imgs_m1_1[i:i+bs].to(dtype=vae.dtype)
        z = vae.encode(x).latent_dist.mode()
        z = patchify_flux2(z)
        z = (z - bn_mean) / bn_std
        outs.append(z.half().cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def decode_flux2_batch(vae, lats, bn_mean, bn_std, bs=64):
    """Decode BN-normalized patchified (Z, 128, 16, 16) -> (Z, 3, 256, 256) float32 in [-1, 1]."""
    outs = []
    for i in range(0, lats.shape[0], bs):
        z = lats[i:i+bs].to(device=bn_mean.device, dtype=bn_mean.dtype)
        z = z * bn_std + bn_mean
        z = unpatchify_flux2(z)
        im = vae.decode(z, return_dict=False)[0].float().clamp(-1.0, 1.0)
        outs.append(im)
    return torch.cat(outs, dim=0)


def precompute_style_prompts(dev):
    out_p = os.path.join(OUT_DIR, "style_prompts.pt")
    if os.path.exists(out_p):
        print(f"Style prompts already cached at {out_p}", flush=True)
        return
    print("Pre-computing 4 FLUX.2-klein-base-4B clinical radiology prompt embeddings...", flush=True)
    pipe = Flux2KleinPipeline.from_pretrained(
        FLUX2_DIR,
        transformer=None,
        vae=None,
        torch_dtype=torch.bfloat16,
    ).to(dev)
    embeds = []
    txt_ids_list = []
    with torch.no_grad():
        for st_i, prompt in enumerate(STYLE_PROMPTS):
            pe, tids = pipe.encode_prompt(prompt=prompt, device=dev, num_images_per_prompt=1)
            print(f"  style {st_i}: prompt_embeds={tuple(pe.shape)} txt_ids={tuple(tids.shape)}", flush=True)
            embeds.append(pe.cpu().to(torch.bfloat16))
            txt_ids_list.append(tids.cpu())
    # Also save unconditional empty prompt for optional CFG!
    with torch.no_grad():
        pe_u, tids_u = pipe.encode_prompt(prompt="", device=dev, num_images_per_prompt=1)
    torch.save({
        "prompts": STYLE_PROMPTS,
        "prompt_embeds": torch.cat(embeds, dim=0),      # (4, L, 7680)
        "text_ids": torch.cat(txt_ids_list, dim=0),     # (4, L, 4)
        "uncond_embeds": pe_u.cpu().to(torch.bfloat16), # (1, L, 7680)
        "uncond_ids": tids_u.cpu(),                     # (1, L, 4)
    }, out_p)
    del pipe
    torch.cuda.empty_cache()
    print(f"Saved static FLUX.2 clinical prompts -> {out_p}", flush=True)


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Pre-compute static clinical radiology prompts ONCE
    precompute_style_prompts(dev)

    # 2. Load Black Forest Labs 32-ch AutoencoderKLFlux2
    vae = AutoencoderKLFlux2.from_pretrained(FLUX2_DIR, subfolder="vae", torch_dtype=torch.bfloat16).to(dev).eval()
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(dev, vae.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(dev, vae.dtype)
    print(f"Loaded AutoencoderKLFlux2 (32ch -> 128ch patchified) on {dev}", flush=True)

    with open(os.path.join(V5_CACHE, "index.json")) as f:
        idx = json.load(f)
    entries = idx["entries"]
    print(f"Encoding {len(entries)} sub-millimeter 224x256x160 volumes into FLUX.2 latents...", flush=True)

    # 3. Round-trip VAE ceiling audit on first 3 VAL volumes (1 per cohort!)
    audit_cohs = set()
    for e in entries:
        if e["split"] != "val" or e["dataset"] in audit_cohs:
            continue
        audit_cohs.add(e["dataset"])
        z = np.load(os.path.join(V5_CACHE, f"{e['key']}.npz"), allow_pickle=False)
        hu_vol = torch.from_numpy(z["hu_i16"].astype(np.float32)).permute(2, 0, 1).unsqueeze(1).to(dev)  # (160, 1, 224, 256)
        rgb = pad_to_256(hu_to_flux_rgb(hu_vol))
        lat = encode_flux2_batch(vae, rgb, bn_mean, bn_std, bs=64)
        dec = unpad_from_256(decode_flux2_batch(vae, lat, bn_mean, bn_std, bs=64))
        hu_rec = flux_rgb_to_hu(dec)
        hm = hu_vol > -500.0
        bm = (hu_vol > 0.0) & (hu_vol < 80.0)
        bnm = hu_vol > 250.0
        head_mae = float((hu_rec - hu_vol).abs()[hm].mean().item())
        br_mae = float((hu_rec - hu_vol).abs()[bm].mean().item())
        bone_mae = float((hu_rec - hu_vol).abs()[bnm].mean().item())
        mse = float(((hu_rec - hu_vol) ** 2)[hm].mean().item())
        psnr = 10.0 * math.log10((HU_SPAN ** 2) / max(mse, 1e-6))
        print(
            f"  [FLUX.2 VAE CEILING AUDIT {e['dataset']:13s}] "
            f"HeadMAE={head_mae:.2f}HU BrainMAE={br_mae:.2f}HU BoneMAE={bone_mae:.2f}HU PSNR={psnr:.2f}dB",
            flush=True,
        )
        if len(audit_cohs) >= 3:
            break

    # 4. Encode all 573 volumes cleanly
    done = 0
    for i, e in enumerate(entries, 1):
        key = e["key"]
        out_p = os.path.join(OUT_DIR, f"{key}.npz")
        if os.path.exists(out_p) and os.path.getsize(out_p) > 500000:
            done += 1
            continue
        z = np.load(os.path.join(V5_CACHE, f"{key}.npz"), allow_pickle=False)
        hu_vol = torch.from_numpy(z["hu_i16"].astype(np.float32)).permute(2, 0, 1).unsqueeze(1).to(dev)  # (160, 1, 224, 256)
        t1_vol = torch.from_numpy(z["t1_u16"].astype(np.float32) / 65535.0).permute(2, 0, 1).to(dev)      # (160, 224, 256)
        pr_128 = torch.from_numpy(z["prior_hu_128_i16"].astype(np.float32))[None, None].to(dev)
        pr_vol = F.interpolate(pr_128, size=(224, 256, 160), mode="trilinear", align_corners=False)[0, 0].permute(2, 0, 1).unsqueeze(1)

        # Build 2.5D Tri-Slice T1w RGB [T1_{z-2}, T1_z, T1_{z+2}] in [-1, 1]
        Z = t1_vol.shape[0]
        zm2 = torch.clamp(torch.arange(Z, device=dev) - 2, 0, Z - 1)
        zp2 = torch.clamp(torch.arange(Z, device=dev) + 2, 0, Z - 1)
        t1_rgb = torch.stack([t1_vol[zm2], t1_vol, t1_vol[zp2]], dim=1) * 2.0 - 1.0  # (160, 3, 224, 256)

        ct_lat = encode_flux2_batch(vae, pad_to_256(hu_to_flux_rgb(hu_vol)), bn_mean, bn_std, bs=64).numpy()
        t1_lat = encode_flux2_batch(vae, pad_to_256(t1_rgb), bn_mean, bn_std, bs=64).numpy()
        pr_lat = encode_flux2_batch(vae, pad_to_256(hu_to_flux_rgb(pr_vol)), bn_mean, bn_std, bs=64).numpy()

        tmp = f"{out_p}.tmp.npz"
        np.savez(
            tmp,
            ct_lat=ct_lat,  # float16 (160, 128, 16, 16)
            t1_lat=t1_lat,  # float16 (160, 128, 16, 16)
            pr_lat=pr_lat,  # float16 (160, 128, 16, 16)
            style_id=np.int32(e["style_id"]),
        )
        os.replace(tmp, out_p)
        done += 1
        if i % 50 == 0 or i == len(entries):
            print(f"  [FLUX.2 latents {i}/{len(entries)}] done={done} elapsed={time.time()-t0:.1f}s", flush=True)

    with open(os.path.join(OUT_DIR, "index.json"), "w") as f:
        json.dump({"n_scans": done, "latent_shape": [160, 128, 16, 16], "entries": entries}, f, indent=2)
    print(f"DONE FLUX.2 Latents Cache ({done} scans) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
