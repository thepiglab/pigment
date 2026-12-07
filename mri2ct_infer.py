#!/usr/bin/env python3
"""Standalone 3D T1w MRI -> Full-HU Head CT Inference (`pigment-mri2ct` v4).

Supports both ONNXRuntime (`.onnx`, CPU/CUDA, zero PyTorch required) and PyTorch (`.pt`).
Takes any 3D T1w Brain MRI `.nii.gz` (no FreeSurfer labels needed) and synthesizes a
co-registered Full-HU (-1024..+2048 HU) 3D Head CT `.nii.gz` on the exact native MRI grid.

Scanner styles:
  0 = Soft-tissue brain kernel (Sun Yat-sen CT-BRAIN)
  1 = Sharp bone kernel (Sun Yat-sen CT-BONE)
  2 = Brain radiotherapy CT (SynthRAD2023)
  3 = Head & neck radiotherapy CT (SynthRAD2025)
"""
import argparse
import os
import time
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

MODEL_SHAPE = (128, 160, 96)
STYLE_NAMES = {
    0: "Brain Soft-Tissue Kernel",
    1: "Sharp Bone Kernel",
    2: "Brain RT CT",
    3: "Head & Neck RT CT",
}


def preprocess_t1_nifti(nifti_path):
    """Load any T1w MRI NIfTI, canonicalize to RAS+, crop tight head bbox, and resample to 128x160x96."""
    img = nib.as_closest_canonical(nib.load(nifti_path))
    arr = np.asarray(img.dataobj, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[..., 0]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # Tight non-zero head bounding box with small padding so full head fills the canonical FOV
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

    zooms = [MODEL_SHAPE[i] / max(1, norm.shape[i]) for i in range(3)]
    t1_in = ndi.zoom(norm, zooms, order=1).astype(np.float32)
    # Guard rounding drift to exact MODEL_SHAPE
    if tuple(t1_in.shape) != MODEL_SHAPE:
        out = np.zeros(MODEL_SHAPE, dtype=np.float32)
        s0, s1, s2 = [min(t1_in.shape[i], MODEL_SHAPE[i]) for i in range(3)]
        out[:s0, :s1, :s2] = t1_in[:s0, :s1, :s2]
        t1_in = out

    meta = {
        "orig_shape": arr.shape,
        "affine": img.affine.copy(),
        "lo": lo,
        "hi": hi,
        "crop_shape": crop.shape,
    }
    return t1_in[None, None], meta


def project_hu_to_native(hu_128, meta):
    """Resample synthesized 128x160x96 Full-HU volume back to the input MRI's exact native grid."""
    crop_shape = meta["crop_shape"]
    zooms = [crop_shape[i] / MODEL_SHAPE[i] for i in range(3)]
    hu_crop = ndi.zoom(hu_128.astype(np.float32), zooms, order=1)
    if tuple(hu_crop.shape) != tuple(crop_shape):
        tmp = np.full(crop_shape, -1024.0, dtype=np.float32)
        s0, s1, s2 = [min(hu_crop.shape[i], crop_shape[i]) for i in range(3)]
        tmp[:s0, :s1, :s2] = hu_crop[:s0, :s1, :s2]
        hu_crop = tmp

    full = np.full(meta["orig_shape"], -1024.0, dtype=np.float32)
    lo, hi = meta["lo"], meta["hi"]
    full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = hu_crop
    return np.clip(np.rint(full), -1024.0, 2048.0).astype(np.int16)


def infer_onnx(onnx_path, t1_in, style_id):
    import onnxruntime as ort
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, providers=providers)
    ct_hu, ct_win = sess.run(None, {
        "t1_mri": t1_in.astype(np.float32),
        "style_id": np.array([int(style_id)], dtype=np.int64),
    })
    return ct_hu[0, 0], ct_win[0]


def infer_pytorch(ckpt_path, t1_in, style_id, device="auto"):
    import torch
    from train.train_mri2ct_v4 import MRI2CTv4Net3D, blend_full_hu
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    net = MRI2CTv4Net3D(
        c=tuple(ck["channels"]),
        use_tissue=bool(ck.get("use_tissue", False)),
        n_styles=int(ck.get("n_styles", 4)),
    ).to(dev)
    net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    net.eval()
    with torch.no_grad():
        t1_t = torch.from_numpy(t1_in).to(dev)
        st_t = torch.tensor([int(style_id)], device=dev, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            hu_norm, m_win = net(t1_t, st_t, None)
        hu_full = blend_full_hu(hu_norm.float(), m_win.float())[0, 0].cpu().numpy()
        return hu_full, m_win[0].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description="Synthesize Full-HU 3D Head CT from T1w MRI (pigment-mri2ct v4)")
    ap.add_argument("--input", required=True, help="Input T1w MRI NIfTI (.nii or .nii.gz)")
    ap.add_argument("--output", required=True, help="Output synthesized Full-HU CT NIfTI (.nii.gz)")
    ap.add_argument("--model", required=True, help="Path to .onnx or .pt checkpoint")
    ap.add_argument("--style", type=int, default=2, choices=(0, 1, 2, 3), help="CT scanner style (0=BrainSoft, 1=BoneSharp, 2=BrainRT, 3=HN-RT)")
    ap.add_argument("--device", default="auto", help="PyTorch device (auto, cuda, cpu)")
    a = ap.parse_args()

    t0 = time.time()
    t1_in, meta = preprocess_t1_nifti(a.input)
    if a.model.endswith(".onnx"):
        hu_128, _ = infer_onnx(a.model, t1_in, a.style)
    else:
        hu_128, _ = infer_pytorch(a.model, t1_in, a.style, device=a.device)

    hu_native = project_hu_to_native(hu_128, meta)
    out_img = nib.Nifti1Image(hu_native, meta["affine"])
    out_img.header.set_data_dtype(np.int16)
    out_img.header.set_slope_inter(1.0, 0.0)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    nib.save(out_img, a.output)
    print(f"Synthesized Full-HU CT ({STYLE_NAMES[a.style]}) -> {a.output} | shape={hu_native.shape} HU=[{hu_native.min()}, {hu_native.max()}] in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
