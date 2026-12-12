#!/usr/bin/env python3
"""Stage and audit the 100% Zero-Server WebGPU/WASM Static Space for PIGMENT-MRI2CT."""
import argparse
import gzip
import json
import os
import shutil
import sys

import nibabel as nib
import numpy as np

FORBIDDEN = [
    p.strip()
    for p in os.environ.get("SPACE_AUDIT_FORBIDDEN", "").split(",")
    if p.strip()
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--web-src", default="web_mri2ct")
    ap.add_argument("--eval-dir", default="out/mri2ct_v5/locked_test_eval")
    ap.add_argument("--browser-dir", default="out/mri2ct_v5/browser_10m")
    ap.add_argument("--out-dir", default="out/hf_staging/pigment-mri2ct-static-space")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    for fn in ("index.html", "style.css", "app.js"):
        shutil.copy2(os.path.join(a.web_src, fn), os.path.join(a.out_dir, fn))

    # WebGPU-clean FP32 ONNX (avoids ORT-Web 1.21 WebGPU Conv3DNaive f16 WGSL return-type bug!)
    os.makedirs(os.path.join(a.out_dir, "model"), exist_ok=True)
    v5_fp32 = os.path.join(a.browser_dir, "pigment_mri2ct_v5_browser_10.4m_fp32.onnx")
    if os.path.exists(v5_fp32):
        shutil.copy2(v5_fp32, os.path.join(a.out_dir, "model", "pigment_mri2ct_v5_browser_10.4m_fp32.onnx"))
    else:
        shutil.copy2(
            "out/hf_staging/pigment-mri2ct/onnx/pigment_mri2ct_lite_10.4m.onnx",
            os.path.join(a.out_dir, "model", "pigment_mri2ct_lite_10.4m.onnx"),
        )

    # Pack 3 locked-test showcase stacks into direct gzipped raw binary blobs for 60-FPS JS fetch!
    sp_src = os.path.join(a.eval_dir, "space_samples_v5")
    with open(os.path.join(sp_src, "index.json")) as f:
        sp_idx = json.load(f)

    ws_dir = os.path.join(a.out_dir, "web_samples")
    os.makedirs(ws_dir, exist_ok=True)
    web_idx = []
    key_map = {
        "t1": ("t1_u8", np.uint8),
        "gt": ("gt_hu_i16", np.int16),
        "v4_fullhu": ("v4_hu_i16", np.int16),
        "v5_photosharp": ("v5_photosharp_hu_i16", np.int16),
        "v5_wm_bridge": ("v5_wm_bridge_hu_i16", np.int16),
        "v5_flux2_lora": ("v5_flux2_lora_hu_i16", np.int16),
    }

    for i, meta in enumerate(sp_idx):
        slug = meta["file"].replace(".npz", "")
        c_dir = os.path.join(ws_dir, slug)
        os.makedirs(c_dir, exist_ok=True)
        z = np.load(os.path.join(sp_src, meta["file"]))
        shape = list(z["t1_u8"].shape)
        for out_k, (in_k, dt) in key_map.items():
            if in_k not in z:
                continue
            raw = np.ascontiguousarray(z[in_k], dtype=dt).tobytes()
            with gzip.open(os.path.join(c_dir, f"{out_k}.bin.gz"), "wb", compresslevel=6) as gz:
                gz.write(raw)
        web_idx.append({"id": slug, "title": meta["title"], "cohort": meta["cohort"], "shape": shape})

        # Also emit sample_locked_test_t1.nii.gz from SynthRAD2023 case for 1-click live demo!
        if i == 1 or (i == 0 and len(sp_idx) == 1):
            t1_f32 = (z["t1_u8"].astype(np.float32) / 255.0 * 1000.0).astype(np.float32)
            nib.save(nib.Nifti1Image(t1_f32, np.eye(4)), os.path.join(ws_dir, "sample_locked_test_t1.nii.gz"))

    with open(os.path.join(ws_dir, "index.json"), "w") as f:
        json.dump(web_idx, f, indent=2)

    # Strict audit
    for r, _, fns in os.walk(a.out_dir):
        for fn in fns:
            if not fn.endswith((".html", ".css", ".js", ".md", ".json")):
                continue
            txt = open(os.path.join(r, fn), encoding="utf-8").read().lower()
            for bad in FORBIDDEN:
                if bad in txt:
                    raise RuntimeError(f"LEAK {bad!r} in {fn}")
    print(f"Staged & audited static WebGPU/WASM Space cleanly -> {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
