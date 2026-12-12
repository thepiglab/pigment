#!/usr/bin/env python3
"""Export the pure non-ML dev20 sharpened canonical template to compact gzipped binary M1CT format for Rust/WASM.

Format (after optional gzip decompression):
  [0..4]   magic: b"M1CT"
  [4..8]   version: u32 LE (= 1)
  [8..20]  dims: [nx, ny, nz] as 3 x u32 LE (= [102, 120, 80])
  [20..24] iso_mm: f32 LE (= 1.5)
  [24..36] lo_mm: [x0, y0, z0] as 3 x f32 LE (= [-76.5, -93.0, -114.0])
  [36..40] n_channels: u32 LE (= 8: 4 structural channels + 4 label priors [m1_l, m1_r, s1_l, s1_r])
  [40..104] 8 x (min_f32, scale_f32) LE quantization headers: val = min + u8 * scale
  [104..]  8 x (nx * ny * nz) u8 payload in C-order: ((c * nx + x) * ny + y) * nz + z
"""
from __future__ import annotations

import argparse
import gzip
import os
import struct

import numpy as np


def export_template(npz_path: str, out_path: str):
    d = np.load(npz_path)
    ch = d["channels"].astype(np.float32)  # [4, X, Y, Z]
    lb = d["labels"].astype(np.float32)    # [4, X, Y, Z]
    iso = float(d["iso"])
    lo = d["lo"].astype(np.float32)
    assert ch.shape[0] == 4 and lb.shape[0] == 4 and ch.shape[1:] == lb.shape[1:]
    nx, ny, nz = ch.shape[1:]

    stacked = np.concatenate([ch, lb], axis=0)  # [8, X, Y, Z]
    hdr = bytearray()
    hdr += b"M1CT"
    hdr += struct.pack("<IIII", 1, nx, ny, nz)
    hdr += struct.pack("<ffff", iso, float(lo[0]), float(lo[1]), float(lo[2]))
    hdr += struct.pack("<I", 8)

    payloads = []
    max_err = 0.0
    for c in range(8):
        arr = stacked[c]
        vmin = float(arr.min())
        vmax = float(arr.max())
        scale = (vmax - vmin) / 255.0 if vmax > vmin + 1e-8 else 0.0
        hdr += struct.pack("<ff", vmin, scale)
        if scale > 0.0:
            q = np.clip(np.round((arr - vmin) / scale), 0, 255).astype(np.uint8)
            recon = vmin + q.astype(np.float32) * scale
            err = float(np.max(np.abs(arr - recon)))
            max_err = max(max_err, err)
        else:
            q = np.zeros_like(arr, dtype=np.uint8)
        payloads.append(q.tobytes(order="C"))

    raw = bytes(hdr) + b"".join(payloads)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with gzip.open(out_path, "wb", compresslevel=9) as f:
        f.write(raw)
    gz_sz = os.path.getsize(out_path)
    print(f"Exported M1CT template ({nx}x{ny}x{nz}, 8ch, max quant err={max_err:.5f}): "
          f"raw={len(raw)/1e6:.2f} MB -> gzip={gz_sz/1e6:.2f} MB -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="Input template_dev20_sharp.npz")
    ap.add_argument("out", help="Output m1_classical_tpl.bin")
    args = ap.parse_args()
    export_template(args.npz, args.out)
