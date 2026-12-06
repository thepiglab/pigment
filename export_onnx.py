#!/usr/bin/env python3
"""Export PIGMENT-101 & pigment-33 PyTorch checkpoints to clean FP32/FP16 ONNX + verify parity.

Supports both:
  - FrontierUNet3D checkpoints (e.g., 14M CPU-only, 57M, 123.5M pigment-33, 229M/500M/1.1B)
  - Compact M1U3 v4 browser checkpoints (`v8_hybrid_attn`, 33-class & 101-class)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

import pigment_cuda_runtime as PCR


class StaticFrontierWrapper(nn.Module):
    """Wraps FrontierUNet3DInfer with static registered 3D coord buffers for clean ONNX export."""

    def __init__(self, net: PCR.FrontierUNet3DInfer, shape_xyz: Tuple[int, int, int]):
        super().__init__()
        self.net = net
        nx, ny, nz = shape_xyz
        axes = [((torch.arange(n, dtype=torch.float32) + 0.5) / n * 2.0 - 1.0) for n in (nx, ny, nz)]
        g = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0).unsqueeze(0).contiguous()
        self.register_buffer("coord3", g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use registered coord3 so ONNX graph has zero dynamic arange/meshgrid ops
        x_cat = torch.cat([x, self.coord3.expand(x.shape[0], -1, -1, -1, -1).to(x.dtype)], dim=1)
        s0 = self.net.enc0(self.net.stem(x_cat))
        s1 = self.net.enc1(self.net.down1(s0))
        s2 = self.net.enc2(self.net.down2(s1))
        s3 = self.net.enc3(self.net.down3(s2))
        bot = self.net.enc4(self.net.down4(s3))
        u3 = self.net.dec3(torch.cat([nn.functional.interpolate(bot, size=s3.shape[2:], mode="trilinear", align_corners=False), s3], dim=1))
        u2 = self.net.dec2(torch.cat([nn.functional.interpolate(u3, size=s2.shape[2:], mode="trilinear", align_corners=False), s2], dim=1))
        u1 = self.net.dec1(torch.cat([nn.functional.interpolate(u2, size=s1.shape[2:], mode="trilinear", align_corners=False), s1], dim=1))
        u0 = self.net.dec0(torch.cat([nn.functional.interpolate(u1, size=s0.shape[2:], mode="trilinear", align_corners=False), s0], dim=1))
        return self.net.out_head(u0)


def load_for_export(ckpt_path: str, res_override: Tuple[int, int, int] | None = None):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ck.get("state", ck)
    # Detect M1U3 v4 browser student vs FrontierUNet3D
    is_wasm_core = any(k.startswith("layers.") for k in state.keys())
    if is_wasm_core:
        import train_m1_unet_v8 as V8
        n_cls = int(ck.get("n_cls", ck.get("config", {}).get("n_cls", 33)))
        arch = str(ck.get("arch", ck.get("config", {}).get("arch", "v8_hybrid_attn")))
        ops, taps = V8.build_ops(
            arch=arch, in_ch=3, act_code=V8.ACT_LRELU,
            use_mirror=True, use_se=True, use_tri=True, n_cls=n_cls,
        )
        net = V8.M1NetV8(ops, taps=taps, use_ds=False, n_aux=0)
        net.load_state_dict(state)
        net.eval()
        shape = res_override or (128, 160, 96)
        return net, 3, n_cls, shape, arch

    # FrontierUNet3D (14M CPU, 57M, 123.5M, etc.)
    clean_state = {}
    for k, v in state.items():
        kk = k[7:] if k.startswith("module.") else k
        if kk.startswith("wall_head.") or kk.startswith("ds_heads."):
            continue
        clean_state[kk] = v.float()
    n_cls = int(ck.get("n_cls", clean_state["out_head.weight"].shape[0]))
    family = str(ck.get("family", "resenc_ms"))
    in_ch = int(ck.get("in_ch", 5))
    width = float(ck.get("width", 0.5))
    use_mup = bool(ck.get("mup", True))
    qk_norm = bool(ck.get("qk_norm", False))
    shape = tuple(int(v) for v in (res_override or ck.get("res", (128, 160, 96))))
    net = PCR.FrontierUNet3DInfer(
        family=family, in_ch=in_ch, n_cls=n_cls,
        width_mult=width, use_mup=use_mup, qk_norm=qk_norm,
    )
    net.load_state_dict(clean_state, strict=False)
    net.fold_readout_scale()
    net.eval()
    return StaticFrontierWrapper(net, shape), in_ch, n_cls, shape, f"{family}_w{width}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Export PIGMENT PyTorch checkpoint to ONNX")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--fp16", action="store_true", help="Cast model weights & I/O to FP16 for compact ONNX")
    ap.add_argument("--res", default="", help="Optional X,Y,Z override")
    ap.add_argument("--verify", action="store_true", help="Verify numerical parity via onnxruntime if installed")
    a = ap.parse_args()

    res_ov = tuple(int(v) for v in a.res.split(",")) if a.res else None
    model, in_ch, n_cls, shape, tag = load_for_export(a.ckpt, res_ov)
    n_params = sum(p.numel() for p in model.parameters())
    dtype = torch.float16 if a.fp16 else torch.float32
    if a.fp16:
        model = model.half()
    dummy = torch.randn((1, in_ch, *shape), dtype=dtype)

    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        ref_out = model(dummy).float().numpy()
        torch.onnx.export(
            model,
            dummy,
            str(out_p),
            opset_version=a.opset,
            input_names=["ct_physics"],
            output_names=["logits"],
            dynamic_axes={"ct_physics": {0: "batch"}, "logits": {0: "batch"}},
            do_constant_folding=True,
        )

    size_mb = out_p.stat().st_size / (1024 * 1024)
    meta = {
        "ckpt": a.ckpt,
        "onnx": str(out_p),
        "arch": tag,
        "params_m": round(n_params / 1e6, 2),
        "in_ch": in_ch,
        "n_cls": n_cls,
        "res": list(shape),
        "fp16": a.fp16,
        "size_mb": round(size_mb, 2),
    }

    if a.verify:
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(out_p), providers=["CPUExecutionProvider"])
            ort_out = sess.run(["logits"], {"ct_physics": dummy.numpy()})[0].astype(np.float32)
            diff = np.abs(ref_out - ort_out)
            agree = float((ref_out.argmax(1) == ort_out.argmax(1)).mean()) * 100.0
            meta["ort_max_abs_diff"] = round(float(diff.max()), 6)
            meta["ort_mean_abs_diff"] = round(float(diff.mean()), 6)
            meta["ort_argmax_match_pct"] = round(agree, 5)
        except Exception as e:
            meta["ort_verify_note"] = str(e)

    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
