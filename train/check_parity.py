#!/usr/bin/env python3
"""Check that the Rust runtime reproduces the Python / PyTorch pipeline.

  m1-seg --weights m1_unet3d_f16.bin --out-dir OUT --dump scan.nii.gz ...
  python3 tools/m1/check_parity.py --rs-dir OUT --weights m1_unet3d_f16.bin \\
      [--model m1_net.pt] [--tta] scan.nii.gz ...

Per scan it compares
  header  the voxel -> world matrix as nibabel and as Rust decode it, in mm at the volume's
          corners. The two can differ in the 5th digit when the file stores its orientation
          only as a quaternion near a half turn (float32 header, ill-conditioned); the rows
          below then use the matrix Rust used                  (needs nibabel)
  box     the canonical box and brain HU shift                 (needs nibabel + scipy)
  master  the 2x128x160x96 input grid                          (needs nibabel + scipy)
  net     the left / right probabilities when PyTorch runs the SAME exported file
          (op list + FP16 weights), on the Rust master grid    (needs torch, --weights)
  fp16    informational: the float32 checkpoint against the Rust output, i.e. what
          rounding the weights to FP16 costs                   (needs torch, --model)
and exits non-zero if header, box, master or net differ by more than their tolerance.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

MASTER = (128, 160, 96)
# header: a float32 quaternion near a half turn fixes the matrix only to a few 1e-4, i.e. up to
# ~0.2 mm at the edge of a head scan; a real decoding error (axis order, flips) is centimetres.
TOL = {"affine_mm": 0.5, "box_mm": 1e-3, "top_area_cm2": 1e-6, "skull_check": 1e-6, "hu_shift": 1e-3, "master": 2e-4, "net": 1e-3}


def run_m1bin(path, x, tta=False):
    """Interpret an exported `M1U3` v2, v3, or v4 file with torch ops -> class probabilities [B, C, ...]."""
    import torch
    import torch.nn.functional as F
    import train_m1_unet_v8 as T

    kinds = {v: k for k, v in T.OPCODES.items()}
    buf = open(path, "rb").read()
    assert buf[:4] == b"M1U3", "not an M1U3 weight file"
    version, nx, ny, nz, _n_cls, n_ops = struct.unpack_from("<6I", buf, 4)
    assert version in (2, 3, 4) and (nx, ny, nz) == MASTER
    pos = 28
    in_ch = 2
    if version >= 3:
        (in_ch,) = struct.unpack_from("<I", buf, pos)
        pos += 4
    if version >= 4:
        (_flags,) = struct.unpack_from("<I", buf, pos)
        pos += 4
    assert x.shape[1] == in_ch, f"input channels {x.shape[1]} != weights in_ch {in_ch}"
    ops = []
    for _ in range(n_ops):
        code, a, b, act = struct.unpack_from("<4I", buf, pos)
        pos += 16
        tens = []
        k_nm = kinds[code]
        n_tens = 2 if k_nm in ("conv", "dw", "dw2", "dw5", "pw") else (4 if k_nm == "se" else (7 if k_nm == "mhsa" else 0))
        for _t in range(n_tens):
            (n,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            tens.append(torch.from_numpy(np.frombuffer(buf, dtype="<f2", count=n, offset=pos).astype(np.float32)))
            pos += 2 * n
        ops.append((k_nm, a, b, act, tens))
    assert pos == len(buf), "trailing bytes in weight file"

    def forward(x):
        slots = {}
        for kind, a, b, act, tens in ops:
            if kind == "conv":
                x = F.conv3d(x, tens[0].view(b, a, 3, 3, 3), tens[1], padding=1)
            elif kind == "dw":
                x = F.conv3d(x, tens[0].view(a, 1, 3, 3, 3), tens[1], padding=1, groups=a)
            elif kind == "dw2":
                x = F.conv3d(x, tens[0].view(a, 1, 3, 3, 3), tens[1], padding=2, dilation=2, groups=a)
            elif kind == "dw5":
                x = F.conv3d(x, tens[0].view(a, 1, 5, 5, 5), tens[1], padding=2, groups=a)
            elif kind == "pw":
                x = F.conv3d(x, tens[0].view(b, a, 1, 1, 1), tens[1])
            elif kind == "s2d":
                x = T.space_to_depth(x)
            elif kind == "d2s":
                x = T.depth_to_space(x)
            elif kind == "coord":
                x = torch.cat([x, T.coord_channels(x)], dim=1)
            elif kind == "pool":
                x = F.max_pool3d(x, 2)
            elif kind == "save":
                slots[a] = x
            elif kind == "add":
                x = x + slots.pop(a)
                if act:
                    x = T.apply_act_fn(x, act)
            elif kind == "upcat":
                x = torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), slots.pop(a)], dim=1)
            elif kind == "upcat_tri":
                x = torch.cat([F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False), slots.pop(a)], dim=1)
            elif kind == "mirror_cat":
                x = torch.cat([x, x.flip(2)], dim=1)
            elif kind == "se":
                g = x.mean(dim=(2, 3, 4))
                h = T.apply_act_fn(F.linear(g, tens[0].view(b, a), tens[1]), act)
                sc = torch.sigmoid(F.linear(h, tens[2].view(a, b), tens[3]))
                x = x * sc[:, :, None, None, None]
            elif kind == "mhsa":
                bsz, c_, nx_, ny_, nz_ = x.shape
                n_ = nx_ * ny_ * nz_
                hd_ = c_ // b
                tok = x.reshape(bsz, c_, n_).transpose(1, 2)
                pos_f = F.linear(T.coord6_tokens(nx_, ny_, nz_, x.device, x.dtype), tens[0].view(c_, 6))
                h = F.layer_norm(tok + pos_f.unsqueeze(0), (c_,), tens[1], tens[2], eps=1e-5)
                qkv = F.linear(h, tens[3].view(3 * c_, c_), tens[4]).reshape(bsz, n_, 3, b, hd_).permute(2, 0, 3, 1, 4)
                ao = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(bsz, n_, c_)
                y = tok + F.linear(ao, tens[5].view(c_, c_), tens[6])
                x = y.transpose(1, 2).reshape(bsz, c_, nx_, ny_, nz_)
            if kind in ("conv", "dw", "dw2", "dw5", "pw") and act:
                x = T.apply_act_fn(x, act)
        return F.softmax(x, dim=1)

    with torch.no_grad():
        p = forward(x)
        if tta:
            p = 0.5 * (p + forward(x.flip(2)).flip(2)[:, [0, 2, 1, 4, 3]])
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rs-dir", required=True)
    ap.add_argument("--weights", help="the exported m1_unet3d_f16.bin the Rust run used")
    ap.add_argument("--model", help="m1_net.pt (float32 checkpoint), for the FP16 rounding report")
    ap.add_argument("--tta", action="store_true", help="the Rust dump was made with --tta")
    ap.add_argument("scans", nargs="+")
    args = ap.parse_args()

    try:
        import prepare_m1_dataset as P
    except ImportError as e:
        P = None
        print(f"(box / master check skipped: {e})")
    model = None
    torch = None
    if args.weights or args.model:
        try:
            import torch as _torch
            torch = _torch
        except ImportError as e:
            print(f"(net / fp16 check skipped: {e})")
    if args.model and torch is not None:
        ck = torch.load(args.model, map_location="cpu", weights_only=False)
        if "gm_ch" in ck or any(op[0] in ("mhsa", "dw5") for op in ck["ops"]):
            import train_m1_unet_v8 as T
            model = T.M1NetV8(ck["ops"], taps=ck.get("taps"), use_ds=False, n_aux=0)
        elif "in_ch" in ck:
            import train_m1_unet_v7 as T
            model = T.M1NetV7(ck["ops"], taps=ck.get("taps"), use_ds=False, use_aux=False)
        else:
            import train_m1_unet as T
            model = T.M1Net(ck["ops"])
        model.load_state_dict(ck["state"], strict=False)
        model.eval()

    in_ch = 2
    gm_ch = False
    if args.weights:
        buf0 = open(args.weights, "rb").read(36)
        ver0 = struct.unpack_from("<I", buf0, 4)[0]
        if ver0 >= 3:
            in_ch = struct.unpack_from("<I", buf0, 28)[0]
        if ver0 >= 4:
            gm_ch = bool(struct.unpack_from("<I", buf0, 32)[0] & 1)

    worst = {k: 0.0 for k in TOL}
    worst["fp16"] = 0.0
    flips = 0
    for scan in args.scans:
        stem = os.path.basename(scan).replace(".nii.gz", "")
        m_rs = np.fromfile(os.path.join(args.rs_dir, f"{stem}_m1_master.f32"), dtype="<f4").reshape(in_ch, *MASTER)
        p_rs = np.fromfile(os.path.join(args.rs_dir, f"{stem}_m1_prob.f32"), dtype="<f4").reshape(2, *MASTER)
        box = json.load(open(os.path.join(args.rs_dir, f"{stem}_m1_box.json")))
        msg = [stem]
        if P is not None and os.path.exists(scan):
            v, A, sp = P.load_ct(scan)
            if "affine" in box:
                # Some headers (orientation stored only as a quaternion close to a half turn) decode
                # to matrices that differ in the 5th digit between NIfTI readers. Report that, then
                # give Python the matrix Rust used so the comparison below is about the algorithms.
                A_rs = np.array(box["affine"], dtype=np.float64)
                corners = np.array([[i, j, k, 1.0] for i in (0, v.shape[0] - 1) for j in (0, v.shape[1] - 1) for k in (0, v.shape[2] - 1)])
                d_aff = float(np.abs((A - A_rs) @ corners.T)[:3].max())
                worst["affine_mm"] = max(worst["affine_mm"], d_aff)
                msg.append(f"header {d_aff:.1e} mm")
                A = A_rs
                sp = np.sqrt((A[:3, :3] ** 2).sum(0))
            info = {}
            lo, hi = P.find_ic_box(v, A, sp, info)
            if "top_area_cm2" in box:  # the vertex test and the leak repair must take the same turn
                same = all(info[k] == box[k] for k in ("bridged", "vertex_cut", "faint_bone") if k in box)
                d_top = abs(info["top_area_cm2"] - box["top_area_cm2"])
                worst["top_area_cm2"] = max(worst["top_area_cm2"], d_top if same else 1e9)
                msg.append(f"top area {box['top_area_cm2']:.1f} cm2 (d {d_top:.1e}){', leaks bridged' if box['bridged'] else ''}{', faint bone' if box.get('faint_bone') else ''}{'' if same else ' FLAGS DIFFER'}")
            if "skull_gap_mm" in box:  # the two numbers behind the "is this a whole skull" test
                d_sk = max(abs(info["skull_gap_mm"] - box["skull_gap_mm"]), abs(info["slab_cm3"] - box["slab_cm3"]))
                worst["skull_check"] = max(worst["skull_check"], d_sk)
                msg.append(f"skull gap {box['skull_gap_mm']:.1f} mm, slab {box['slab_cm3']:.0f} cm3 (d {d_sk:.1e})")
            shift = P.brain_hu_shift(v, A, lo, hi)
            m_py, _ = P.sample_master(v, A, sp, lo, hi, hu_shift=shift)
            raw_ch = in_ch - (1 if gm_ch else 0)
            if raw_ch == 3:
                import prepare_m1_dataset_v7 as P7
                ch2 = P7.sample_bone_channel(v, A, sp, lo, hi, MASTER)[None]
                m_py = np.concatenate([m_py, ch2], axis=0)
            if gm_ch:
                ch_gm = np.clip((m_py[0:1] * 80.0 - 10.0) / 40.0, 0.0, 1.0)
                m_py = np.concatenate([m_py, ch_gm], axis=0)
            d_box = float(max(np.abs(lo - np.array(box["lo_w"])).max(), np.abs(hi - np.array(box["hi_w"])).max()))
            d_shift = abs(shift - box["hu_shift"])
            d_m = float(np.abs(m_py - m_rs).max())
            worst["box_mm"] = max(worst["box_mm"], d_box)
            worst["hu_shift"] = max(worst["hu_shift"], d_shift)
            worst["master"] = max(worst["master"], d_m)
            msg.append(f"box {d_box:.1e} mm, hu_shift {d_shift:.1e}, master max|d| {d_m:.1e}")
        if args.weights and torch is not None:
            p_py = run_m1bin(args.weights, torch.from_numpy(m_rs)[None], args.tta)[0, 1:3].numpy()
            d_p = float(np.abs(p_py - p_rs).max())
            n_flip = int(((p_py >= 0.5) != (p_rs >= 0.5)).sum())
            worst["net"] = max(worst["net"], d_p)
            msg.append(f"net max|d| {d_p:.1e} ({n_flip} voxels change side of 0.5; prob max {p_rs.max():.3f})")
        if model is not None:
            with torch.no_grad():
                p_32 = T.predict(model, torch.from_numpy(m_rs)[None], args.tta)[0, 1:3].numpy()
            d_p = float(np.abs(p_32 - p_rs).max())
            n_flip = int(((p_32 >= 0.5) != (p_rs >= 0.5)).sum())
            flips += n_flip
            worst["fp16"] = max(worst["fp16"], d_p)
            msg.append(f"float32 checkpoint: max|d| {d_p:.1e}, {n_flip} of {int((p_rs >= 0.5).sum())} mask voxels differ")
        print(" | ".join(msg), flush=True)

    bad = {k: v for k, v in worst.items() if k in TOL and v > TOL[k]}
    print("WORST", json.dumps(worst), "FAIL" if bad else "PASS", json.dumps(bad) if bad else "")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
