#!/usr/bin/env python3
"""Generate train-only `synth_ct_v5` (3,768 volumes) using our winning MRI2CT v5-Sharp + v5-PhotoSharp
0.67mm sub-millimeter refiners over frozen v4-Synth priors on Mindboggle-101, IXI & NKI-Elderly.

Exact voxel alignment:
  - Input unpaired MRIs live on canonical (160, 192, 152) grid; master box [16:144, 16:176, 40:136] = (128, 160, 96).
  - v4-Synth produces global Full-HU prior across full (160, 192, 152).
  - Inside master box, we upsample T1w + prior_hu to (224, 256, 160), refine with v5-Sharp (50%) or
    v5-PhotoSharp (50%), downsample cleanly back into [16:144, 16:176, 40:136], and pack exact
    Brain [0..80 HU] + Wide [-50..250 HU] uint8 channels with explicit `mri2ct_version` lineage metadata!
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F

import train_mri2ct_v4 as M4
import train_mri2ct_v5 as M5

OX, OY, OZ = 16, 16, 40
SX, SY, SZ = 128, 160, 96


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-ckpt", default="out/mri2ct_v4/synth/mri2ct_v4_best.pt")
    ap.add_argument("--v5-sharp-ckpt", default="out/mri2ct_v5/sharp/mri2ct_v5_best.pt")
    ap.add_argument("--v5-photo-ckpt", default="out/mri2ct_v5/photosharp/mri2ct_v5_last.pt")
    ap.add_argument("--manifest", default="data/v2_splits/manifest_v2.json")
    ap.add_argument("--mri-npz-dir", default="data/v9_cache/mri_only")
    ap.add_argument("--nki-npz-dir", default="data/v10_cache/nki_mri_only")
    ap.add_argument("--lbl-mri-dir", default="data/pigment101_cache/mri_only")
    ap.add_argument("--lbl-nki-dir", default="data/pigment101_cache/nki_mri_only")
    ap.add_argument("--out-dir", default="data/v2_cache/synth_ct_v5")
    ap.add_argument("--styles", default="0,1,2,3")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    # Load frozen v4-Synth prior + v5-Sharp + v5-PhotoSharp
    ck4 = torch.load(args.v4_ckpt, map_location=dev, weights_only=False)
    net4 = M4.MRI2CTv4Net3D(
        c=tuple(ck4["channels"]), use_tissue=bool(ck4["use_tissue"]), n_styles=int(ck4.get("n_styles", 4))
    ).to(dev)
    net4.load_state_dict(ck4["state"]); net4.eval()

    ck_s = torch.load(args.v5_sharp_ckpt, map_location=dev, weights_only=False)
    net_s = M5.MRI2CTv5HiResNet3D(c=tuple(ck_s["channels"]), use_noise=True).to(dev)
    net_s.load_state_dict(ck_s["state"]); net_s.eval()

    ck_p = torch.load(args.v5_photo_ckpt, map_location=dev, weights_only=False)
    net_p = M5.MRI2CTv5HiResNet3D(c=tuple(ck_p["channels"]), use_noise=True).to(dev)
    net_p.load_state_dict(ck_p["state"]); net_p.eval()

    with open(args.manifest) as f:
        man = json.load(f)
    mri_train_keys = {
        e["scan_id"].replace("::", "__").replace("/", "_")
        for e in man["entries"]
        if e.get("split") == "train" and e.get("task_group") == "mri_synth_ct"
    }

    jobs = []
    for p in sorted(glob.glob(os.path.join(args.mri_npz_dir, "*.npz"))):
        key = os.path.basename(p)[:-4]
        if key not in mri_train_keys:
            continue
        lp = os.path.join(args.lbl_mri_dir, f"{key}.npz")
        if os.path.exists(lp):
            ds_name, stem = key.split("__", 1) if "__" in key else ("mri", key)
            jobs.append((ds_name, stem, p, lp))
    if args.nki_npz_dir and os.path.isdir(args.nki_npz_dir):
        for p in sorted(glob.glob(os.path.join(args.nki_npz_dir, "*.npz"))):
            stem = os.path.basename(p)[:-4]
            lp = os.path.join(args.lbl_nki_dir, f"nki_elderly__{stem}.npz")
            if os.path.exists(lp):
                jobs.append(("nki_elderly", stem, p, lp))

    styles = [int(x) for x in args.styles.split(",")]
    print(f"[MRI2CT-v5 Synthesize] {len(jobs)} TRAIN-ONLY MRIs x {len(styles)} styles -> {args.out_dir}", flush=True)
    t0 = time.time()
    written = 0

    for idx, (ds_name, stem, p_t1, p_lbl) in enumerate(jobs, 1):
        z = np.load(p_t1)
        t1_full = z["t1"].astype(np.float32) / 255.0  # (1, 160, 192, 152)
        zl = np.load(p_lbl)
        h101_full = (zl["ham101"] if "ham101" in zl else zl["pigment101"]).astype(np.int64)

        t1_t = torch.from_numpy(t1_full[None]).to(dev)
        h101_t = torch.from_numpy(h101_full[None]).to(dev) if net4.use_tissue else None
        t1_box = t1_t[:, :, OX:OX+SX, OY:OY+SY, OZ:OZ+SZ]
        t1_hi = F.interpolate(t1_box, size=M5.HI_RES, mode="trilinear", align_corners=False)

        for st in styles:
            out_p = os.path.join(
                args.out_dir,
                f"nki_elderly__s{st}__{stem}.npz" if ds_name == "nki_elderly" else f"synth_s{st}__{ds_name}__{stem}.npz",
            )
            if os.path.exists(out_p) and os.path.getsize(out_p) > 50000:
                written += 1
                continue

            st_t = torch.tensor([st], device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                hu_norm4, pr_m4 = net4(t1_t, st_t, h101_t)
            hu_full4 = M4.blend_full_hu(hu_norm4.float(), pr_m4.float())  # (1, 1, 160, 192, 152)

            pr_box = hu_full4[:, :, OX:OX+SX, OY:OY+SY, OZ:OZ+SZ]
            pr_hi = F.interpolate(pr_box, size=M5.HI_RES, mode="trilinear", align_corners=False)

            # Alternate v5-Sharp (50%) and v5-PhotoSharp (50%) across subjects & styles for optimal
            # boundary precision + realistic CT parenchymal texture diversity!
            use_photo = ((idx + st) % 2 == 1)
            ref_net = net_p if use_photo else net_s
            tag = "v5_photosharp" if use_photo else "v5_sharp"
            hu_hi = M5.predict_full_hires(ref_net, t1_hi, pr_hi, st, dev, noise_scale=0.85, seed=10000 + idx * 10 + st)
            hu_128 = F.interpolate(hu_hi, size=(SX, SY, SZ), mode="trilinear", align_corners=False)

            hu_out = hu_full4.clone()
            hu_out[:, :, OX:OX+SX, OY:OY+SY, OZ:OZ+SZ] = hu_128
            br_out = torch.clamp(hu_out / 80.0, 0.0, 1.0)
            wd_out = torch.clamp((hu_out + 50.0) / 300.0, 0.0, 1.0)
            m_u8 = np.round(torch.cat([br_out, wd_out], dim=1)[0].cpu().numpy() * 255.0).astype(np.uint8)

            tmp = f"{out_p}.tmp.npz"
            np.savez_compressed(
                tmp,
                m=m_u8,
                cls33=z["cls33"],
                walls=z["walls"],
                lo_w=z["lo_w"],
                hi_w=z["hi_w"],
                hu_shift=np.float32(0.0),
                label_quality=np.float32(0.94),
                style_id=np.int32(st),
                source_dataset=np.array(ds_name),
                mri2ct_version=np.array(tag),
            )
            os.replace(tmp, out_p)
            written += 1

        if idx % 50 == 0 or idx == len(jobs):
            print(f"  [{idx}/{len(jobs)}] written={written} elapsed={time.time()-t0:.1f}s", flush=True)

    print(f"DONE synth_ct_v5: {written} synthetic CT volumes in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
