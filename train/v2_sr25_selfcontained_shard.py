import os, sys, glob, json, time, subprocess
import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.abspath("tools/m1"))
from pigment_cuda_runtime import find_ic_box

sid = int(sys.argv[1])
nsh = int(sys.argv[2])
IN_DIR = "data/datasets_v2/synthrad2025/paired_nifti"
CROP_IN = "data/datasets_v2/synthrad2025/sseg_crop_in"
CROP_OUT = "data/datasets_v2/synthrad2025/sseg_crop_out"
FULL_OUT = "data/datasets_v2/synthrad2025/synthseg"
SHARD_DIR = "data/datasets_v2/synthrad2025/sseg_shards"
for d in [CROP_IN, CROP_OUT, FULL_OUT, SHARD_DIR]:
    os.makedirs(d, exist_ok=True)

cts = sorted(glob.glob(os.path.join(IN_DIR, "*_ct.nii.gz")))
mine = [p for i, p in enumerate(cts) if i % nsh == sid]
PAD_MM = 45.0

t0 = time.time()
meta = {}
in_list, out_list = [], []
for ct_path in mine:
    cid = os.path.basename(ct_path).replace("_ct.nii.gz", "")
    mr_path = ct_path.replace("_ct.nii.gz", "_mr.nii.gz")
    crop_mr_p = os.path.abspath(os.path.join(CROP_IN, f"{cid}_mr.nii.gz"))
    crop_seg_p = os.path.abspath(os.path.join(CROP_OUT, f"{cid}_synthseg.nii.gz"))
    full_seg_p = os.path.abspath(os.path.join(FULL_OUT, f"{cid}_synthseg.nii.gz"))

    ct_img = nib.load(ct_path)
    mr_img = nib.load(mr_path)
    A = ct_img.affine.astype(np.float64)
    sp = np.sqrt((A[:3, :3] ** 2).sum(axis=0))
    shape = ct_img.shape[:3]
    ct_d = np.asarray(ct_img.dataobj, dtype=np.float32)

    has_ic = False
    ic_lo, ic_hi = None, None
    try:
        lo_w, hi_w = find_ic_box(ct_d, A, sp)
        has_ic = True
        ic_lo = [round(float(x), 2) for x in lo_w]
        ic_hi = [round(float(x), 2) for x in hi_w]
        corners_w = np.array([
            [lo_w[0] - PAD_MM, lo_w[1] - PAD_MM, lo_w[2] - PAD_MM, 1.0],
            [hi_w[0] + PAD_MM, hi_w[1] + PAD_MM, hi_w[2] + PAD_MM, 1.0],
        ])
        ijk = (np.linalg.inv(A) @ corners_w.T)[:3].T
        lo_i = np.floor(ijk.min(axis=0)).astype(int)
        hi_i = np.ceil(ijk.max(axis=0)).astype(int) + 1
    except Exception:
        z_span = int(np.ceil(240.0 / sp[2]))
        z0 = max(0, shape[2] - z_span)
        bone_top = ct_d[:, :, z0:] > 300.0
        if bone_top.sum() > 100:
            coords = np.argwhere(bone_top)
            cx, cy = coords[:, 0].mean(), coords[:, 1].mean()
        else:
            cx, cy = shape[0] / 2.0, shape[1] / 2.0
        rx, ry = int(np.ceil(135.0 / sp[0])), int(np.ceil(145.0 / sp[1]))
        lo_i = np.array([int(cx - rx), int(cy - ry), z0])
        hi_i = np.array([int(cx + rx), int(cy + ry), shape[2]])

    lo_i = np.maximum(lo_i, 0)
    hi_i = np.minimum(hi_i, np.array(shape))
    x0, y0, z0 = int(lo_i[0]), int(lo_i[1]), int(lo_i[2])
    x1, y1, z1 = int(hi_i[0]), int(hi_i[1]), int(hi_i[2])

    if not (os.path.exists(crop_mr_p) and os.path.getsize(crop_mr_p) > 1000):
        mr_d = np.asarray(mr_img.dataobj, dtype=np.float32)[x0:x1, y0:y1, z0:z1]
        A_crop = A.copy()
        A_crop[:3, 3] = A[:3, 3] + A[:3, :3] @ np.array([x0, y0, z0], dtype=np.float64)
        nib.save(nib.Nifti1Image(mr_d, A_crop), crop_mr_p)

    meta[cid] = {
        "case_id": cid, "orig_shape": list(shape),
        "crop_slices": [[x0, x1], [y0, y1], [z0, z1]],
        "crop_shape": [x1 - x0, y1 - y0, z1 - z0],
        "has_ic_box": has_ic, "ic_lo_w": ic_lo, "ic_hi_w": ic_hi,
        "spacing": [round(float(s), 3) for s in sp],
    }
    if not (os.path.exists(full_seg_p) and os.path.getsize(full_seg_p) > 1000):
        in_list.append(crop_mr_p)
        out_list.append(crop_seg_p)

meta_p = os.path.join(SHARD_DIR, f"crop_boxes_s{sid}.json")
with open(meta_p, "w") as f:
    json.dump(meta, f, indent=2)

n_ic = sum(1 for v in meta.values() if v["has_ic_box"])
print(f"[Shard {sid}/{nsh}] Cropped {len(mine)} MRIs in {time.time()-t0:.1f}s (has_ic_box={n_ic}/{len(mine)}), to_synthseg={len(in_list)}", flush=True)

in_txt = os.path.join(SHARD_DIR, f"in_{sid}.txt")
out_txt = os.path.join(SHARD_DIR, f"out_{sid}.txt")
with open(in_txt, "w") as f:
    for x in in_list: f.write(x + "\n")
with open(out_txt, "w") as f:
    for x in out_list: f.write(x + "\n")
