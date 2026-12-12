import os, sys, glob, json, time
from concurrent.futures import ThreadPoolExecutor
import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.abspath("tools/m1"))
from pigment_cuda_runtime import find_ic_box

IN_DIR = "data/datasets_v2/synthrad2025/paired_nifti"
CROP_DIR = "data/datasets_v2/synthrad2025/sseg_crop_in"
META_PATH = "data/datasets_v2/synthrad2025/crop_boxes.json"
os.makedirs(CROP_DIR, exist_ok=True)

cts = sorted(glob.glob(os.path.join(IN_DIR, "*_ct.nii.gz")))
PAD_MM = 45.0

def process_one(ct_path):
    cid = os.path.basename(ct_path).replace("_ct.nii.gz", "")
    mr_path = ct_path.replace("_ct.nii.gz", "_mr.nii.gz")
    out_mr = os.path.join(CROP_DIR, f"{cid}_mr.nii.gz")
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
        A_inv = np.linalg.inv(A)
        ijk = (A_inv @ corners_w.T)[:3].T
        lo_i = np.floor(ijk.min(axis=0)).astype(int)
        hi_i = np.ceil(ijk.max(axis=0)).astype(int) + 1
    except Exception as e:
        # Fallback: superior 240mm of volume, centered 260x280mm XY around bone centroid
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

    mr_d = np.asarray(mr_img.dataobj, dtype=np.float32)[x0:x1, y0:y1, z0:z1]
    A_crop = A.copy()
    A_crop[:3, 3] = A[:3, 3] + A[:3, :3] @ np.array([x0, y0, z0], dtype=np.float64)
    out_img = nib.Nifti1Image(mr_d, A_crop)
    nib.save(out_img, out_mr)

    ext_mm = [round(float((hi_i[k] - lo_i[k]) * sp[k]), 1) for k in range(3)]
    return cid, {
        "case_id": cid,
        "orig_shape": list(shape),
        "crop_slices": [[x0, x1], [y0, y1], [z0, z1]],
        "crop_shape": list(mr_d.shape),
        "crop_ext_mm": ext_mm,
        "has_ic_box": has_ic,
        "ic_lo_w": ic_lo,
        "ic_hi_w": ic_hi,
        "spacing": [round(float(s), 3) for s in sp],
    }

t0 = time.time()
meta = {}
with ThreadPoolExecutor(max_workers=12) as ex:
    for cid, info in ex.map(process_one, cts):
        meta[cid] = info

with open(META_PATH, "w") as f:
    json.dump(meta, f, indent=2)

n_ic = sum(1 for v in meta.values() if v["has_ic_box"])
avg_vox = np.mean([np.prod(v["crop_shape"]) for v in meta.values()]) / 1e6
print(f"Cropped {len(meta)} SynthRAD2025 MRIs in {time.time()-t0:.1f}s | has_ic_box={n_ic}/{len(meta)} | avg_crop={avg_vox:.2f}M vox")
