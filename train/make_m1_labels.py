#!/usr/bin/env python3
"""Build precentral-gyrus (M1) label maps for the ISLES'24 scans in web/data.

Visualisation aid only, not a clinical annotation.

  NCCT: landmark-guided segmentation from tools/m1/annotations/<scan>.json (segment_m1.py).
  CTA : the same subject's NCCT labels, rigidly registered NCCT->CTA (register.py) and
        resampled (linear interpolation of each label's indicator, threshold 0.5).

Writes web/data/<scan>_labels_m1.nii.gz: uint8, same grid, affine, qform/sform and
on-disk voxel order as <scan>.nii.gz; 0 = background, ids from web/labels.json
(precentral gyrus left = 3, right = 4). Run: python3 tools/m1/make_m1_labels.py
Requires numpy, scipy, scikit-image, nibabel.
"""
import json, os, sys
import numpy as np, nibabel as nib
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from segment_m1 import segment
from register import register

DATA = os.path.join(HERE, '..', '..', 'web', 'data')
IDS = {'L': 3, 'R': 4}
SUBJECTS = ['0188', '0189']


def intracranial(v):
    skull = ndi.binary_closing(v > 180, iterations=2)
    filled = np.stack([ndi.binary_fill_holes(skull[:, :, z]) for z in range(v.shape[2])], 2)
    ic = filled & ~skull & (v > -50) & (v < 120)
    lab, n = ndi.label(ic)
    return lab == 1 + np.argmax(ndi.sum(ic, lab, range(1, n + 1))) if n else ic


def to_ras_flips(A):
    """Axes to flip so on-disk voxel order becomes canonical RAS+ (scans here are axis-aligned)."""
    codes = nib.aff2axcodes(A)
    assert [c in 'LR' for c in codes] == [True, False, False] and codes[1] in 'AP' and codes[2] in 'SI', codes
    return [a for a, c in enumerate(codes) if c in 'LPI']


def save_like(img, data, path):
    h = img.header.copy()
    h.set_data_dtype(np.uint8)
    h['scl_slope'], h['scl_inter'] = 1, 0
    h['cal_min'], h['cal_max'] = 0, max(IDS.values())
    out = nib.Nifti1Image(data.astype(np.uint8), None, header=h)
    out.set_qform(img.get_qform(), int(img.header['qform_code']))
    out.set_sform(img.get_sform(), int(img.header['sform_code']))
    nib.save(out, path)


def ncct_labels(scan):
    img = nib.load(os.path.join(DATA, scan + '.nii.gz'))
    v = np.asarray(img.dataobj, np.float32)
    flips = to_ras_flips(img.affine)
    ras = np.flip(v, flips) if flips else v
    ann = json.load(open(os.path.join(HERE, 'annotations', scan + '.json')))
    ann = {k: a for k, a in ann.items() if k in IDS}
    m, _ = segment(ras, np.array(img.header.get_zooms()[:3], float), intracranial(ras), ann, IDS)
    m = np.flip(m, flips) if flips else m
    save_like(img, m, os.path.join(DATA, scan + '_labels_m1.nii.gz'))
    return img, v, m


def transfer(src_img, src_v, src_lab, dst_scan):
    dst = nib.load(os.path.join(DATA, dst_scan + '.nii.gz'))
    dv = np.asarray(dst.dataobj, np.float32)
    ic = intracranial(dv)
    mask = ndi.binary_dilation(ic, iterations=8)
    T, cost, p = register(dv, dst.affine, src_v, src_img.affine, mask)
    out = np.zeros(dv.shape, np.uint8)
    # bounding box of the labels in destination voxels
    ijk = np.argwhere(src_lab > 0)
    w = src_img.affine @ np.c_[ijk, np.ones(len(ijk))].T
    d = (np.linalg.inv(dst.affine) @ np.linalg.inv(T) @ w)[:3]
    lo = np.maximum(np.floor(d.min(1)).astype(int) - 3, 0)
    hi = np.minimum(np.ceil(d.max(1)).astype(int) + 4, dv.shape)
    g = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 3)
    src_vox = (np.linalg.inv(src_img.affine) @ T @ dst.affine @ np.c_[g, np.ones(len(g))].T)[:3]
    best = np.zeros(len(g), np.float32)
    for lab in IDS.values():
        f = ndi.map_coordinates((src_lab == lab).astype(np.float32), src_vox, order=1, cval=0)
        sel = (f >= 0.5) & (f > best)
        out[g[sel, 0], g[sel, 1], g[sel, 2]] = lab
        best = np.maximum(best, f)
    save_like(dst, out, os.path.join(DATA, dst_scan + '_labels_m1.nii.gz'))
    return -cost, p


if __name__ == '__main__':
    for s in SUBJECTS:
        ncct, cta = f'sub-stroke{s}_ses-01_ncct', f'sub-stroke{s}_ses-01_cta'
        img, v, m = ncct_labels(ncct)
        print(ncct, {k: int((m == i).sum()) for k, i in IDS.items()})
        ncc, p = transfer(img, v, m, cta)
        print(cta, 'NCCT->CTA rigid NCC %.3f, rot(rad) %s, trans(mm) %s' % (ncc, np.round(p[:3], 3), np.round(p[3:], 1)))
