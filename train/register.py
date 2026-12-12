"""Rigid (6-dof) registration of one CT onto another CT of the same subject, in world mm.

Works directly with NIfTI affines (including sheared/gantry-tilted ones), so a label map
drawn on the moving scan can be resampled onto the fixed scan's grid.
Metric: normalised cross-correlation of HU clipped to [-100, 1300] (skull + brain),
sampled on a coarse grid of the fixed scan's head region. Powell optimiser, coarse->fine.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize


def euler(p):
    rx, ry, rz, tx, ty, tz = p
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    R = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) \
        @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [tx, ty, tz]
    return T


def register(fix, A_fix, mov, A_mov, fix_mask, step_mm=(4.0, 2.0)):
    """Return 4x4 T (world->world) such that mov(inv(A_mov) @ T @ x) ~ fix(x)."""
    clip = lambda a: np.clip(a, -100, 1300).astype(np.float32)
    movc = clip(mov)
    # centre of rotation = centroid of the fixed mask in world
    ijk = np.argwhere(fix_mask)
    c = (A_fix @ np.c_[ijk.mean(0)[None], 1].T)[:3, 0]
    # initial translation: centroid of thresholded head in each scan
    def head_centroid(a, A):
        ii = np.argwhere(a > 300)[::20]          # bone (+ dense contrast)
        w = (A @ np.c_[ii, np.ones(len(ii))].T)[:3]
        cap = w[:, w[2] > w[2].max() - 70]          # skull cap: top 70 mm
        return cap.mean(1)
    p = np.zeros(6)
    best = None
    for step in step_mm:
        sp = np.sqrt((A_fix[:3, :3] ** 2).sum(0))
        stride = np.maximum(1, np.round(step / sp)).astype(int)
        sub = fix_mask[::stride[0], ::stride[1], ::stride[2]]
        pts = np.argwhere(sub) * stride
        w = np.c_[pts, np.ones(len(pts))].T
        xw = A_fix @ w
        f = clip(fix[pts[:, 0], pts[:, 1], pts[:, 2]])
        Cinv = np.linalg.inv(A_mov)
        Tc = np.eye(4); Tc[:3, 3] = c
        def cost(q):
            T = Tc @ euler(q) @ np.linalg.inv(Tc)
            vox = (Cinv @ T @ xw)[:3]
            m = ndi.map_coordinates(movc, vox, order=1, cval=np.nan)
            ok = ~np.isnan(m)
            if ok.sum() < 0.3 * len(m):
                return 1.0
            a, b = f[ok] - f[ok].mean(), m[ok] - m[ok].mean()
            return -float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))
        if best is None:
            # coarse translation search from head-centroid difference
            d = head_centroid(fix, A_fix) - head_centroid(mov, A_mov)
            cands = [np.r_[0, 0, 0, -d] + np.r_[0, 0, 0, 0, 0, dz] for dz in range(-60, 61, 10)]
            p = min(cands, key=cost)
        r = minimize(cost, p, method='Powell', options={'xtol': 1e-3, 'ftol': 1e-5, 'maxfev': 4000})
        p, best = r.x, r.fun
    T = Tc @ euler(p) @ np.linalg.inv(Tc)
    return T, best, p
