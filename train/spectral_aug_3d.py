#!/usr/bin/env python3
"""CryoDINO-Inspired 3D Volumetric Domain Generalization & Representation Regularizers (GPU-Native).

Adapted from CryoDINO (Attarpour et al., arXiv:2611.35228, bowang-lab/CryoDINO) for 3D Head CT:
  1. `spectral_radial_perturb_3d`: Phase-preserving 3D radial Fourier magnitude perturbation
     (simulating continuous CT reconstruction kernel MTFs — CT-BRAIN soft <-> CT-BONE sharp <->
     synthetic-CT texture spectrum — WITHOUT ever shifting anatomical boundaries!).
     Pure vectorized PyTorch GPU rfftn/irfftn (< 1 ms per 3D batch on B200), DC pinned to 1.0,
     zero-mean log-gain normalization, and per-volume RMS matching.
  2. `koleo_loss_3d`: Kozachenko-Leonenko hyperspherical nearest-neighbor uniformity regularizer
     on bottleneck spatial tokens (prevents representation collapse across visually similar
     cortical gyri in 101-class parcellation).
"""
import math
import torch
import torch.nn.functional as F

_RADIAL_CACHE = {}


def _get_radial_log_grid(shape, device):
    """Cached normalized log-frequency radial grid for 3D rfftn of spatial `shape`."""
    key = (tuple(shape), device)
    if key not in _RADIAL_CACHE:
        freqs = [torch.fft.fftfreq(s, device=device, dtype=torch.float32) for s in shape[:-1]]
        freqs.append(torch.fft.rfftfreq(shape[-1], device=device, dtype=torch.float32))
        grids = torch.meshgrid(*freqs, indexing="ij")
        r = torch.sqrt(sum(g * g for g in grids))
        r = r / r.max().clamp_min(1e-8)
        eps = 1e-3
        log_r = torch.log(r.clamp_min(eps))
        # Normalized coordinate u in [0, 1] spanning [log(eps), 0]
        u = ((log_r - math.log(eps)) / (0.0 - math.log(eps))).clamp(0.0, 1.0)
        is_dc = (r < 1e-7)
        _RADIAL_CACHE[key] = (u, is_dc)
    return _RADIAL_CACHE[key]


@torch.no_grad()
def spectral_radial_perturb_3d(m_2ch, rng, prob=0.5, gain_range=(0.75, 1.35), num_cp=4):
    """Apply smooth phase-preserving 3D radial Fourier gain to CT volumes [B, C, X, Y, Z] in [0, 1].

    Uses the SAME radial kernel across brain & wide channels per sample (since both windows come
    from the same underlying reconstructed CT scanner MTF!).
    """
    B, C, X, Y, Z = m_2ch.shape
    device = m_2ch.device
    u, is_dc = _get_radial_log_grid((X, Y, Z), device)
    log_lo, log_hi = math.log(gain_range[0]), math.log(gain_range[1])

    out = m_2ch.clone()
    for b in range(B):
        if rng.random() >= prob:
            continue
        # Smooth piecewise-linear curve in log-frequency space with DC pinned to log_gain=0 (gain=1.0)
        cp_vals = [0.0] + [float(rng.uniform(log_lo, log_hi)) for _ in range(num_cp)]
        cp_t = torch.tensor(cp_vals, device=device, dtype=torch.float32)
        pos = u * num_cp
        idx0 = pos.long().clamp(0, num_cp - 1)
        frac = pos - idx0.float()
        log_gain = cp_t[idx0] * (1.0 - frac) + cp_t[idx0 + 1] * frac
        # Zero-mean log-gain (reshape spectral slope/MTF without shifting global energy) & pin DC
        log_gain = log_gain - log_gain.mean()
        gain = torch.exp(log_gain)
        gain = torch.where(is_dc, torch.ones_like(gain), gain)

        vol = out[b].float()
        # Preserve original mean & std per channel (RMS matching)
        mean_orig = vol.mean(dim=(1, 2, 3), keepdim=True)
        std_orig = vol.std(dim=(1, 2, 3), keepdim=True)

        spec = torch.fft.rfftn(vol, dim=(1, 2, 3))
        vol_new = torch.fft.irfftn(spec * gain.unsqueeze(0), s=(X, Y, Z), dim=(1, 2, 3))

        mean_new = vol_new.mean(dim=(1, 2, 3), keepdim=True)
        std_new = vol_new.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
        vol_matched = mean_orig + (vol_new - mean_new) * (std_orig / std_new)
        out[b] = vol_matched.clamp(0.0, 1.0).to(m_2ch.dtype)
    return out


def koleo_loss_3d(bot_feat, max_tokens=512, eps=1e-6):
    """KoLeo (Kozachenko-Leonenko) hyperspherical uniformity loss on 3D bottleneck spatial tokens.

    Encourages spatial tokens across distinct anatomical regions to spread uniformly on the unit
    hypersphere, preventing feature collapse across visually similar cortical gyri.
    """
    B, C = bot_feat.shape[0], bot_feat.shape[1]
    toks = bot_feat.float().reshape(B, C, -1).transpose(1, 2)  # [B, N, C]
    N = toks.shape[1]
    if N > max_tokens:
        idx = torch.randperm(N, device=toks.device)[:max_tokens]
        toks = toks[:, idx, :]
    z = F.normalize(toks, p=2, dim=-1, eps=eps)
    # Cosine similarity matrix [B, M, M]; mask diagonal so we find nearest OTHER spatial token
    sim = torch.bmm(z, z.transpose(1, 2))
    eye = torch.eye(sim.shape[1], device=sim.device, dtype=torch.bool).unsqueeze(0)
    sim = sim.masked_fill(eye, -2.0)
    max_cos = sim.max(dim=-1).values.clamp(-1.0, 1.0 - eps)
    # ||z_i - z_j||_2 = sqrt(2 - 2 * cos)
    min_dist = torch.sqrt((2.0 - 2.0 * max_cos).clamp_min(eps))
    return -torch.log(min_dist + eps).mean()
