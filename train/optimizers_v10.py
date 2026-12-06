#!/usr/bin/env python3
"""Frontier PyTorch Optimizers for 3D Medical Vision (v10):
  1. Muon3D (Newton-Schulz Orthogonalized Momentum for 5D Conv3d & 2D Linear + Aux AdamW):
       - Flattens Conv3d [C_out, C_in, kD, kH, kW] -> [C_out, C_in * k^3] (and Linear [out, in])
       - Runs 5-step quintic Newton-Schulz polar orthogonalization in bf16 (Keller Jordan / Moonlight)
       - Applies exact muP-compatible RMS-to-RMS aspect-ratio scaling: 0.2 * sqrt(max(out, in))
         so optimal LR transfers cleanly across width multipliers (0.5x -> 1.0x -> 1.5x -> 2.0x)!
       - Routes stem, readout head, 1D norms/biases, and depthwise convs (C_in==1) to Aux AdamW.
  2. SOAP (Shampoo with Adam in the Kronecker Preconditioner Eigenbasis, Vyas et al. 2024):
       - Reshapes Conv3d [C_out, C_in, kD, kH, kW] -> 2D matrix [C_out, C_in * k^3]
       - Maintains exponential moving Kronecker covariance factors L = G G^T and R = G^T G
         (capped at max_precond_dim so giant layers stay fast & memory-bounded)
       - Periodically updates eigenvectors Q_L, Q_R via QR / eigh and applies Adam moments
         directly inside the rotated eigenbasis!
       - Falls back cleanly to AdamW for 1D biases/norms & depthwise convs.
"""
import math
import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz iteration computing the approximate polar factor U V^T of 2D G."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


@torch.no_grad()
def zeropower_via_polar_express(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Polar Express minimax 5-step polar decomposition in bf16 (Amsel et al. 2025)."""
    assert G.ndim == 2
    # Optimal minimax degree-5 coefficients across iterations 1..5 (tighter convergence than fixed NS)
    coeffs = (
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    )
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() * 1.02 + 1e-7)
    for a, b, c in coeffs[:steps]:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon3D(Optimizer):
    """Hybrid Muon / NorMuon (Conv3d + Linear hidden matrices) + Aux AdamW (stem/head/norms/biases/dw)."""

    def __init__(
        self,
        param_groups,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        adam_lr: float = 1e-3,
        adam_betas=(0.9, 0.95),
        adam_eps: float = 1e-8,
        polar_express: bool = False,
        row_norm: bool = False,
        row_beta2: float = 0.95,
        cautious_wd: bool = False,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            adam_lr=adam_lr,
            adam_betas=adam_betas,
            adam_eps=adam_eps,
            polar_express=polar_express,
            row_norm=row_norm,
            row_beta2=row_beta2,
            cautious_wd=cautious_wd,
            use_muon=False,
            lr_mult=1.0,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = group.get("use_muon", False)
            wd = group["weight_decay"]
            lr_mult = group.get("lr_mult", 1.0)

            if use_muon:
                lr = group["lr"] * lr_mult
                beta = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.ndim < 2:
                        continue
                    state = self.state[p]
                    if "buf" not in state:
                        state["buf"] = torch.zeros_like(g)
                    buf = state["buf"]
                    buf.mul_(beta).add_(g)
                    upd = g.add(buf, alpha=beta) if nesterov else buf
                    # Flatten Conv3d [C_out, C_in, kD, kH, kW] -> [C_out, C_in * k^3]
                    orig_shape = upd.shape
                    mat = upd.reshape(orig_shape[0], -1)
                    if group.get("polar_express", False):
                        ortho = zeropower_via_polar_express(mat, steps=ns_steps)
                    else:
                        ortho = zeropower_via_newtonschulz5(mat, steps=ns_steps)
                    if group.get("row_norm", False):
                        # NorMuon: neuron/output-channel second-moment normalization preserving exact muP norm!
                        rb2 = group.get("row_beta2", 0.95)
                        row_sq = ortho.float().pow(2).mean(dim=1, keepdim=True)
                        if "v_row" not in state:
                            state["v_row"] = row_sq.clone()
                        else:
                            state["v_row"].mul_(rb2).add_(row_sq, alpha=1.0 - rb2)
                        raw_norm = ortho.float().norm().clamp_min(1e-8)
                        o_n = ortho.float() / (state["v_row"].sqrt() + 1e-6)
                        o_n.mul_(raw_norm / o_n.norm().clamp_min(1e-8))
                        ortho = o_n.to(ortho.dtype)
                    # Moonlight RMS-to-RMS scaling: 0.2 * sqrt(max(fan_out, fan_in))
                    # Makes update RMS invariant to matrix aspect ratio & width (muP-compatible!)
                    scale = 0.2 * math.sqrt(max(mat.shape[0], mat.shape[1]))
                    ortho = ortho.reshape(orig_shape)
                    if wd > 0.0:
                        if group.get("cautious_wd", False):
                            # Cautious Weight Decay: only decay params aligned with update sign!
                            mask = (ortho * p >= 0).to(p.dtype)
                            p.add_(p * mask, alpha=-lr * wd)
                        else:
                            p.mul_(1.0 - lr * wd)
                    p.add_(ortho, alpha=-lr * scale)
            else:
                lr = group.get("adam_lr", group["lr"]) * lr_mult
                b1, b2 = group["adam_betas"]
                eps = group["adam_eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["m"] = torch.zeros_like(g)
                        state["v"] = torch.zeros_like(g)
                    state["step"] += 1
                    t = state["step"]
                    m, v = state["m"], state["v"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** t
                    bc2 = 1.0 - b2 ** t
                    if wd > 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    step_sz = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(m, denom, value=-step_sz)
        return loss


class SOAP3D(Optimizer):
    """SOAP (Shampoo with Adam in Kronecker Eigenbasis) adapted cleanly for 5D Conv3d + 2D Linear."""

    def __init__(
        self,
        param_groups,
        lr: float = 2e-3,
        betas=(0.95, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        precondition_frequency: int = 10,
        max_precond_dim: int = 1024,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            shampoo_beta=shampoo_beta,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            max_precond_dim=max_precond_dim,
            use_soap=False,
            lr_mult=1.0,
        )
        super().__init__(param_groups, defaults)

    @staticmethod
    def _update_eigh(cov: torch.Tensor, prev_q: torch.Tensor | None):
        """Stable eigendecomposition of symmetric PSD covariance factor (float32)."""
        c32 = cov.float()
        c32 = 0.5 * (c32 + c32.T)
        # Small Tikhonov damping for numerical stability
        diag_mean = c32.diagonal().abs().mean().clamp(min=1e-8)
        c32.diagonal().add_(1e-6 * diag_mean)
        try:
            _, Q = torch.linalg.eigh(c32)
            return Q.to(cov.dtype)
        except Exception:
            return prev_q if prev_q is not None else torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"] * group.get("lr_mult", 1.0)
            b1, b2 = group["betas"]
            sb = group["shampoo_beta"]
            eps = group["eps"]
            wd = group["weight_decay"]
            freq = group["precondition_frequency"]
            max_dim = group["max_precond_dim"]
            use_soap = group.get("use_soap", False)

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                state["step"] += 1
                t = state["step"]

                if (not use_soap) or g.ndim < 2:
                    if "m" not in state:
                        state["m"] = torch.zeros_like(g)
                        state["v"] = torch.zeros_like(g)
                    m, v = state["m"], state["v"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1, bc2 = 1.0 - b1 ** t, 1.0 - b2 ** t
                    if wd > 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    upd = (m / bc1) / ((v / bc2).sqrt() + eps)
                    p.add_(upd.to(p.dtype), alpha=-lr)
                    continue

                # Matrix view: [C_out, C_in * k^3]
                orig_shape = g.shape
                M = g.reshape(orig_shape[0], -1)
                r, c = M.shape
                use_L = (1 < r <= max_dim)
                use_R = (1 < c <= max_dim)

                if "m" not in state:
                    state["m"] = torch.zeros_like(M)
                    state["v_rot"] = torch.zeros_like(M)
                    if use_L:
                        state["L"] = torch.zeros((r, r), device=M.device, dtype=torch.float32)
                        state["QL"] = torch.eye(r, device=M.device, dtype=torch.float32)
                    if use_R:
                        state["R"] = torch.zeros((c, c), device=M.device, dtype=torch.float32)
                        state["QR"] = torch.eye(c, device=M.device, dtype=torch.float32)

                # Update Kronecker factors
                if use_L:
                    state["L"].mul_(sb).addmm_(M, M.T, beta=1.0, alpha=1.0 - sb)
                if use_R:
                    state["R"].mul_(sb).addmm_(M.T, M, beta=1.0, alpha=1.0 - sb)

                # Recompute eigenbasis every `freq` steps (and at step 1)
                if t == 1 or (t % freq == 0):
                    if use_L:
                        state["QL"] = self._update_eigh(state["L"], state["QL"])
                    if use_R:
                        state["QR"] = self._update_eigh(state["R"], state["QR"])

                # Update first moment in original basis; rotate both G and M into eigenbasis!
                m = state["m"]
                m.mul_(b1).add_(M, alpha=1.0 - b1)

                G_rot = M
                M_rot = m
                if use_L:
                    QL = state["QL"]
                    G_rot = QL.T @ G_rot
                    M_rot = QL.T @ M_rot
                if use_R:
                    QR = state["QR"]
                    G_rot = G_rot @ QR
                    M_rot = M_rot @ QR

                v_rot = state["v_rot"]
                v_rot.mul_(b2).addcmul_(G_rot, G_rot, value=1.0 - b2)
                bc1, bc2 = 1.0 - b1 ** t, 1.0 - b2 ** t
                step_rot = (M_rot / bc1) / ((v_rot / bc2).sqrt() + eps)

                # Project preconditioned update back to original parameter basis
                upd = step_rot
                if use_L:
                    upd = state["QL"] @ upd
                if use_R:
                    upd = upd @ state["QR"].T

                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.reshape(orig_shape).to(p.dtype), alpha=-lr)
        return loss


def build_v10_optimizer(model, opt_name: str, lr: float, weight_decay: float = 0.01, width_mult: float = 1.0, use_mup: bool = True):
    """Build AdamW, Muon3D, or SOAP3D with exact muP parameter-group routing!

    muP rules (Yang et al. 2022 + Moonlight Muon):
      - Input stem & biases/norms: width-invariant LR (lr_mult = 1.0)
      - Readout head (final 1x1x1 logits/wall/ds convs): LR scaled by 1 / width_mult
      - Hidden matrices:
          * AdamW / SOAP3D: LR scaled by 1 / width_mult under muP
          * Muon3D: built-in spectral RMS scaling `0.2 * sqrt(max(out, in))` -> base LR invariant!
    """
    hidden_mat, stem_params, head_params, norm_bias = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = any(k in name for k in ("out_head", "ds_heads", "wall_head", "final"))
        is_stem = name.startswith("stem.")
        # Depthwise convs have shape [C, 1, k, k, k] -> treat as 1D/vector-like (not dense matrix)
        is_dw = (p.ndim == 5 and p.shape[1] == 1)
        if p.ndim < 2 or is_dw:
            norm_bias.append(p)
        elif is_head:
            head_params.append(p)
        elif is_stem:
            stem_params.append(p)
        else:
            hidden_mat.append(p)

    wm = max(float(width_mult), 0.25)
    mup_inv = (1.0 / wm) if use_mup else 1.0

    if opt_name == "adamw":
        groups = [
            {"params": hidden_mat, "lr": lr * mup_inv, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr * mup_inv, "weight_decay": weight_decay},
            {"params": stem_params, "lr": lr, "weight_decay": weight_decay},
            {"params": norm_bias, "lr": lr, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    if opt_name in ("muon", "normuon", "muon_pe"):
        # Muon / NorMuon uses higher base LR (~0.008-0.02) on hidden orthogonalized matrices & ~1e-3 on Aux AdamW
        aux_lr = lr * 0.08  # e.g. lr=0.015 -> aux_lr=1.2e-3
        # Keep rock-solid Newton-Schulz5 for normuon (Polar Express bf16 high-coeff cancellation overflows on Conv3d)
        use_pe = (opt_name == "muon_pe")
        use_rn = (opt_name == "normuon")
        use_cwd = (opt_name == "normuon")
        groups = [
            {"params": hidden_mat, "use_muon": True, "lr": lr, "lr_mult": 1.0, "weight_decay": weight_decay},
            {"params": head_params, "use_muon": False, "adam_lr": aux_lr, "lr_mult": mup_inv, "weight_decay": weight_decay},
            {"params": stem_params, "use_muon": False, "adam_lr": aux_lr, "lr_mult": 1.0, "weight_decay": weight_decay},
            {"params": norm_bias, "use_muon": False, "adam_lr": aux_lr, "lr_mult": 1.0, "weight_decay": 0.0},
        ]
        return Muon3D(
            groups, lr=lr, adam_lr=aux_lr, weight_decay=weight_decay,
            polar_express=use_pe, row_norm=use_rn, cautious_wd=use_cwd,
        )

    if opt_name == "soap":
        groups = [
            {"params": hidden_mat, "use_soap": True, "lr": lr, "lr_mult": mup_inv, "weight_decay": weight_decay},
            {"params": head_params, "use_soap": False, "lr": lr * 0.5, "lr_mult": mup_inv, "weight_decay": weight_decay},
            {"params": stem_params, "use_soap": False, "lr": lr * 0.5, "lr_mult": 1.0, "weight_decay": weight_decay},
            {"params": norm_bias, "use_soap": False, "lr": lr * 0.5, "lr_mult": 1.0, "weight_decay": 0.0},
        ]
        return SOAP3D(groups, lr=lr, weight_decay=weight_decay, precondition_frequency=10, max_precond_dim=1024)

    raise ValueError(f"Unknown optimizer: {opt_name}")
