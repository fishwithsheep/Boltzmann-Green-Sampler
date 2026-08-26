"""
Analytic Variable-Soft-Sphere (VSS) collision model in PyTorch.

This is the *closed-form reference* model (as opposed to ``sample.VSSModel``,
which draws training data in NumPy).  It provides the differential cross-section
``sigma``, the collision kernel ``B`` written in the cosine variable eta, and the
total cross-section ``sigma_total`` -- all differentiable torch tensors used by
``analytic_green`` to build the reference eigenvalues and Green function.

Definitions (amplitude constant ``C`` defaults to 1/(4 pi))

    sigma(v, theta)   = C (beta+2)/2 * v^{alpha-1} * cos(theta/2)^{beta}
    B(v, eta)         = C (beta+2)/2 * v^{alpha}   * ((1+eta)/2)^{beta/2}
    sigma_total(v)    = 4 pi C * v^{alpha-1}
"""

from __future__ import annotations

import torch


class VSSAnalyticModel:
    """Closed-form VSS model (torch).

    Parameters
    ----------
    C : overall amplitude constant (default 1/(4 pi), giving
        sigma_total = v^{alpha-1}).
    device : torch device for any internally created tensors.
    """

    def __init__(self, C: float | None = None, device: str = 'cpu'):
        self.C = (1.0 / (4.0 * torch.pi)) if C is None else float(C)
        self.device = device

    def sigma(self, v_norm, theta, alpha, beta):
        """Differential cross-section sigma(v, theta)."""
        cos_half = torch.clamp(torch.cos(theta / 2.0), min=0.0)
        return (self.C * (beta + 2) / 2.0
                * torch.pow(v_norm, alpha - 1)
                * torch.pow(cos_half, beta))

    def B(self, v_norm, eta, alpha, beta):
        """Collision kernel B(v, eta) in the cosine variable eta = cos(theta)."""
        base = torch.clamp((1.0 + eta) / 2.0, min=0.0)
        return (self.C * (beta + 2) / 2.0
                * torch.pow(v_norm, alpha)
                * torch.pow(base, beta / 2.0))

    def sigma_total(self, v_norm, alpha):
        """Total cross-section sigma_total(v) = 4 pi C v^{alpha-1}."""
        return self.C * 4.0 * torch.pi * torch.pow(v_norm, alpha - 1)


# Backward-compatible alias for the previous class name.
Variable_soft_sphere_model = VSSAnalyticModel


if __name__ == '__main__':
    pass
