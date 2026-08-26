"""
Analytic reference eigenvalues lambda_l(q) and Green function for the VSS model.

These closed-form quantities are used to validate the fitted SpectraL1 kernel.
The eigenvalue integral

    lambda_l(v) = 2 pi * int_{-1}^{1} B(v, eta) [1 - P_l(eta)] d eta

is evaluated with **Gauss-Legendre quadrature** (exact for the smooth VSS
integrand, far more accurate than the old uniform midpoint rule), and the
Legendre polynomials use a numerically stable three-term recurrence so the code
is independent of any specific ``torch.special`` build.

For the standard normalization (C = 1/(4 pi)) this reproduces the textbook
result  lambda_l(v) = v^{alpha} (1 - E[P_l(eta)]).
"""

from __future__ import annotations

import numpy as np
import torch

from analytic_vss import VSSAnalyticModel


def legendre_polynomial(x: "torch.Tensor", l: int) -> "torch.Tensor":
    """Legendre polynomial P_l(x) via the stable three-term recurrence.

    Autograd-friendly and valid for any torch build.
    """
    if l == 0:
        return torch.ones_like(x)
    if l == 1:
        return x
    p_prev = torch.ones_like(x)
    p_curr = x
    for n in range(1, l):
        p_next = ((2 * n + 1) * x * p_curr - n * p_prev) / (n + 1)
        p_prev, p_curr = p_curr, p_next
    return p_curr


def _gl_nodes(n_quad: int, dtype, device: str):
    """Gauss-Legendre nodes/weights on [-1, 1] as (1, n_quad) tensors."""
    xi_np, wi_np = np.polynomial.legendre.leggauss(n_quad)
    eta = torch.as_tensor(xi_np, dtype=dtype, device=device).unsqueeze(0)   # (1, n)
    w = torch.as_tensor(wi_np, dtype=dtype, device=device).unsqueeze(0)      # (1, n)
    return eta, w


def lambda_l(l, v_norm, para, n_quad: int = 256, device: str = 'cpu',
             model: "VSSAnalyticModel | None" = None, nodes=None):
    """Analytic collision eigenvalue lambda_l(v).

    Parameters
    ----------
    l       : Legendre order.
    v_norm  : (batch, 1) tensor of speeds.
    para    : (batch, 2) or (1, 2) tensor of [alpha, beta].
    n_quad  : number of Gauss-Legendre nodes on [-1, 1].
    device  : torch device.
    model   : optional pre-built ``VSSAnalyticModel`` (reused across calls).
    nodes   : optional pre-computed ``(eta, w)`` quadrature tuple; supply it to
              avoid recomputing ``leggauss`` when calling this in a loop.

    Returns
    -------
    (batch, 1) tensor lambda_l(v).
    """
    if model is None:
        model = VSSAnalyticModel(device=device)
    alpha = para[:, [0]]
    beta = para[:, [1]]

    if nodes is None:
        ref_dtype = v_norm.dtype if torch.is_tensor(v_norm) else torch.float64
        nodes = _gl_nodes(n_quad, ref_dtype, device)
    eta, w = nodes

    integrand = model.B(v_norm, eta, alpha, beta) * (1.0 - legendre_polynomial(eta, l))
    result = torch.sum(integrand * w, dim=1, keepdim=True)                       # (batch, 1)
    return 2.0 * torch.pi * result


def Green_function(l_max, Delta_t, mu, v_norm, para, n_quad: int = 256, device: str = 'cpu'):
    """Reference Green function G(v, mu) built from the analytic eigenvalues."""
    # Build the model and quadrature nodes once, then reuse them for every l
    # inside the loop instead of rebuilding them on each lambda_l call.
    model = VSSAnalyticModel(device=device)
    ref_dtype = v_norm.dtype if torch.is_tensor(v_norm) else torch.float64
    nodes = _gl_nodes(n_quad, ref_dtype, device)

    sigma_total = model.sigma_total(v_norm, para[:, [0]])
    constant = torch.exp(-sigma_total * Delta_t * v_norm)

    total = torch.zeros_like(mu)
    for l in range(l_max + 1):
        legendre_val = legendre_polynomial(mu, l)
        decay = torch.exp(-lambda_l(l, v_norm, para, device=device,
                                    model=model, nodes=nodes) * Delta_t)
        total = total + (2 * l + 1) * legendre_val * (decay - constant)

    return total / (2.0 - 2.0 * constant)
