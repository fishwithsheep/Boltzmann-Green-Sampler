# -*- coding: utf-8 -*-
"""
Utility functions for the 3D homogeneous velocity space (no C0 initial) solver.

Consolidates all helper functions needed by main_NF_no_C0.py:
  - mollifier / KDE
  - random pairing (numpy and torch)
  - spherical Brownian motion (for SBM reference)
  - DSMC collision pair generation (numpy and torch)
  - VSS collision kernel (torch and numpy versions)
"""

import random
import numpy as np
import torch


# ===========================================================================
# Mollifier / KDE
# ===========================================================================

def mollifier(d: int, x: np.ndarray, epsilon: float) -> np.ndarray:
    """Gaussian mollifier kernel (KDE evaluation).

    Parameters
    ----------
    d : dimension
    x : (num, d) displacement array
    epsilon : bandwidth

    Returns
    -------
    (num, 1) kernel values
    """
    return ((2 * np.pi * epsilon) ** (-d / 2)
            * np.exp(-np.linalg.norm(x, axis=-1) ** 2 / (2 * epsilon))).reshape(-1, 1)


# ===========================================================================
# Random pairing
# ===========================================================================

def random_group(data: list, group_size: int = 2) -> np.ndarray:
    """Shuffle and group into pairs (numpy). Returns (N//2, 2)."""
    random.shuffle(data)
    n = len(data) // group_size
    return np.array(data[: n * group_size]).reshape(n, group_size)


# ===========================================================================
# Spherical Brownian motion (for SBM reference method)
# ===========================================================================

def sphere_brown(d: int, t: float, z: np.ndarray) -> np.ndarray:
    """Simulate spherical Brownian motion (d >= 3).

    Parameters
    ----------
    d : ambient dimension
    t : time interval
    z : (d,) unit-vector start point

    Returns
    -------
    (d,) unit-vector end point
    """
    ed = np.zeros(d)
    ed[-1] = 1.0
    p = np.asarray(z).ravel()

    theta1 = (d - 1) / 2.0
    theta2 = (d - 1) / 2.0
    theta = theta1 + theta2
    beta = 0.5 * (theta - 1) * t

    if beta == 0:
        eta = 1.0
    else:
        eta = beta / (np.exp(beta) - 1)

    mu = 2.0 * eta / t
    if beta == 0:
        sigma = np.sqrt(2.0 / (3.0 * t))
    else:
        sigma = np.sqrt(
            2 * eta / t * (eta + beta) ** 2
            * (1 + eta / (eta + beta) - 2 * eta) * beta ** -2
        )

    A_infty = np.random.normal(loc=mu, scale=sigma)
    while A_infty <= 0:
        A_infty = np.random.normal(loc=mu, scale=sigma)
    A_infty = int(np.round(A_infty))

    L = np.random.binomial(n=A_infty, p=0)
    X = np.random.beta(a=theta1 + L, b=theta2 + A_infty - L)

    Y = np.random.normal(size=d - 1)
    Y = Y / np.linalg.norm(Y)

    u = (ed - p).reshape(d, 1)
    u = u / np.linalg.norm(u)
    O = np.eye(d) - 2 * u @ u.T

    Z = np.zeros(d)
    Z[:-1] = 2 * np.sqrt(X * (1 - X)) * Y
    Z[-1] = 1 - 2 * X

    return (O @ Z.reshape(-1, 1)).ravel()


# ===========================================================================
# DSMC collision pair generation
# ===========================================================================

def dsmc_collision_pairs_random(samples, num_pairs):
    """Generate random collision pairs (allows sample reuse).

    Returns list of (idx1, idx2) tuples.
    """
    N = len(samples) if hasattr(samples, '__len__') else samples
    if N < 2:
        return []
    pairs = []
    for _ in range(num_pairs):
        idx1 = random.randrange(N)
        idx2 = random.randrange(N)
        while idx2 == idx1:
            idx2 = random.randrange(N)
        pairs.append((idx1, idx2))
    return pairs


def dsmc_collision_pairs_random_torch(N: int, device, num_pairs: int) -> torch.Tensor:
    """Generate disjoint random collision pairs on GPU. Returns (num_pairs, 2).

    Pairs are drawn WITHOUT replacement (each particle appears in at most one
    pair).  This is required for the vectorized in-place collision update:
    with overlapping pairs, duplicate indices silently overwrite each other
    and momentum/energy conservation is broken.
    """
    num_pairs = min(num_pairs, N // 2)
    perm = torch.randperm(N, device=device)
    return perm[: 2 * num_pairs].view(num_pairs, 2)


# ===========================================================================
# VSS collision kernel
# ===========================================================================

class VSSKernel:
    """Variable Soft Sphere collision kernel (torch, on device)."""

    def __init__(self, C: float = 1.0 / (4.0 * 3.141592653589793)):
        self.C = C

    def sigma_total(self, v_norm: torch.Tensor, alpha: float) -> torch.Tensor:
        """Total cross-section: 4π C |v|^{alpha-1}."""
        return self.C * 4.0 * torch.pi * torch.pow(v_norm, alpha - 1)


class VSSKernelNumpy:
    """Variable Soft Sphere collision kernel (numpy)."""

    def __init__(self, C: float = 1.0 / (4.0 * np.pi)):
        self.C = C

    def sigma_total(self, v_norm, alpha: float):
        """Total cross-section: 4π C |v|^{alpha-1}."""
        return self.C * 4.0 * np.pi * np.power(v_norm, alpha - 1)
