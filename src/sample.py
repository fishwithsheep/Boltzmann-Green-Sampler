"""
Sample generation for the collision-kernel pipeline.

Ground-truth collision models are expressed as **classes** deriving from
``CollisionModel``.  Each model implements its differential kernel
``b(q, theta)``, its total cross-section ``sigma_total(q)`` and an angle sampler
``sample_theta``; the base class then provides a generic ``sample`` that draws
the training arrays (angle samples + total cross-section samples).  Adding a new
ground-truth model is therefore just a matter of subclassing ``CollisionModel``
-- no new standalone sampling function is required.

The built-in ``VSSModel`` (variable-soft-sphere) has angular kernel

    b(q, theta) = sqrt(4 C) * q^{(alpha-1)/2} * cos(theta/2)^{(beta+2)/2},

with total cross-section sigma_total(q) = 4 pi C * q^{alpha-1}.  The amplitude
constant ``C`` defaults to 1/(4 pi), which reproduces the standard normalization
b = q^{(alpha-1)/2} cos(theta/2)^{(beta+2)/2} / sqrt(pi) and sigma_total = q^{alpha-1}.

Thin module-level wrappers ``vss`` and ``sample`` are kept for backward
compatibility; they simply build a ``VSSModel`` and delegate to it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_C_DEFAULT = 1.0 / (4.0 * np.pi)


class CollisionModel:
    """Abstract ground-truth collision model.

    Subclasses implement :meth:`b`, :meth:`sigma_total` and :meth:`sample_theta`.
    The generic :meth:`sample` then produces the training arrays shared by the
    whole pipeline, so a new model only needs to supply those three methods.
    """

    # ---------------- interface (implement in subclasses) ----------------
    def b(self, q, theta):
        """Differential collision kernel b(q, theta)."""
        raise NotImplementedError

    def sigma_total(self, q):
        """Total cross-section sigma_total(q)."""
        raise NotImplementedError

    def sample_theta(self, q, rng):
        """Draw one scattering angle theta per entry of ``q`` (same length).

        ``rng`` is a ``numpy.random.RandomState`` shared by :meth:`sample`, so
        subclasses should consume it in a fixed order for reproducibility.
        """
        raise NotImplementedError

    # ---------------- generic sampling shared by all models ----------------
    def sample(self, Q, q_min, N_angle, N_sigma, seed=10,
               angle_noise=0.0, sigma_noise=0.0, q_noise=0.0):
        """Generate training arrays from this model.

        Returns
        -------
        q_angle, theta       : angle samples for the KL angular loss; q is drawn
                               uniformly on [q_min, Q] and theta from
                               :meth:`sample_theta`.
        q_sigma, sigma_total : total cross-section samples from
                               :meth:`sigma_total`.

        ``q_noise`` applies a multiplicative errors-in-variables perturbation to
        the observed q labels (true sigma is computed from the true q first).
        """
        rng = np.random.RandomState(seed)

        # angle samples
        q_angle = rng.uniform(q_min, Q, N_angle)
        theta = self.sample_theta(q_angle, rng)
        if angle_noise > 0:
            theta = theta + rng.randn(N_angle) * angle_noise
        theta = np.clip(theta, 1e-6, np.pi - 1e-6)

        # total cross-section samples
        q_sigma = rng.uniform(q_min, Q, N_sigma)
        sigma_total = np.asarray(self.sigma_total(q_sigma), dtype=np.float64)
        if sigma_noise > 0:
            sigma_total = sigma_total + rng.randn(N_sigma) * sigma_noise * sigma_total
            sigma_total = np.maximum(sigma_total, 1e-14)

        if q_noise > 0:
            q_angle = np.clip(q_angle * (1.0 + rng.randn(N_angle) * q_noise), q_min, Q)
            q_sigma = np.clip(q_sigma * (1.0 + rng.randn(N_sigma) * q_noise), q_min, Q)

        return q_angle, theta, q_sigma, sigma_total


@dataclass
class VSSModel(CollisionModel):
    """Variable-soft-sphere (VSS) ground-truth collision model.

    Parameters
    ----------
    alpha, beta : VSS exponents.
    C           : overall amplitude constant (default 1/(4 pi), giving
                  sigma_total = q^{alpha-1}).
    """

    alpha: float
    beta: float
    C: float = _C_DEFAULT

    def b(self, q, theta):
        q = np.asarray(q, dtype=np.float64)
        theta = np.asarray(theta, dtype=np.float64)
        return (np.sqrt(4.0 * self.C)
                * np.power(q, (self.alpha - 1) / 2.0)
                * np.power(np.cos(theta / 2.0), (self.beta + 2) / 2.0))

    def sigma_total(self, q):
        q = np.asarray(q, dtype=np.float64)
        return 4.0 * np.pi * self.C * q ** (self.alpha - 1)

    def sample_theta(self, q, rng):
        # inverse-CDF of the VSS angular density:
        #   eta = cos(theta) = 2 U^{2/(beta+2)} - 1,  U ~ U(0, 1)
        n = int(np.asarray(q).shape[0]) if np.ndim(q) else 1
        eta = 2.0 * rng.uniform(0.0, 1.0, n) ** (2.0 / (self.beta + 2.0)) - 1.0
        return np.arccos(eta)


# ============================================================
# Backward-compatible functional wrappers
# ============================================================

def vss(q, theta, alpha, beta, C=_C_DEFAULT):
    """VSS collision kernel b(q, theta); wrapper around ``VSSModel.b``."""
    return VSSModel(alpha, beta, C).b(q, theta)


def sample(Q, q_min, alpha, beta, N_angle, N_sigma, seed=10,
           angle_noise=0.0, sigma_noise=0.0, q_noise=0.0, C=_C_DEFAULT):
    """Build a :class:`VSSModel` and draw training arrays (see ``CollisionModel.sample``)."""
    return VSSModel(alpha, beta, C).sample(
        Q, q_min, N_angle, N_sigma, seed=seed,
        angle_noise=angle_noise, sigma_noise=sigma_noise, q_noise=q_noise)
