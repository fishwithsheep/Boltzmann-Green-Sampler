"""
SpectraL1 -- Method-2 LEVEL 1 collision-kernel pipeline.

One command-line program that:
    * fits / optimizes the LEVEL 1 kernel from hyperparameters,
    * evaluates the eigenvalues lambda_l(q) in tensor (torch) format,
    * evaluates the Green function G(q, mu) in tensor format
      (cf. ``analytic_green.Green_function``),
    * draws the fit-quality (``_result.png``) and eigenvalue (``_eigen.png``)
      figures,
    * saves the fitted model -- the learned coefficients (numpy ``.npz``) and a
      readable config/hyperparameter file (``.json``) -- plus a run log under
      ``experiments/<timestamp>_<opt-name>_NF``.

This ``*_NF`` directory is the **persisted artifact directory consumed later by
the normalizing-flow (NF) training** -- it is NOT a throwaway inspection dump.
During NF training the eigenvalue computation is called many times, so it is
packaged as ``load_eigenvalue_fn(<opt-name>_coefficients.npz) -> lambda_fn(l, q)``
(build the evaluator once, call the returned closure repeatedly).
(For a quick, standalone look at fit quality instead, use
``spectra_l1_diagnose.py``, whose output folder is inspection-only.)

Usage
-----
This module is a library driven by the pipeline orchestrator
``SpectraL1eigen_NFgreen.py``; it no longer has its own command-line entry
point.  Call :func:`run_fit` with externally supplied samples (the orchestrator
handles sampling, the output folder and logging):

    from spectra_l1 import Level1Hyperparams, run_fit
    hp = Level1Hyperparams(Q=10.0, q_min=0.05)
    coef_path = run_fit(hp, samples, save_dir, opt_name='SpectraL1',
                        device='cpu', eval_opts=eval_opts)

Each fit writes to the supplied ``save_dir``:
    * ``<opt-name>_coefficients.npz`` : the learned coefficients a / d0 / D
                                        (the NF payload),
    * ``<opt-name>_fit_config.json``  : dimensions, spline knots, B_mean and the
                                        fitting-stage hyperparameters (the later
                                        NF stage keeps its own separate config),
    * ``log.txt``                     : hyperparameters + optimization records,
    * ``*_result.png`` / ``*_eigen.png`` : fit-quality and eigenvalue figures.
Evaluation results (eigenvalues / Green function) are printed and plotted but
not persisted -- the model itself is the only saved artifact.

Use from the NF training code (do NOT re-run the script per step -- load the
saved model once and call the returned closure many times):

    from spectra_l1 import load_eigenvalue_fn
    lambda_fn = load_eigenvalue_fn('.../SpectraL1_coefficients.npz', device='cuda')
    lam = lambda_fn(l_list, q)          # (n_q, n_l), autograd-friendly wrt q
    evaluator = lambda_fn.evaluator     # also exposes b0 / h / compute_green

Design
------
The regression itself (``CollisionKernelMethod2Level1``) is solved with SciPy
L-BFGS-B on numpy arrays, so the *optimized parameters are produced in numpy*
and stored as an ``.npz`` archive.

The stored parameters fully describe the model

    b(q, theta) = b0(q) * h(q, theta),
    b0(q)       = exp( Bspline_scale(u(q)) @ a ),
    h(q, theta) = (1 - x) + X(theta) @ d0
                  + sum_{m,r} D[m,r] Z_m(u(q)) chi_r(theta),

with x = theta/pi, chi_r(theta) = x(1-x) P_{r-1}(2x-1),
Z_m(u) = Bspline_shape_m(u) - B_mean[m], and u(q) the normalized log-q.

The tensor evaluator ``Level1TorchEvaluator`` reconstructs b0, h, h_theta and
the eigenvalues entirely with torch tensors (autograd-friendly wrt q and
theta), reusing exactly the same math as the numpy solver so the results
match ``CollisionKernelMethod2Level1.compute_lambda``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from scipy.special import eval_legendre
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import torch
except Exception:  # pragma: no cover - torch is required for the evaluator
    torch = None

from spectra_l1_model import (
    CollisionKernelMethod2Level1,
    _make_unit_knots,
)


# ============================================================
# Hyperparameters
# ============================================================

@dataclass
class Level1Hyperparams:
    """All hyperparameters controlling a LEVEL 1 training run."""

    # problem / grid
    Q: float = 10.0
    q_min: float = 0.05
    # model capacity
    K: int = 4
    n_scale_basis: int = 10
    n_shape_basis: int = 5
    n_quad_u: int = 80
    n_quad_theta: int = 220
    theta_sigma_eps: float = 0.01
    scale_ridge: float = 0.0
    # regularization
    alpha_smooth: float = 0.0
    alpha_smooth2: float = 0.0
    alpha_sigma_ridge: float = 0.0
    sigma_ridge_mode: str = 'normalized'
    sigma_ridge_q_measure: str = 'uniform_q'
    sigma_ridge_measure: str = 'eta'
    delta_pos: float = 0.0
    gamma_mono: float = 0.0
    eta_valid: float = 0.0
    alpha_q: float = 5.0
    alpha_amp: float = 0.0
    # optimizer
    n_iter_base: int = 1000
    n_iter_corr: int = 2000
    log_every: int = 50
    grad_clip: float | None = None
    ftol: float = 1e-12
    fit_base: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


# ============================================================
# Stored parameters container
# ============================================================

@dataclass
class Level1Params:
    """Optimized LEVEL 1 parameters plus the structural configuration.

    All learnable arrays are numpy (the optimization backend is numpy/SciPy).
    """

    # configuration needed to rebuild the model
    Q: float
    q_min: float
    K: int
    n_scale_basis: int
    n_shape_basis: int
    degree: int
    theta_sigma_eps: float
    scale_knots: np.ndarray
    shape_knots: np.ndarray
    B_mean: np.ndarray          # (n_shape_basis,) centering of the shape basis
    # learned coefficients
    a: np.ndarray               # (n_scale_basis,) log-scale spline coefficients
    d0: np.ndarray              # (K,) LEVEL 0 base-shape coefficients
    D: np.ndarray               # (n_shape_basis, K) q-dependent correction
    # optional metadata
    hyperparams: dict = field(default_factory=dict)

    # ---------------- IO ----------------
    # A saved model is a *pair* of files sharing one stem ``<opt-name>``:
    #   <opt-name>_coefficients.npz : the learned coefficients a / d0 / D only.
    #   <opt-name>_fit_config.json  : everything else needed to rebuild the model
    #                                 (dimensions, spline knots, B_mean) plus the
    #                                 optimization/fitting-stage hyperparameters.
    # "fit_config" marks this as the *fitting-stage* config; a later NF stage
    # keeps its own separate config file.  This also keeps the fitted numbers
    # cleanly separated from the configuration.
    _COEF_SUFFIX = '_coefficients.npz'
    _CONFIG_SUFFIX = '_fit_config.json'

    @classmethod
    def _resolve_paths(cls, path: str | Path) -> tuple[Path, Path]:
        """Return ``(coefficients_npz, config_json)`` for a given stem or member.

        ``path`` may be the bare stem (``.../SpectraL1``), the coefficients
        ``.npz`` or the fitting-stage config ``.json``; all three resolve to the
        same pair.
        """
        path = Path(path)
        name = path.name
        if name.endswith(cls._COEF_SUFFIX):
            stem = path.with_name(name[:-len(cls._COEF_SUFFIX)])
        elif name.endswith(cls._CONFIG_SUFFIX):
            stem = path.with_name(name[:-len(cls._CONFIG_SUFFIX)])
        else:
            stem = path.with_suffix('')
        coef_path = stem.with_name(stem.name + cls._COEF_SUFFIX)
        config_path = stem.with_name(stem.name + cls._CONFIG_SUFFIX)
        return coef_path, config_path

    def save(self, path: str | Path) -> Path:
        """Save the model as ``<stem>_coefficients.npz`` + ``<stem>_fit_config.json``.

        Returns the path to the coefficients ``.npz`` (the fit-config json lives
        next to it and is found automatically on load).
        """
        coef_path, config_path = self._resolve_paths(path)
        coef_path.parent.mkdir(parents=True, exist_ok=True)

        # learned coefficients only
        np.savez(
            coef_path,
            a=np.asarray(self.a, dtype=np.float64),
            d0=np.asarray(self.d0, dtype=np.float64),
            D=np.asarray(self.D, dtype=np.float64),
        )

        # structure + hyperparameters (human-readable json)
        config = {
            'Q': float(self.Q),
            'q_min': float(self.q_min),
            'K': int(self.K),
            'n_scale_basis': int(self.n_scale_basis),
            'n_shape_basis': int(self.n_shape_basis),
            'degree': int(self.degree),
            'theta_sigma_eps': float(self.theta_sigma_eps),
            'scale_knots': np.asarray(self.scale_knots, dtype=np.float64).tolist(),
            'shape_knots': np.asarray(self.shape_knots, dtype=np.float64).tolist(),
            'B_mean': np.asarray(self.B_mean, dtype=np.float64).tolist(),
            'hyperparams': dict(self.hyperparams),
        }
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
        return coef_path

    @classmethod
    def load(cls, path: str | Path) -> "Level1Params":
        """Load the model from the ``_coefficients.npz`` / ``_fit_config.json`` pair."""
        coef_path, config_path = cls._resolve_paths(path)
        coef = np.load(coef_path)
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        return cls(
            Q=float(config['Q']),
            q_min=float(config['q_min']),
            K=int(config['K']),
            n_scale_basis=int(config['n_scale_basis']),
            n_shape_basis=int(config['n_shape_basis']),
            degree=int(config['degree']),
            theta_sigma_eps=float(config['theta_sigma_eps']),
            scale_knots=np.asarray(config['scale_knots'], dtype=np.float64),
            shape_knots=np.asarray(config['shape_knots'], dtype=np.float64),
            B_mean=np.asarray(config['B_mean'], dtype=np.float64),
            a=coef['a'],
            d0=coef['d0'],
            D=coef['D'],
            hyperparams=config.get('hyperparams', {}),
        )

    @classmethod
    def from_model(cls, model: CollisionKernelMethod2Level1,
                   hyperparams: dict | None = None) -> "Level1Params":
        """Extract parameters from a fitted numpy model."""
        return cls(
            Q=model.Q,
            q_min=model.q_min,
            K=model.K,
            n_scale_basis=model.scale.n_basis,
            n_shape_basis=model.n_shape_basis,
            degree=3,
            theta_sigma_eps=model.theta_sigma_eps,
            scale_knots=model.scale.basis_u.knots.copy(),
            shape_knots=model.shape_basis_u.knots.copy(),
            B_mean=model._B_mean.copy(),
            a=model.get_scale_coefficients(),
            d0=model.get_base_shape_coefficients(),
            D=model.get_correction_coefficients(),
            hyperparams=hyperparams or {},
        )


# ============================================================
# Training
# ============================================================

def train_level1(hp: Level1Hyperparams,
                 q_angle: np.ndarray, theta: np.ndarray,
                 q_sigma: np.ndarray, sigma_total: np.ndarray,
                 verbose: bool = True) -> tuple[CollisionKernelMethod2Level1, Level1Params]:
    """Train a LEVEL 1 model from hyperparameters and data samples.

    Returns the fitted numpy model and a ``Level1Params`` snapshot suitable for
    saving (numpy) and tensor evaluation.
    """
    model = CollisionKernelMethod2Level1(
        Q=hp.Q, q_min=hp.q_min, K=hp.K,
        n_scale_basis=hp.n_scale_basis,
        n_shape_basis=hp.n_shape_basis,
        n_quad_u=hp.n_quad_u,
        n_quad_theta=hp.n_quad_theta,
        scale_ridge=hp.scale_ridge,
        theta_sigma_eps=hp.theta_sigma_eps,
    )
    model.fit(
        q_angle, theta, q_sigma, sigma_total,
        alpha_smooth=hp.alpha_smooth,
        alpha_smooth2=hp.alpha_smooth2,
        alpha_sigma_ridge=hp.alpha_sigma_ridge,
        sigma_ridge_mode=hp.sigma_ridge_mode,
        sigma_ridge_q_measure=hp.sigma_ridge_q_measure,
        sigma_ridge_measure=hp.sigma_ridge_measure,
        delta_pos=hp.delta_pos,
        gamma_mono=hp.gamma_mono,
        eta_valid=hp.eta_valid,
        alpha_q=hp.alpha_q,
        alpha_amp=hp.alpha_amp,
        n_iter_base=hp.n_iter_base,
        n_iter_corr=hp.n_iter_corr,
        log_every=hp.log_every,
        grad_clip=hp.grad_clip,
        ftol=hp.ftol,
        fit_base=hp.fit_base,
    )
    params = Level1Params.from_model(model, hyperparams=hp.to_dict())
    return model, params


# ============================================================
# Torch helpers (B-spline + Legendre), autograd friendly
# ============================================================

def _bspline_basis_torch(u: "torch.Tensor", knots: "torch.Tensor",
                         degree: int, n_basis: int) -> "torch.Tensor":
    """Cox-de Boor B-spline basis evaluated at u in [0, 1].

    Mirrors ``_UnitBSplineBasis.basis``: clamped-knot basis on [0,1] with the
    numpy endpoint fix (B_0(0)=1, B_{n-1}(1)=1). Fully differentiable wrt u on
    the open interval.

    Parameters
    ----------
    u : (N,) tensor in [0, 1].
    Returns (N, n_basis) tensor.
    """
    u = u.reshape(-1)
    u_safe = torch.clamp(u, 0.0, 1.0)
    n_knots = knots.shape[0]
    eps = 1e-12

    # degree 0
    cols = []
    for i in range(n_knots - 1):
        left = knots[i]
        right = knots[i + 1]
        cond = (u_safe >= left) & (u_safe < right)
        cols.append(torch.where(cond, torch.ones_like(u_safe), torch.zeros_like(u_safe)))
    B = torch.stack(cols, dim=1)  # (N, n_knots-1)

    for p in range(1, degree + 1):
        n_cur = n_knots - 1 - p
        new_cols = []
        for i in range(n_cur):
            d1 = knots[i + p] - knots[i]
            d2 = knots[i + p + 1] - knots[i + 1]
            term1 = torch.zeros_like(u_safe)
            if float(d1) > eps:
                term1 = (u_safe - knots[i]) / d1 * B[:, i]
            term2 = torch.zeros_like(u_safe)
            if float(d2) > eps:
                term2 = (knots[i + p + 1] - u_safe) / d2 * B[:, i + 1]
            new_cols.append(term1 + term2)
        B = torch.stack(new_cols, dim=1)

    # endpoint fix (matches numpy _UnitBSplineBasis.basis)
    B = torch.nan_to_num(B, nan=0.0)
    mask_left = u_safe <= 0.0
    mask_right = u_safe >= 1.0
    if bool(mask_left.any()) or bool(mask_right.any()):
        B = B.clone()
        if bool(mask_left.any()):
            B[mask_left, :] = 0.0
            B[mask_left, 0] = 1.0
        if bool(mask_right.any()):
            B[mask_right, :] = 0.0
            B[mask_right, -1] = 1.0
    return B


def _legendre_and_deriv_torch(x: "torch.Tensor", n_max: int):
    """Legendre polynomials P_0..P_{n_max}(x) and derivatives P'_0..P'_{n_max}.

    Uses the stable three-term recurrence so it works for all x (including the
    endpoints) and is differentiable. Returns two lists indexed by order.
    """
    P = [torch.ones_like(x)]
    dP = [torch.zeros_like(x)]
    if n_max >= 1:
        P.append(x.clone())
        dP.append(torch.ones_like(x))
    for k in range(1, n_max):
        Pk = ((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1)
        dPk = ((2 * k + 1) * (P[k] + x * dP[k]) - k * dP[k - 1]) / (k + 1)
        P.append(Pk)
        dP.append(dPk)
    return P, dP


# ============================================================
# Tensor evaluator
# ============================================================

class Level1TorchEvaluator:
    """Reconstruct b0, h, h_theta and eigenvalues in torch from stored params.

    All outputs are torch tensors. b0(q) and h(q, theta) are differentiable
    wrt q (through the B-spline in log q) and theta.
    """

    def __init__(self, params: Level1Params, device: str = 'cpu',
                 dtype: "torch.dtype | None" = None):
        if torch is None:
            raise RuntimeError("PyTorch is required for Level1TorchEvaluator.")
        self.device = device
        self.dtype = dtype or torch.float64
        self.p = params
        self.Q = float(params.Q)
        self.q_min = float(params.q_min)
        self.K = int(params.K)
        self.degree = int(params.degree)
        self.n_scale_basis = int(params.n_scale_basis)
        self.n_shape_basis = int(params.n_shape_basis)

        t = lambda arr: torch.as_tensor(arr, dtype=self.dtype, device=self.device)
        self.scale_knots = t(params.scale_knots)
        self.shape_knots = t(params.shape_knots)
        self.B_mean = t(params.B_mean)
        self.a = t(params.a)
        self.d0 = t(params.d0)
        self.D = t(params.D)
        self._log_ratio = float(np.log(self.Q) - np.log(self.q_min))

    @classmethod
    def from_file(cls, path: str | Path, device: str = 'cpu',
                  dtype: "torch.dtype | None" = None) -> "Level1TorchEvaluator":
        return cls(Level1Params.load(path), device=device, dtype=dtype)

    # ---------------- u(q) ----------------
    def _u(self, q: "torch.Tensor") -> "torch.Tensor":
        q_safe = torch.clamp(q, self.q_min, self.Q)
        return (torch.log(q_safe) - float(np.log(self.q_min))) / self._log_ratio

    # ---------------- scale ----------------
    def b0(self, q: "torch.Tensor") -> "torch.Tensor":
        """Positive scale b0(q); accepts any-shape q, returns same shape."""
        q = torch.as_tensor(q, dtype=self.dtype, device=self.device)
        shape = q.shape
        u = self._u(q.reshape(-1))
        B = _bspline_basis_torch(u, self.scale_knots, self.degree, self.n_scale_basis)
        log_b0 = B @ self.a
        return torch.exp(log_b0).reshape(shape)

    def _Z(self, q: "torch.Tensor") -> "torch.Tensor":
        """Centered shape basis Z_m(u(q)); returns (N, n_shape_basis)."""
        u = self._u(q.reshape(-1))
        B = _bspline_basis_torch(u, self.shape_knots, self.degree, self.n_shape_basis)
        return B - self.B_mean.unsqueeze(0)

    def _angular_basis(self, theta: "torch.Tensor"):
        """Return chi_r and d chi_r/d theta as (N, K) tensors, plus base terms."""
        theta = theta.reshape(-1)
        x = theta / np.pi
        y = 2.0 * x - 1.0
        f = x * (1.0 - x)
        fp = 1.0 - 2.0 * x
        base = 1.0 - x
        base_t = -torch.ones_like(theta) / np.pi

        P, dP = _legendre_and_deriv_torch(y, self.K - 1)  # orders 0..K-1
        X_cols = []
        Xt_cols = []
        for r in range(1, self.K + 1):
            n = r - 1
            X_cols.append(f * P[n])
            chi_x = fp * P[n] + f * 2.0 * dP[n]
            Xt_cols.append(chi_x / np.pi)
        X = torch.stack(X_cols, dim=1)
        Xt = torch.stack(Xt_cols, dim=1)
        return base, base_t, X, Xt

    # ---------------- shape ----------------
    def h_and_htheta(self, q: "torch.Tensor", theta: "torch.Tensor"):
        """Compute h(q,theta) and partial_theta h for elementwise q, theta.

        q and theta must be broadcastable to a common 1-D length (either equal
        length, or one of them scalar-like).
        """
        q = torch.as_tensor(q, dtype=self.dtype, device=self.device).reshape(-1)
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(-1)
        if q.shape[0] != theta.shape[0]:
            if q.shape[0] == 1:
                q = q.expand_as(theta)
            elif theta.shape[0] == 1:
                theta = theta.expand_as(q)
            else:
                raise ValueError("q and theta must have equal length or be scalar-like.")
        base, base_t, X, Xt = self._angular_basis(theta)
        Z = self._Z(q)  # (N, Mh)
        h = base + X @ self.d0 + torch.einsum('nm,mr,nr->n', Z, self.D, X)
        ht = base_t + Xt @ self.d0 + torch.einsum('nm,mr,nr->n', Z, self.D, Xt)
        return h, ht

    def compute_h(self, q, theta) -> "torch.Tensor":
        return self.h_and_htheta(q, theta)[0]

    def compute_h_theta(self, q, theta) -> "torch.Tensor":
        return self.h_and_htheta(q, theta)[1]

    def compute_b(self, q, theta) -> "torch.Tensor":
        q = torch.as_tensor(q, dtype=self.dtype, device=self.device).reshape(-1)
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(-1)
        return self.b0(q) * self.compute_h(q, theta)

    # ---------------- eigenvalues ----------------
    def compute_lambda(self, l, q, n_theta: int = 600, signed: bool = False):
        """Eigenvalue lambda_l(q) in tensor format.

        Parameters
        ----------
        l : int or sequence of ints. Legendre order(s).
        q : scalar or 1-D tensor/array of q values.
        n_theta : Gauss-Legendre nodes on (0, pi).
        signed : if True use weight max(-h*h_theta,0); else max(h,0)|h_theta|.

        Returns
        -------
        tensor of shape (n_q, n_l). Matches the numpy solver's
        ``compute_lambda`` (abs / signed) up to quadrature.
        """
        q = torch.as_tensor(q, dtype=self.dtype, device=self.device).reshape(-1)
        l_list = [int(l)] if np.isscalar(l) else [int(v) for v in l]
        l_max = max(l_list)
        n_q = q.shape[0]

        xi, wi = np.polynomial.legendre.leggauss(n_theta)
        theta_pts = torch.as_tensor(0.5 * np.pi * (xi + 1.0), dtype=self.dtype, device=self.device)
        wtheta = torch.as_tensor(0.5 * np.pi * wi, dtype=self.dtype, device=self.device)
        cos_theta = torch.cos(theta_pts)
        P, _ = _legendre_and_deriv_torch(cos_theta, l_max)  # (n_theta,) per order

        # broadcast to (n_q, n_theta)
        q_grid = q.unsqueeze(1).expand(n_q, n_theta).reshape(-1)
        th_grid = theta_pts.unsqueeze(0).expand(n_q, n_theta).reshape(-1)
        h, ht = self.h_and_htheta(q_grid, th_grid)
        h = h.reshape(n_q, n_theta)
        ht = ht.reshape(n_q, n_theta)

        if signed:
            weight = torch.clamp(-h * ht, min=0.0)
        else:
            weight = torch.clamp(h, min=0.0) * torch.abs(ht)

        b0_sq = self.b0(q) ** 2  # (n_q,)
        out_cols = []
        for lv in l_list:
            factor = (1.0 - P[lv]).unsqueeze(0)  # (1, n_theta)
            integ = torch.sum(weight * factor * wtheta.unsqueeze(0), dim=1)  # (n_q,)
            out_cols.append(2.0 * np.pi * q * b0_sq * integ)
        return torch.stack(out_cols, dim=1)

    def sigma_total(self, q, n_theta: int = 600):
        """Fitted total cross-section sigma_total(q) in tensor format.

        Equals the l -> infinity limit of lambda_l(q) divided by q, i.e.
            sigma_total(q) = 2 pi b0(q)^2 int_0^pi h |h_theta| dtheta,
        so that q * sigma_total(q) = lim_{l->inf} lambda_l(q).
        """
        q = torch.as_tensor(q, dtype=self.dtype, device=self.device).reshape(-1)
        n_q = q.shape[0]
        xi, wi = np.polynomial.legendre.leggauss(n_theta)
        theta_pts = torch.as_tensor(0.5 * np.pi * (xi + 1.0), dtype=self.dtype, device=self.device)
        wtheta = torch.as_tensor(0.5 * np.pi * wi, dtype=self.dtype, device=self.device)
        q_grid = q.unsqueeze(1).expand(n_q, n_theta).reshape(-1)
        th_grid = theta_pts.unsqueeze(0).expand(n_q, n_theta).reshape(-1)
        h, ht = self.h_and_htheta(q_grid, th_grid)
        weight = (torch.clamp(h, min=0.0) * torch.abs(ht)).reshape(n_q, n_theta)
        integ = torch.sum(weight * wtheta.unsqueeze(0), dim=1)
        return 2.0 * np.pi * self.b0(q) ** 2 * integ

    def compute_green(self, l_max: int, Delta_t: float, mu, q,
                      n_theta: int = 600, signed: bool = False):
        """Green function G(q, mu) in tensor format.

        Mirrors ``analytic_green.Green_function`` but uses the fitted
        eigenvalues lambda_l(q) and total cross-section:
            constant = exp(-sigma_total(q) * Delta_t * q),
            decay_l  = exp(-lambda_l(q) * Delta_t),
            G = [ sum_l (2l+1) P_l(mu) (decay_l - constant) ] / (2 - 2 constant).

        Parameters
        ----------
        l_max : highest Legendre order in the expansion.
        Delta_t : time step.
        mu : scalar or 1-D cos-angle values in [-1, 1].
        q : scalar or 1-D q values.

        Returns a tensor of shape (n_q, n_mu).
        """
        q = torch.as_tensor(q, dtype=self.dtype, device=self.device).reshape(-1)
        mu = torch.as_tensor(mu, dtype=self.dtype, device=self.device).reshape(-1)
        n_q, M = q.shape[0], mu.shape[0]
        sigma_tot = self.sigma_total(q, n_theta=n_theta)          # (n_q,)
        constant = torch.exp(-sigma_tot * Delta_t * q)            # (n_q,)
        lam = self.compute_lambda(list(range(l_max + 1)), q,
                                  n_theta=n_theta, signed=signed)  # (n_q, l_max+1)
        P, _ = _legendre_and_deriv_torch(mu, l_max)               # P[l]: (M,)
        total = torch.zeros((n_q, M), dtype=self.dtype, device=self.device)
        for l in range(l_max + 1):
            decay = torch.exp(-lam[:, l] * Delta_t)               # (n_q,)
            total = total + (2 * l + 1) * P[l].unsqueeze(0) * (decay - constant).unsqueeze(1)
        denom = (2.0 - 2.0 * constant).unsqueeze(1)
        return total / denom


# ============================================================
# Packaged eigenvalue function for the NF training loop
# ============================================================

def load_eigenvalue_fn(params_path, device: str = 'cpu', n_theta: int = 600,
                       signed: bool = False, dtype: "torch.dtype | None" = None):
    """Package the LEVEL 1 eigenvalue computation as a reusable callable.

    This is the entry point for the normalizing-flow (NF) training loop, where
    lambda_l(q) has to be evaluated *many* times.  The fitted parameters are
    loaded and the torch evaluator is built **once**, and the returned closure
    just calls ``compute_lambda`` on each invocation (autograd-friendly wrt q).

    Parameters
    ----------
    params_path : path to the saved model.  Pass the ``<opt-name>_coefficients.npz``
                  (or the bare stem / the ``_fit_config.json``); the matching
                  config file next to it is picked up automatically.
    device, dtype : torch placement of the evaluator and its outputs.
    n_theta : default number of Gauss-Legendre nodes for the theta integral.
    signed  : default weighting (False -> max(h,0)|h_theta|, True -> max(-h*h_theta,0)).

    Returns
    -------
    lambda_fn : callable ``lambda_fn(l, q, n_theta=None, signed=None) -> Tensor``
        of shape ``(n_q, n_l)``.  Per-call ``n_theta`` / ``signed`` override the
        defaults.  The underlying evaluator is exposed as ``lambda_fn.evaluator``
        so the NF code can also reach ``b0`` / ``h`` / ``compute_green``.
    """
    evaluator = Level1TorchEvaluator.from_file(params_path, device=device, dtype=dtype)

    def lambda_fn(l, q, n_theta: int = n_theta, signed: bool = signed):
        return evaluator.compute_lambda(l, q, n_theta=n_theta, signed=signed)

    lambda_fn.evaluator = evaluator
    return lambda_fn


# ============================================================
# Command-line runner
# ============================================================

def theory_lambda_values(q_values, L, alpha_true, beta_true, C=1.0 / (4.0 * np.pi)):
    """Analytic VSS eigenvalues lambda_l(q) = 4 pi C * q^alpha * (1 - E[P_l(eta)])."""
    q_values = np.asarray(q_values, dtype=np.float64)
    out = np.zeros((len(q_values), L + 1), dtype=np.float64)
    xi, wi = np.polynomial.legendre.leggauss(600)
    density = (beta_true + 2.0) / 4.0 * ((1.0 + xi) / 2.0) ** (beta_true / 2.0)
    scale = 4.0 * np.pi * C
    for l in range(L + 1):
        EP = np.sum(eval_legendre(l, xi) * density * wi)
        out[:, l] = scale * (q_values ** alpha_true) * (1.0 - EP)
    return out


def _vss_true_b(q, theta, alpha, beta, C):
    """Analytic VSS kernel b(q, theta) = sqrt(4C) q^{(a-1)/2} cos(theta/2)^{(b+2)/2}."""
    q = np.asarray(q, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    return (np.sqrt(4.0 * C) * q ** ((alpha - 1) / 2.0)
            * (np.cos(theta / 2.0)) ** ((beta + 2) / 2.0))


def _vss_true_b_theta(q, theta, alpha, beta, C):
    """theta-derivative of the analytic VSS kernel."""
    q = np.asarray(q, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    return (np.sqrt(4.0 * C) * q ** ((alpha - 1) / 2.0)
            * ((beta + 2) / 2.0) * (np.cos(theta / 2.0)) ** (beta / 2.0)
            * (-np.sin(theta / 2.0) / 2.0))


def _fitted_lambda_limit(model, q_values, n_theta=800):
    """l -> infinity limit of lambda_l(q) = q sigma_total(q), same quadrature
    as ``compute_lambda`` so the difference lambda_l - lim cancels cleanly."""
    q_values = np.asarray(q_values, dtype=np.float64).ravel()
    xi, wi = np.polynomial.legendre.leggauss(n_theta)
    theta_pts = 0.5 * np.pi * (xi + 1.0)
    wtheta = 0.5 * np.pi * wi
    out = np.zeros_like(q_values)
    b0_sq = model.compute_b0(q_values) ** 2
    for i, qi in enumerate(q_values):
        q_arr = np.full_like(theta_pts, qi)
        h = model.compute_h(q_arr, theta_pts)
        ht = model.compute_h_theta(q_arr, theta_pts)
        w = np.maximum(h, 0.0) * np.abs(ht)
        out[i] = 2.0 * np.pi * qi * b0_sq[i] * np.sum(w * wtheta)
    return out


def make_plots(model, save_dir: Path, args, C: float):
    """Reproduce the two diagnostic figures (result + eigen), polished.

    * ``<opt-name>_result.png``: b, b_theta, sigma, sigma*sin(theta) with the
      analytic VSS overlaid (dashed) and the absolute errors underneath.
    * ``<opt-name>_eigen.png``: per-l eigenvalues theory vs fitted, their
      relative error, and the convergence lambda_l -> q sigma_total.
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    alpha_true, beta_true = args.alpha_true, args.beta_true
    q_min, Q = args.q_min, args.Q
    L = args.l_max

    q_plot = np.linspace(q_min, Q, 160)
    theta_full = np.linspace(0.001, np.pi - 0.001, 240)
    theta_sig = np.linspace(0.01, np.pi - 0.01, 240)
    q_list = [0.5, 1.0, 2.0, 5.0]
    palette = plt.cm.viridis(np.linspace(0.05, 0.85, len(q_list)))

    # ---------- Figure 1: result ----------
    fig, axes = plt.subplots(2, 4, figsize=(23, 10.5))
    fig.suptitle(f'SpectraL1 fit quality  (alpha={alpha_true}, beta={beta_true}, C={C:.4g})',
                 fontsize=15, fontweight='bold')
    for qv, cq in zip(q_list, palette):
        qa_full = np.full_like(theta_full, qv)
        qa_sig = np.full_like(theta_sig, qv)
        b_fit = model.compute_b(qa_full, theta_full)
        b_true = _vss_true_b(qv, theta_full, alpha_true, beta_true, C)
        bt_fit = model.compute_b_theta(qa_full, theta_full)
        bt_true = _vss_true_b_theta(qv, theta_full, alpha_true, beta_true, C)
        sigma_fit = model.compute_sigma_diff(qa_sig, theta_sig)
        sigma_true = C * (beta_true + 2) / 2 * qv ** (alpha_true - 1) * (np.cos(theta_sig / 2)) ** beta_true
        ssin_fit = model.compute_sigma_diff(qa_full, theta_full) * np.sin(theta_full)
        ssin_true = (C * (beta_true + 2) / 2 * qv ** (alpha_true - 1)
                     * (np.cos(theta_full / 2)) ** beta_true) * np.sin(theta_full)

        axes[0, 0].plot(theta_full, b_true, '--', color=cq, lw=1.3)
        axes[0, 0].plot(theta_full, b_fit, '-', color=cq, lw=1.8, label=f'q={qv}')
        axes[0, 1].plot(theta_full, bt_true, '--', color=cq, lw=1.3)
        axes[0, 1].plot(theta_full, bt_fit, '-', color=cq, lw=1.8, label=f'q={qv}')
        axes[0, 2].plot(theta_sig, sigma_true, '--', color=cq, lw=1.3)
        axes[0, 2].plot(theta_sig, sigma_fit, '-', color=cq, lw=1.8, label=f'q={qv}')
        axes[0, 3].plot(theta_full, ssin_true, '--', color=cq, lw=1.3)
        axes[0, 3].plot(theta_full, ssin_fit, '-', color=cq, lw=1.8, label=f'q={qv}')

        axes[1, 0].plot(theta_full, np.abs(b_fit - b_true), '-', color=cq, lw=1.6, label=f'q={qv}')
        axes[1, 1].plot(theta_full, np.abs(bt_fit - bt_true), '-', color=cq, lw=1.6, label=f'q={qv}')
        axes[1, 2].plot(theta_sig, np.abs(sigma_fit - sigma_true), '-', color=cq, lw=1.6, label=f'q={qv}')
        axes[1, 3].plot(theta_full, np.abs(ssin_fit - ssin_true), '-', color=cq, lw=1.6, label=f'q={qv}')

    val_titles = [r'$b(q,\theta)$', r'$\partial b/\partial\theta$',
                  r'$\sigma(q,\theta)$', r'$\sigma(q,\theta)\,\sin\theta$']
    err_titles = [r'Abs error $|b|$', r'Abs error $|\partial b/\partial\theta|$',
                  r'Abs error $|\sigma|$', r'Abs error $|\sigma\sin\theta|$']
    for j in range(4):
        axes[0, j].set_title(val_titles[j] + '\n(dashed=theory, solid=fit)', fontsize=11)
        axes[0, j].set_xlabel(r'$\theta$'); axes[0, j].legend(fontsize=8, ncol=2, framealpha=0.6)
        axes[1, j].set_yscale('log'); axes[1, j].set_title(err_titles[j], fontsize=11)
        axes[1, j].set_xlabel(r'$\theta$'); axes[1, j].set_ylabel('absolute error')
        axes[1, j].legend(fontsize=8, framealpha=0.6)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    result_path = save_dir / f'{args.opt_name}_result.png'
    fig.savefig(result_path, dpi=150); plt.close(fig)
    print(f"  saved: {result_path}")

    # ---------- Figure 2: eigen ----------
    lambdas_plot, _, _ = model.compute_lambda(q_plot, L=L, n_theta=500)
    lambda_theo_plot = theory_lambda_values(q_plot, L, alpha_true, beta_true, C=C)
    l_list = list(range(1, min(L, 5) + 1))
    n_l = len(l_list)

    fig_e = plt.figure(figsize=(4.6 * n_l, 12.5))
    fig_e.suptitle('SpectraL1 eigenvalues $\\lambda_l(q)$: theory vs fitted',
                   fontsize=15, fontweight='bold')
    gs = fig_e.add_gridspec(3, n_l, height_ratios=[1.0, 1.0, 1.1])
    for i, l in enumerate(l_list):
        color = plt.cm.tab10(i)
        ax_v = fig_e.add_subplot(gs[0, i])
        ax_v.plot(q_plot, lambda_theo_plot[:, l], 'k--', lw=1.8, label='Theory')
        ax_v.plot(q_plot, lambdas_plot[:, l], '-', color=color, lw=1.8, label='Fitted')
        ax_v.set_title(rf'$\lambda_{{{l}}}(q)$', fontsize=12)
        ax_v.set_xlabel(r'$q$'); ax_v.set_ylabel(rf'$\lambda_{{{l}}}(q)$')
        ax_v.legend(fontsize=9, framealpha=0.6)

        ax_r = fig_e.add_subplot(gs[1, i])
        rel = np.abs(lambdas_plot[:, l] - lambda_theo_plot[:, l]) / np.maximum(np.abs(lambda_theo_plot[:, l]), 1e-12)
        ax_r.plot(q_plot, rel, '-', color=color, lw=1.8)
        ax_r.set_yscale('log'); ax_r.set_title(rf'Relative error of $\lambda_{{{l}}}(q)$', fontsize=12)
        ax_r.set_xlabel(r'$q$'); ax_r.set_ylabel('relative error')

    L_conv = 10
    n_theta_conv = 800
    lambdas_conv, _, _ = model.compute_lambda(q_plot, L=L_conv, n_theta=n_theta_conv)
    lam_limit = _fitted_lambda_limit(model, q_plot, n_theta=n_theta_conv)
    ax_c = fig_e.add_subplot(gs[2, :])
    conv_colors = plt.cm.viridis(np.linspace(0.0, 0.95, L_conv))
    for l in range(1, L_conv + 1):
        ax_c.plot(q_plot, np.abs(lambdas_conv[:, l] - lam_limit), color=conv_colors[l - 1],
                  lw=1.3, label=f'l={l}')
    ax_c.set_yscale('log')
    ax_c.set_title(r'$|\lambda_l(q)-\lim_{l\to\infty}\lambda_l(q)|$   '
                   r'($\lim = q\,\sigma_{\mathrm{total}}(q)$, $l=1\ldots10$)', fontsize=12)
    ax_c.set_xlabel(r'$q$'); ax_c.set_ylabel(r'$|\lambda_l(q)-\lim\lambda_l(q)|$')
    ax_c.legend(fontsize=8, ncol=10, framealpha=0.6)
    fig_e.tight_layout(rect=(0, 0, 1, 0.97))
    eigen_path = save_dir / f'{args.opt_name}_eigen.png'
    fig_e.savefig(eigen_path, dpi=150); plt.close(fig_e)
    print(f"  saved: {eigen_path}")


def _report_fit_quality(coef_path, model, hp: Level1Hyperparams,
                        save_dir: Path, opt_name: str, device: str,
                        eval_opts: dict) -> None:
    """Report eigenvalues / Green function and (optionally) draw diagnostics.

    Called by :func:`run_fit` (the module-level entry the pipeline orchestrator
    invokes), so the fit stage can be inspected identically whether it is driven
    from the orchestrator or called directly.
    """
    # load_eigenvalue_fn is exactly what the NF training loop will call; here we
    # exercise the same entry point once and reuse its bound evaluator.
    lambda_fn = load_eigenvalue_fn(coef_path, device=device,
                                   n_theta=eval_opts['n_theta_eval'],
                                   signed=eval_opts['signed'])
    evaluator = lambda_fn.evaluator

    # --- eigenvalues in tensor format for requested l and q ---
    L = eval_opts['l_max']
    q_eval = np.asarray(eval_opts['q_eval'], dtype=np.float64)
    q_tensor = torch.as_tensor(q_eval, dtype=torch.float64, device=device)
    l_list = list(range(L + 1))

    lam = lambda_fn(l_list, q_tensor)
    lam_theo = theory_lambda_values(q_eval, L, eval_opts['alpha_true'],
                                    eval_opts['beta_true'], C=eval_opts['C'])
    lam_np = lam.detach().cpu().numpy()

    tag = 'signed' if eval_opts['signed'] else 'abs'
    print("\n" + "=" * 60)
    print(f"Eigenvalues lambda_l(q)  [{tag}]  (tensor shape {tuple(lam.shape)})")
    print("=" * 60)
    print("  l  " + "".join(f"  q={qv:<6.2f}" for qv in q_eval))
    for i, l in enumerate(l_list):
        row = "".join(f"  {lam_np[j, i]:>9.5f}" for j in range(len(q_eval)))
        print(f"  {l:<2d}" + row)

    print("\nRelative error vs analytic VSS:")
    for l in range(1, L + 1):
        rel = np.abs(lam_np[:, l] - lam_theo[:, l]) / np.maximum(np.abs(lam_theo[:, l]), 1e-12)
        print(f"  l={l}: max={rel.max():.4e}, mean={rel.mean():.4e}, "
              f"q={q_eval[0]:.3g} -> {rel[0]:.4e}")

    # --- Green function (tensor) ---
    mu = torch.linspace(-1.0, 1.0, eval_opts['green_n_mu'], dtype=torch.float64, device=device)
    green = evaluator.compute_green(eval_opts['green_lmax'], eval_opts['green_dt'], mu, q_tensor,
                                    n_theta=eval_opts['n_theta_eval'], signed=eval_opts['signed'])
    green_np = green.detach().cpu().numpy()
    sigma_tot_np = evaluator.sigma_total(q_tensor, n_theta=eval_opts['n_theta_eval']).detach().cpu().numpy()
    print("\n" + "=" * 60)
    print(f"Green function G(q, mu)  (l_max={eval_opts['green_lmax']}, Delta_t={eval_opts['green_dt']}, "
          f"tensor shape {tuple(green.shape)})")
    print("=" * 60)
    print(f"{'q':>8s}  {'sigma_total':>12s}  {'G_min':>10s}  {'G_max':>10s}  {'G(mu=1)':>10s}")
    for j, qv in enumerate(q_eval):
        print(f"{qv:>8.3f}  {sigma_tot_np[j]:>12.5f}  {green_np[j].min():>10.5f}  "
              f"{green_np[j].max():>10.5f}  {green_np[j, -1]:>10.5f}")

    # --- plots (fit quality + eigenvalues) ---
    # Evaluation results (eigenvalues / Green function) are shown above and drawn
    # in the figures below; they are intentionally NOT persisted to disk -- only
    # the model itself is (the fit quality has already been validated).
    if eval_opts['plot']:
        print("\nGenerating plots...")
        plot_args = argparse.Namespace(
            alpha_true=eval_opts['alpha_true'], beta_true=eval_opts['beta_true'],
            q_min=hp.q_min, Q=hp.Q, l_max=L, opt_name=opt_name,
        )
        make_plots(model, save_dir, plot_args, C=eval_opts['C'])


def run_fit(hp: Level1Hyperparams,
            samples,
            save_dir,
            opt_name: str = 'SpectraL1',
            device: str = 'cpu',
            eval_opts: dict | None = None,
            verbose: bool = True):
    """Fit a LEVEL 1 model from *externally supplied* samples and persist it.

    This is the module-level entry the pipeline orchestrator calls.

    Parameters
    ----------
    hp       : Level1Hyperparams (problem grid + capacity + optimizer settings).
    samples  : 4-tuple ``(q_angle, theta, q_sigma, sigma_total)`` as returned by
               ``sample.VSSModel.sample`` / ``sample.sample``.
    save_dir : output directory; the coefficients / config / plots are written
               here directly (the orchestrator supplies one unified run folder).
    eval_opts: when given, also report eigenvalues / Green function and draw the
               diagnostic figures (useful for a fit-only inspection run).

    Returns
    -------
    Path to the saved ``<opt_name>_coefficients.npz`` (consumed by the NF stage).
    """
    save_dir = Path(save_dir)
    q_angle, theta, q_sigma, sigma_total = samples

    print("\nTraining LEVEL 1 model (optimization records below)...")
    model, params = train_level1(hp, q_angle, theta, q_sigma, sigma_total, verbose=verbose)
    coef_path = params.save(save_dir / opt_name)
    print(f"\nSaved coefficients (a/d0/D): {coef_path}")
    print(f"Saved fitting-stage config + hyperparameters (json): "
          f"{Level1Params._resolve_paths(coef_path)[1]}")

    if eval_opts is not None:
        _report_fit_quality(coef_path, model, hp, save_dir, opt_name, device, eval_opts)

    return coef_path
