"""
Boltzmann collision kernel regression -- Method 2 LEVEL 1.

LEVEL 1 implements the structural split

    b(q, theta) = b0(q) * h(q, theta),

where
    b0(q)       : positive scale learned from sigma_total samples;
    h(q, theta) : normalized angular shape learned from angle samples.

Endpoint constraints are hard-coded:
    h(q, 0) = 1,   h(q, pi) = 0,
so
    b(q, 0) = b0(q),   b(q, pi) = 0.

The angular KL loss uses only h:
    J_KL = - mean log( - h(q_i, theta_i) * partial_theta h(q_i, theta_i) ).

Optional ridge-type cross-section regularization:
    R_sigma = mean [ b(q,theta) * partial_theta b(q,theta) / sin(theta) ]^2.

The angular mean square can be computed either with respect to dtheta or the
natural Boltzmann angular measure deta = -sin(theta)dtheta. The default in this
file is the eta-measure version, i.e. int sigma(q,eta)^2 deta dq.

Because b=b0*h, the exact raw form equals b0(q)^4 times
[h*partial_theta h/sin(theta)]^2. The implementation supports both
``raw`` and scale-normalized ``normalized`` modes.

The scale b0(q) is fitted independently from total cross-section data:
    R_j = sqrt(sigma_total(q_j) / pi),   b0(q_j) ~= R_j.

LEVEL 1 is initialized by first fitting a q-independent LEVEL 0 shape h0(theta),
then learning a weak q-dependent correction

    h(q, theta) = h0(theta)
                  + sum_{m,r} D[m,r] Z_m(u(q)) chi_r(theta),

with centered B-spline basis Z_m(u)=B_m(u)-mean(B_m). This avoids letting the
correction absorb the global shape already learned by h0.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import eval_legendre
from scipy.optimize import minimize


# ============================================================
# Basic helpers
# ============================================================

def _safe_signed(x: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(np.abs(x) > eps, x, eps * np.where(x >= 0, 1.0, -1.0))


def _eval_legendre_derivative(r: int, x: np.ndarray) -> np.ndarray:
    """Analytic derivative P_r'(x)."""
    x = np.asarray(x, dtype=np.float64)
    if r == 0:
        return np.zeros_like(x)
    out = np.empty_like(x)
    eps = 1e-12
    mid = np.abs(1.0 - np.abs(x)) > eps
    if mid.any():
        xm = x[mid]
        out[mid] = r * (eval_legendre(r - 1, xm) - xm * eval_legendre(r, xm)) / (1.0 - xm ** 2)
    right = x >= 1.0 - eps
    left = x <= -1.0 + eps
    if right.any():
        out[right] = r * (r + 1) / 2.0
    if left.any():
        out[left] = ((-1) ** (r + 1)) * r * (r + 1) / 2.0
    return out


def _eval_legendre_derivative2(r: int, x: np.ndarray) -> np.ndarray:
    """Analytic second derivative P_r''(x)."""
    x = np.asarray(x, dtype=np.float64)
    if r <= 1:
        return np.zeros_like(x)
    out = np.empty_like(x)
    eps = 1e-12
    mid = np.abs(1.0 - np.abs(x)) > eps
    if mid.any():
        xm = x[mid]
        Pr = eval_legendre(r, xm)
        dPr = _eval_legendre_derivative(r, xm)
        out[mid] = (2.0 * xm * dPr - r * (r + 1) * Pr) / (1.0 - xm ** 2)
    right = x >= 1.0 - eps
    left = x <= -1.0 + eps
    coeff = r * (r - 1) * (r + 1) * (r + 2) / 8.0
    if right.any():
        out[right] = coeff
    if left.any():
        out[left] = ((-1) ** r) * coeff
    return out


def _make_unit_knots(n_basis: int, degree: int = 3) -> np.ndarray:
    """Open clamped knots on [0,1] for a B-spline basis."""
    if n_basis <= degree:
        raise ValueError("n_basis must be larger than degree")
    n_interior = n_basis - degree - 1
    if n_interior > 0:
        interior = np.linspace(0.0, 1.0, n_interior + 2)[1:-1]
    else:
        interior = np.array([], dtype=np.float64)
    return np.concatenate([np.zeros(degree + 1), interior, np.ones(degree + 1)])


# ============================================================
# B-spline basis in u = normalized log(q)
# ============================================================

class _UnitBSplineBasis:
    """Cubic B-spline basis on u in [0,1], with derivative wrt u."""

    def __init__(self, n_basis: int, degree: int = 3):
        self.n_basis = int(n_basis)
        self.degree = int(degree)
        self.knots = _make_unit_knots(self.n_basis, self.degree)
        self._splines = [
            BSpline(self.knots, np.eye(self.n_basis)[i], self.degree, extrapolate=False)
            for i in range(self.n_basis)
        ]
        self._dsplines = [sp.derivative(1) for sp in self._splines]

    def basis(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64).ravel()
        u_safe = np.clip(u, 0.0, 1.0)
        B = np.column_stack([sp(u_safe) for sp in self._splines])
        B = np.nan_to_num(B, nan=0.0)
        mask_left = u_safe <= 0.0
        if mask_left.any():
            B[mask_left, :] = 0.0
            B[mask_left, 0] = 1.0
        mask_right = u_safe >= 1.0
        if mask_right.any():
            B[mask_right, :] = 0.0
            B[mask_right, -1] = 1.0
        return B

    def dbasis_du(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64).ravel()
        u_safe = np.clip(u, 0.0, 1.0)
        dB = np.column_stack([sp(u_safe) for sp in self._dsplines])
        dB = np.nan_to_num(dB, nan=0.0)
        return dB


class _LogScaleSpline:
    """Fit log b0(q) with cubic B-splines in normalized log q."""

    def __init__(self, q_min: float, Q: float, n_basis: int = 18, ridge: float = 1e-10):
        self.q_min = float(q_min)
        self.Q = float(Q)
        self.n_basis = int(n_basis)
        self.ridge = float(ridge)
        self.basis_u = _UnitBSplineBasis(self.n_basis, degree=3)
        self.a = None

    def u(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).ravel()
        q_safe = np.clip(q, self.q_min, self.Q)
        return (np.log(q_safe) - np.log(self.q_min)) / (np.log(self.Q) - np.log(self.q_min))

    def basis(self, q: np.ndarray) -> np.ndarray:
        return self.basis_u.basis(self.u(q))

    def fit(self, q_sigma: np.ndarray, sigma_total: np.ndarray) -> None:
        q_sigma = np.asarray(q_sigma, dtype=np.float64).ravel()
        sigma_total = np.asarray(sigma_total, dtype=np.float64).ravel()
        eps = 1e-14
        R = np.sqrt(np.maximum(sigma_total, eps) / np.pi)
        y = np.log(np.maximum(R, eps))
        B = self.basis(q_sigma)
        # Solve the ridge least squares  min ||B a - y||^2 + ridge ||a||^2  via
        # lstsq on the augmented system  [B; sqrt(ridge) I] a = [y; 0].  This is
        # equivalent to the normal equations (B^T B + ridge I) a = B^T y but,
        # being QR/SVD-based, it never forms B^T B and so avoids squaring the
        # condition number of B (more stable for ill-conditioned / large-basis fits).
        if self.ridge > 0.0:
            B_aug = np.vstack([B, np.sqrt(self.ridge) * np.eye(self.n_basis)])
            y_aug = np.concatenate([y, np.zeros(self.n_basis)])
        else:
            B_aug, y_aug = B, y
        self.a, *_ = np.linalg.lstsq(B_aug, y_aug, rcond=None)

    def log_b0(self, q: np.ndarray) -> np.ndarray:
        if self.a is None:
            raise RuntimeError("Scale spline has not been fitted yet.")
        return self.basis(q) @ self.a

    def b0(self, q: np.ndarray) -> np.ndarray:
        return np.exp(self.log_b0(q))


# ============================================================
# Angular basis
# ============================================================

def _eval_shape_basis(theta: np.ndarray, K: int):
    """
    Evaluate angular endpoint-preserving basis chi_r and derivatives.

    h0(theta) = 1-x + sum_{r=1}^K d0_r chi_r(x)
    correction uses the same chi_r.

    chi_r(x) = x(1-x) P_{r-1}(2x-1), x=theta/pi.

    Returns:
        base:       1-x, shape (N,)
        base_t:    -1/pi, shape (N,)
        X:          chi_r, shape (N,K)
        Xt:         d chi_r / d theta, shape (N,K)
        Xtt:        d^2 chi_r / d theta^2, shape (N,K)
    """
    theta = np.asarray(theta, dtype=np.float64).ravel()
    x = theta / np.pi
    y = 2.0 * x - 1.0
    f = x * (1.0 - x)
    fp = 1.0 - 2.0 * x
    fpp = -2.0

    base = 1.0 - x
    base_t = -np.ones_like(theta) / np.pi

    X = np.zeros((len(theta), K), dtype=np.float64)
    Xt = np.zeros_like(X)
    Xtt = np.zeros_like(X)
    for r in range(1, K + 1):
        n = r - 1
        P = eval_legendre(n, y)
        Py = _eval_legendre_derivative(n, y)
        Pyy = _eval_legendre_derivative2(n, y)
        chi_x = fp * P + f * 2.0 * Py
        chi_xx = fpp * P + 4.0 * fp * Py + 4.0 * f * Pyy
        X[:, r - 1] = f * P
        Xt[:, r - 1] = chi_x / np.pi
        Xtt[:, r - 1] = chi_xx / (np.pi ** 2)
    return base, base_t, X, Xt, Xtt


# ============================================================
# LEVEL 1 solver
# ============================================================

class CollisionKernelMethod2Level1:
    """
    Method 2 LEVEL 1 solver.

    b(q,theta) = b0(q) h(q,theta),

    h(q,theta) = h0(theta)
                 + sum_{m=0}^{M_h-1} sum_{r=1}^K D[m,r] Z_m(u(q)) chi_r(theta),

    where h0(theta) is first fitted as LEVEL 0 and Z_m is a centered B-spline
    basis in u=normalized log(q). The correction is initialized at zero.
    """

    def __init__(self, Q: float, q_min: float = 0.05,
                 K: int = 6, n_scale_basis: int = 18, n_shape_basis: int = 5,
                 n_quad_u: int = 60, n_quad_theta: int = 160,
                 scale_ridge: float = 1e-10,
                 theta_sigma_eps: float = 0.01):
        self.Q = float(Q)
        self.q_min = float(q_min)
        self.K = int(K)
        self.n_shape_basis = int(n_shape_basis)
        self.scale = _LogScaleSpline(q_min=q_min, Q=Q, n_basis=n_scale_basis, ridge=scale_ridge)
        if not (0.0 < theta_sigma_eps < 0.5 * np.pi):
            raise ValueError("theta_sigma_eps must lie in (0, pi/2).")
        self.theta_sigma_eps = float(theta_sigma_eps)
        self.shape_basis_u = _UnitBSplineBasis(n_shape_basis, degree=3)

        # quadrature in u and theta for regularization
        xi_u, wi_u = np.polynomial.legendre.leggauss(n_quad_u)
        self._u_quad = 0.5 * (xi_u + 1.0)
        self._wu = 0.5 * wi_u  # integrates over [0,1]

        xi_t, wi_t = np.polynomial.legendre.leggauss(n_quad_theta)
        self._theta_quad = 0.5 * np.pi * (xi_t + 1.0)
        self._wt = 0.5 * np.pi * wi_t

        # centered q-shape basis Z_m(u)=B_m(u)-mean_m
        Bq = self.shape_basis_u.basis(self._u_quad)
        dBq = self.shape_basis_u.dbasis_du(self._u_quad)
        self._B_mean = np.sum(Bq * self._wu[:, None], axis=0) / np.sum(self._wu)
        self._Z_quad = Bq - self._B_mean[None, :]
        self._dZ_quad = dBq

        self._base_tq, self._base_theta_tq, self._X_tq, self._Xt_tq, self._Xtt_tq = _eval_shape_basis(
            self._theta_quad, self.K
        )

        # Separate interior quadrature for the cross-section ridge term.
        # The factor 1/sin(theta) is ill-conditioned at the endpoints, so the
        # mean-square term is defined on [eps, pi-eps]. The plotting interval
        # uses the same cutoff by default.
        a_sig = self.theta_sigma_eps
        b_sig = np.pi - self.theta_sigma_eps
        self._theta_sigma_quad = 0.5 * ((b_sig - a_sig) * xi_t + (b_sig + a_sig))
        self._wt_sigma = 0.5 * (b_sig - a_sig) * wi_t
        self._sigma_theta_length = b_sig - a_sig
        (self._base_sig, self._base_theta_sig, self._X_sig,
         self._Xt_sig, self._Xtt_sig) = _eval_shape_basis(self._theta_sigma_quad, self.K)
        self._sin_sig = np.sin(self._theta_sigma_quad)

        # Eta-measure quadrature for the cross-section ridge:
        #   int_{-1}^{1} sigma(q,eta)^2 deta.
        # Gauss-Legendre nodes never hit eta=+-1, so there is no direct endpoint division.
        eta_sig, w_eta_sig = np.polynomial.legendre.leggauss(n_quad_theta)
        self._eta_sigma_quad = eta_sig
        self._theta_sigma_quad_eta = np.arccos(eta_sig)
        self._wt_sigma_eta = w_eta_sig
        self._sigma_eta_length = 2.0
        (self._base_sig_eta, self._base_theta_sig_eta, self._X_sig_eta,
         self._Xt_sig_eta, self._Xtt_sig_eta) = _eval_shape_basis(self._theta_sigma_quad_eta, self.K)
        self._sin_sig_eta = np.sqrt(np.maximum(1.0 - eta_sig ** 2, 1e-14))

        self.d0 = None  # (K,)
        self.D = None   # (n_shape_basis, K)

    # ---------------- u/q basis ----------------
    def _u(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).ravel()
        q_safe = np.clip(q, self.q_min, self.Q)
        return (np.log(q_safe) - np.log(self.q_min)) / (np.log(self.Q) - np.log(self.q_min))

    def _Z(self, q: np.ndarray) -> np.ndarray:
        B = self.shape_basis_u.basis(self._u(q))
        return B - self._B_mean[None, :]

    # ---------------- scale ----------------
    def fit_scale(self, q_sigma: np.ndarray, sigma_total: np.ndarray) -> None:
        self.scale.fit(q_sigma, sigma_total)

    def compute_b0(self, q: np.ndarray) -> np.ndarray:
        return self.scale.b0(q)

    # ---------------- base and full shape ----------------
    def _h0_ht0_htt0(self, d0: np.ndarray, theta: np.ndarray):
        base, base_t, X, Xt, Xtt = _eval_shape_basis(theta, self.K)
        h0 = base + X @ d0
        ht0 = base_t + Xt @ d0
        htt0 = Xtt @ d0
        return h0, ht0, htt0

    def _h_ht_htt_given(self, d0: np.ndarray, D: np.ndarray, q: np.ndarray, theta: np.ndarray):
        q = np.asarray(q, dtype=np.float64).ravel()
        theta = np.asarray(theta, dtype=np.float64).ravel()
        if len(q) != len(theta):
            if len(q) == 1:
                q = np.full_like(theta, q[0], dtype=np.float64)
            elif len(theta) == 1:
                theta = np.full_like(q, theta[0], dtype=np.float64)
            else:
                raise ValueError("q and theta must have the same length, or one of them must be scalar-like.")
        h0, ht0, htt0 = self._h0_ht0_htt0(d0, theta)
        Z = self._Z(q)
        _, _, X, Xt, Xtt = _eval_shape_basis(theta, self.K)
        corr = np.einsum('nm,mr,nr->n', Z, D, X)
        corr_t = np.einsum('nm,mr,nr->n', Z, D, Xt)
        corr_tt = np.einsum('nm,mr,nr->n', Z, D, Xtt)
        return h0 + corr, ht0 + corr_t, htt0 + corr_tt

    def compute_h(self, q: np.ndarray, theta: np.ndarray) -> np.ndarray:
        if self.d0 is None or self.D is None:
            raise RuntimeError("Model has not been fitted yet.")
        h, _, _ = self._h_ht_htt_given(self.d0, self.D, q, theta)
        return h

    def compute_h_theta(self, q: np.ndarray, theta: np.ndarray) -> np.ndarray:
        if self.d0 is None or self.D is None:
            raise RuntimeError("Model has not been fitted yet.")
        _, ht, _ = self._h_ht_htt_given(self.d0, self.D, q, theta)
        return ht

    def _sigma_ridge_quadrature(self, sigma_ridge_measure: str):
        """Return angular quadrature arrays for the sigma ridge term.

        sigma_ridge_measure='eta' corresponds to
            int_{-1}^{1} sigma(q,eta)^2 deta,
        while 'theta' corresponds to
            int_{eps}^{pi-eps} sigma(q,theta)^2 dtheta.
        """
        if sigma_ridge_measure == 'theta':
            return (self._base_sig, self._base_theta_sig, self._X_sig,
                    self._Xt_sig, self._Xtt_sig, self._wt_sigma,
                    self._sigma_theta_length, self._sin_sig)
        if sigma_ridge_measure == 'eta':
            return (self._base_sig_eta, self._base_theta_sig_eta, self._X_sig_eta,
                    self._Xt_sig_eta, self._Xtt_sig_eta, self._wt_sigma_eta,
                    self._sigma_eta_length, self._sin_sig_eta)
        raise ValueError("sigma_ridge_measure must be 'eta' or 'theta'.")

    # ============================================================
    # LEVEL 0 base-shape objective
    # ============================================================
    def _objective_base_shape(self, d0: np.ndarray,
                              base_data: np.ndarray, base_t_data: np.ndarray,
                              X_data: np.ndarray, Xt_data: np.ndarray,
                              alpha_smooth: float, alpha_smooth2: float,
                              alpha_sigma_ridge: float, sigma_ridge_factor: float,
                              sigma_ridge_measure: str, delta_pos: float, gamma_mono: float, eta_valid: float):
        eps = 1e-10
        N = len(base_data)
        grad = np.zeros_like(d0)
        h = base_data + X_data @ d0
        ht = base_t_data + Xt_data @ d0
        valid = (h > eps) & (ht < -eps)
        active = valid.astype(np.float64)
        z = np.full(N, eps)
        z[valid] = -h[valid] * ht[valid]
        J_KL = -np.mean(np.log(np.maximum(z, eps)))
        inv_h = active / _safe_signed(h, eps)
        inv_ht = active / _safe_signed(ht, eps)
        grad += -(1.0 / N) * (X_data.T @ inv_h + Xt_data.T @ inv_ht)

        viol_h = np.maximum(eps - h, 0.0)
        viol_ht = np.maximum(ht + eps, 0.0)
        R_valid = np.mean(viol_h ** 2 + viol_ht ** 2)
        grad += eta_valid * (2.0 / N) * ((X_data.T @ (-viol_h)) + (Xt_data.T @ viol_ht))

        hq = self._base_tq + self._X_tq @ d0
        htq = self._base_theta_tq + self._Xt_tq @ d0
        httq = self._Xtt_tq @ d0
        wt = self._wt
        length = np.pi

        neg_h = np.maximum(-hq, 0.0)
        above_h = np.maximum(hq - 1.0, 0.0)
        R_pos = np.sum((neg_h ** 2 + above_h ** 2) * wt) / length
        grad += delta_pos * (2.0 / length) * (self._X_tq.T @ ((-neg_h + above_h) * wt))

        pos_ht = np.maximum(htq, 0.0)
        R_mono = np.sum(pos_ht ** 2 * wt) / length
        grad += gamma_mono * (2.0 / length) * (self._Xt_tq.T @ (pos_ht * wt))

        R_smooth = np.sum(htq ** 2 * wt) / length
        grad += alpha_smooth * (2.0 / length) * (self._Xt_tq.T @ (htq * wt))

        R_smooth2 = np.sum(httq ** 2 * wt) / length
        grad += alpha_smooth2 * (2.0 / length) * (self._Xtt_tq.T @ (httq * wt))

        # Ridge-type mean square of the differential-cross-section factor.
        # normalized mode: [h * partial_theta h / sin(theta)]^2
        # raw mode:        mean_q b0(q)^4 times the normalized expression.
        # measure='eta':   int sigma(q,eta)^2 deta, natural for the Boltzmann kernel.
        (base_s, base_theta_s, Xs, Xts, _Xtts, wt_sig, sigma_length, sin_sig) = \
            self._sigma_ridge_quadrature(sigma_ridge_measure)
        hs = base_s + Xs @ d0
        hts = base_theta_s + Xts @ d0
        gs = hs * hts / sin_sig
        R_sigma_ridge = sigma_ridge_factor * np.sum(gs ** 2 * wt_sig) / sigma_length
        dg_dd = (Xs * hts[:, None] + hs[:, None] * Xts) / sin_sig[:, None]
        grad += (alpha_sigma_ridge * sigma_ridge_factor * 2.0 / sigma_length
                 * (dg_dd.T @ (gs * wt_sig)))

        loss = (J_KL + eta_valid * R_valid + delta_pos * R_pos + gamma_mono * R_mono
                + alpha_smooth * R_smooth + alpha_smooth2 * R_smooth2
                + alpha_sigma_ridge * R_sigma_ridge)
        info = {
            'J_KL': J_KL, 'R_valid': R_valid, 'R_pos': R_pos, 'R_mono': R_mono,
            'R_smooth': R_smooth, 'R_smooth2': R_smooth2,
            'R_sigma_ridge': R_sigma_ridge,
            'n_valid': int(active.sum()), 'h_min': float(hq.min()), 'h_max': float(hq.max()),
            'ht_min': float(htq.min()), 'ht_max': float(htq.max()),
        }
        return loss, grad, info

    def _fit_base_shape(self, theta: np.ndarray,
                        alpha_smooth: float, alpha_smooth2: float,
                        alpha_sigma_ridge: float, sigma_ridge_factor: float,
                        sigma_ridge_measure: str, delta_pos: float, gamma_mono: float, eta_valid: float,
                        n_iter: int, log_every: int, ftol: float,
                        grad_clip: float | None):
        theta = np.asarray(theta, dtype=np.float64).ravel()
        theta = np.clip(theta, 1e-6, np.pi - 1e-6)
        base_data, base_t_data, X_data, Xt_data, _ = _eval_shape_basis(theta, self.K)
        d_init = np.zeros(self.K, dtype=np.float64)
        self._base_iter = 0
        self._last_base_info = {}
        self._last_base_loss = 0.0
        self._last_d0 = d_init.copy()

        def fun(d):
            loss, grad, info = self._objective_base_shape(
                d, base_data, base_t_data, X_data, Xt_data,
                alpha_smooth, alpha_smooth2, alpha_sigma_ridge, sigma_ridge_factor,
                sigma_ridge_measure, delta_pos, gamma_mono, eta_valid)
            if grad_clip is not None:
                grad = np.clip(grad, -grad_clip, grad_clip)
            self._last_base_info = info
            self._last_base_loss = loss
            return loss, grad

        def callback(dk):
            self._base_iter += 1
            self._last_d0 = dk.copy()
            if self._base_iter % log_every == 0:
                info = self._last_base_info
                print(f"base iter {self._base_iter:>5d} | loss={self._last_base_loss:.6e}  "
                      f"J_KL={info['J_KL']:.6f}  R_sm={info['R_smooth']:.4e}  "
                      f"R_sig={info['R_sigma_ridge']:.4e}  R_mono={info['R_mono']:.4e}  n_valid={info['n_valid']}/{len(theta)}")
                print(f"  h0 range: [{info['h_min']:.4e}, {info['h_max']:.4e}], "
                      f"h0_theta range: [{info['ht_min']:.4e}, {info['ht_max']:.4e}]")

        loss0, grad0, info0 = self._objective_base_shape(
            d_init, base_data, base_t_data, X_data, Xt_data,
            alpha_smooth, alpha_smooth2, alpha_sigma_ridge, sigma_ridge_factor,
            sigma_ridge_measure, delta_pos, gamma_mono, eta_valid)
        print(f"初始 base-shape loss={loss0:.6e}")
        print(f"  grad: max={np.max(np.abs(grad0)):.4e}, norm={np.linalg.norm(grad0):.4e}")
        for k, v in info0.items():
            print(f"  {k}={v:.4e}")

        result = minimize(fun, d_init, method='L-BFGS-B', jac=True, callback=callback,
                          options={'maxiter': n_iter, 'ftol': ftol, 'gtol': 1e-9, 'disp': False})
        d0 = result.x.copy() if hasattr(result, 'x') else self._last_d0.copy()
        print(f"base-shape 优化完成: nit={result.nit}, loss={result.fun:.6e}, converged={result.success}")
        return d0, result

    # ============================================================
    # q-dependent correction objective
    # ============================================================
    def _objective_correction(self, D_flat: np.ndarray,
                              d0: np.ndarray,
                              Z_data: np.ndarray,
                              X_data: np.ndarray, Xt_data: np.ndarray, Xtt_data: np.ndarray,
                              h0_data: np.ndarray, ht0_data: np.ndarray,
                              alpha_smooth: float, alpha_smooth2: float,
                              alpha_sigma_ridge: float, sigma_ridge_mode: str,
                              sigma_ridge_q_measure: str, sigma_ridge_measure: str,
                              delta_pos: float, gamma_mono: float, eta_valid: float,
                              alpha_q: float, alpha_amp: float):
        Mh, K = self.n_shape_basis, self.K
        D = D_flat.reshape(Mh, K)
        eps = 1e-10
        N = len(h0_data)
        grad = np.zeros_like(D)

        corr = np.einsum('nm,mr,nr->n', Z_data, D, X_data)
        corr_t = np.einsum('nm,mr,nr->n', Z_data, D, Xt_data)
        h = h0_data + corr
        ht = ht0_data + corr_t

        valid = (h > eps) & (ht < -eps)
        active = valid.astype(np.float64)
        z = np.full(N, eps)
        z[valid] = -h[valid] * ht[valid]
        J_KL = -np.mean(np.log(np.maximum(z, eps)))

        inv_h = active / _safe_signed(h, eps)
        inv_ht = active / _safe_signed(ht, eps)
        grad += -(1.0 / N) * np.einsum('nm,n,nr->mr', Z_data, inv_h, X_data)
        grad += -(1.0 / N) * np.einsum('nm,n,nr->mr', Z_data, inv_ht, Xt_data)

        # data validity barrier
        viol_h = np.maximum(eps - h, 0.0)
        viol_ht = np.maximum(ht + eps, 0.0)
        R_valid = np.mean(viol_h ** 2 + viol_ht ** 2)
        grad += eta_valid * (2.0 / N) * np.einsum('nm,n,nr->mr', Z_data, -viol_h, X_data)
        grad += eta_valid * (2.0 / N) * np.einsum('nm,n,nr->mr', Z_data, viol_ht, Xt_data)

        # quadrature grids
        Zu = self._Z_quad        # (nu,Mh)
        dZu = self._dZ_quad      # (nu,Mh)
        X = self._X_tq           # (nt,K)
        Xt = self._Xt_tq
        Xtt = self._Xtt_tq
        wu = self._wu
        wt = self._wt
        area = np.pi  # u length 1 times theta length pi

        h0q = self._base_tq + self._X_tq @ d0
        ht0q = self._base_theta_tq + self._Xt_tq @ d0
        htt0q = self._Xtt_tq @ d0

        corr_q = np.einsum('am,mr,br->ab', Zu, D, X)
        corr_t_q = np.einsum('am,mr,br->ab', Zu, D, Xt)
        corr_tt_q = np.einsum('am,mr,br->ab', Zu, D, Xtt)
        hq = h0q[None, :] + corr_q
        htq = ht0q[None, :] + corr_t_q
        httq = htt0q[None, :] + corr_tt_q

        neg_h = np.maximum(-hq, 0.0)
        above_h = np.maximum(hq - 1.0, 0.0)
        R_pos = np.einsum('ab,a,b->', neg_h ** 2 + above_h ** 2, wu, wt) / area
        grad += delta_pos * (2.0 / area) * np.einsum('ab,am,br,a,b->mr',
                                                       -neg_h + above_h, Zu, X, wu, wt)

        pos_ht = np.maximum(htq, 0.0)
        R_mono = np.einsum('ab,a,b->', pos_ht ** 2, wu, wt) / area
        grad += gamma_mono * (2.0 / area) * np.einsum('ab,am,br,a,b->mr',
                                                       pos_ht, Zu, Xt, wu, wt)

        R_smooth = np.einsum('ab,a,b->', htq ** 2, wu, wt) / area
        grad += alpha_smooth * (2.0 / area) * np.einsum('ab,am,br,a,b->mr',
                                                         htq, Zu, Xt, wu, wt)

        R_smooth2 = np.einsum('ab,a,b->', httq ** 2, wu, wt) / area
        grad += alpha_smooth2 * (2.0 / area) * np.einsum('ab,am,br,a,b->mr',
                                                          httq, Zu, Xtt, wu, wt)

        # Cross-section ridge.
        # measure='eta' computes int sigma(q,eta)^2 deta, while measure='theta'
        # computes int sigma(q,theta)^2 dtheta on the truncated interior interval.
        (base_s, base_theta_s, Xs, Xts, _Xtts, wt_sig, sigma_length, sin_sig) = \
            self._sigma_ridge_quadrature(sigma_ridge_measure)
        h0s = base_s + Xs @ d0
        ht0s = base_theta_s + Xts @ d0
        corr_s = np.einsum('am,mr,br->ab', Zu, D, Xs)
        corr_ts = np.einsum('am,mr,br->ab', Zu, D, Xts)
        hs = h0s[None, :] + corr_s
        hts = ht0s[None, :] + corr_ts
        gs = hs * hts / sin_sig[None, :]

        q_u = self.q_min * (self.Q / self.q_min) ** self._u_quad
        if sigma_ridge_q_measure == 'uniform_q':
            # dq = q log(Q/q_min) du, normalized by Q-q_min.
            q_measure_weight = q_u * np.log(self.Q / self.q_min) / (self.Q - self.q_min)
        elif sigma_ridge_q_measure == 'log_q':
            # Uniform mean in u = normalized log(q).
            q_measure_weight = np.ones_like(wu)
        else:
            raise ValueError("sigma_ridge_q_measure must be 'uniform_q' or 'log_q'.")

        if sigma_ridge_mode == 'normalized':
            sigma_u_weight = q_measure_weight
        elif sigma_ridge_mode == 'raw':
            sigma_u_weight = q_measure_weight * self.compute_b0(q_u) ** 4
        else:
            raise ValueError("sigma_ridge_mode must be 'raw' or 'normalized'.")

        area_sigma = sigma_length
        R_sigma_ridge = np.einsum('ab,a,b->', gs ** 2, wu * sigma_u_weight,
                                   wt_sig) / area_sigma
        local_dg = (hts[:, :, None] * Xs[None, :, :]
                    + hs[:, :, None] * Xts[None, :, :]) / sin_sig[None, :, None]
        grad += alpha_sigma_ridge * (2.0 / area_sigma) * np.einsum(
            'ab,am,abr,a,b->mr', gs, Zu, local_dg,
            wu * sigma_u_weight, wt_sig)

        # q-shape smoothness in u: h_u = sum D[m,r] Z'_m(u) chi_r(theta)
        hu = np.einsum('am,mr,br->ab', dZu, D, X)
        R_q = np.einsum('ab,a,b->', hu ** 2, wu, wt) / area
        grad += alpha_q * (2.0 / area) * np.einsum('ab,am,br,a,b->mr',
                                                    hu, dZu, X, wu, wt)

        # correction amplitude regularization: keep LEVEL 1 close to LEVEL 0 unless data demands otherwise
        R_amp = np.einsum('ab,a,b->', corr_q ** 2, wu, wt) / area
        grad += alpha_amp * (2.0 / area) * np.einsum('ab,am,br,a,b->mr',
                                                      corr_q, Zu, X, wu, wt)

        loss = (J_KL + eta_valid * R_valid + delta_pos * R_pos + gamma_mono * R_mono
                + alpha_smooth * R_smooth + alpha_smooth2 * R_smooth2
                + alpha_sigma_ridge * R_sigma_ridge
                + alpha_q * R_q + alpha_amp * R_amp)

        info = {
            'J_KL': J_KL, 'R_valid': R_valid, 'R_pos': R_pos, 'R_mono': R_mono,
            'R_smooth': R_smooth, 'R_smooth2': R_smooth2,
            'R_sigma_ridge': R_sigma_ridge, 'R_q': R_q, 'R_amp': R_amp,
            'n_valid': int(active.sum()), 'h_min': float(hq.min()), 'h_max': float(hq.max()),
            'ht_min': float(htq.min()), 'ht_max': float(htq.max()),
            'corr_min': float(corr_q.min()), 'corr_max': float(corr_q.max()),
        }
        return loss, grad.ravel(), info

    def fit(self, q_angle: np.ndarray, theta: np.ndarray,
            q_sigma: np.ndarray, sigma_total: np.ndarray,
            alpha_smooth: float = 0.0, alpha_smooth2: float = 0.0,
            alpha_sigma_ridge: float = 1e-4, sigma_ridge_mode: str = 'raw',
            sigma_ridge_q_measure: str = 'uniform_q', sigma_ridge_measure: str = 'eta',
            delta_pos: float = 50.0, gamma_mono: float = 300.0,
            eta_valid: float = 100.0, alpha_q: float = 3.0, alpha_amp: float = 1e-2,
            n_iter_base: int = 1000, n_iter_corr: int = 2000,
            log_every: int = 50, D_init: np.ndarray | None = None,
            grad_clip: float | None = None, ftol: float = 1e-11,
            fit_base: bool = True):
        """Fit scale, LEVEL 0 base shape, then LEVEL 1 q-dependent correction."""
        q_angle = np.asarray(q_angle, dtype=np.float64).ravel()
        theta = np.asarray(theta, dtype=np.float64).ravel()
        theta = np.clip(theta, 1e-6, np.pi - 1e-6)
        q_sigma = np.asarray(q_sigma, dtype=np.float64).ravel()
        sigma_total = np.asarray(sigma_total, dtype=np.float64).ravel()

        print("Fitting scale b0(q) from sigma_total samples...")
        self.fit_scale(q_sigma, sigma_total)
        if sigma_ridge_mode not in {'raw', 'normalized'}:
            raise ValueError("sigma_ridge_mode must be 'raw' or 'normalized'.")
        if sigma_ridge_q_measure not in {'uniform_q', 'log_q'}:
            raise ValueError("sigma_ridge_q_measure must be 'uniform_q' or 'log_q'.")
        if sigma_ridge_measure not in {'eta', 'theta'}:
            raise ValueError("sigma_ridge_measure must be 'eta' or 'theta'.")
        q_u = self.q_min * (self.Q / self.q_min) ** self._u_quad
        if sigma_ridge_q_measure == 'uniform_q':
            q_measure_weight = q_u * np.log(self.Q / self.q_min) / (self.Q - self.q_min)
        else:
            q_measure_weight = np.ones_like(self._wu)
        if sigma_ridge_mode == 'raw':
            sigma_ridge_factor = float(np.sum((self.compute_b0(q_u) ** 4)
                                               * q_measure_weight * self._wu)
                                       / np.sum(q_measure_weight * self._wu))
        else:
            sigma_ridge_factor = 1.0

        base_data, base_t_data, X_data, Xt_data, Xtt_data = _eval_shape_basis(theta, self.K)
        if fit_base or self.d0 is None:
            print("\nFitting LEVEL 0 base shape h0(theta)...")
            d0, base_result = self._fit_base_shape(
                theta, alpha_smooth, alpha_smooth2, alpha_sigma_ridge,
                sigma_ridge_factor, sigma_ridge_measure, delta_pos, gamma_mono,
                eta_valid, n_iter_base, max(1, log_every), ftol, grad_clip)
            self.d0 = d0.copy()
        else:
            base_result = None

        h0_data = base_data + X_data @ self.d0
        ht0_data = base_t_data + Xt_data @ self.d0
        Z_data = self._Z(q_angle)

        if D_init is None:
            D0 = np.zeros((self.n_shape_basis, self.K), dtype=np.float64)
        else:
            D0 = np.asarray(D_init, dtype=np.float64).reshape(self.n_shape_basis, self.K).copy()

        self._corr_iter = 0
        self._last_corr_info = {}
        self._last_corr_loss = 0.0
        self._last_D = D0.copy()

        def fun(D_flat):
            loss, grad, info = self._objective_correction(
                D_flat, self.d0, Z_data, X_data, Xt_data, Xtt_data, h0_data, ht0_data,
                alpha_smooth, alpha_smooth2, alpha_sigma_ridge, sigma_ridge_mode, sigma_ridge_q_measure,
                sigma_ridge_measure, delta_pos, gamma_mono, eta_valid, alpha_q, alpha_amp)
            if grad_clip is not None:
                grad = np.clip(grad, -grad_clip, grad_clip)
            self._last_corr_loss = loss
            self._last_corr_info = info
            return loss, grad

        def callback(Dk_flat):
            self._corr_iter += 1
            self._last_D = Dk_flat.reshape(self.n_shape_basis, self.K).copy()
            if self._corr_iter % log_every == 0:
                info = self._last_corr_info
                print(f"corr iter {self._corr_iter:>5d} | loss={self._last_corr_loss:.6e}  "
                      f"J_KL={info['J_KL']:.6f}  R_sig={info['R_sigma_ridge']:.4e}  "
                      f"R_q={info['R_q']:.4e}  R_amp={info['R_amp']:.4e}  "
                      f"R_mono={info['R_mono']:.4e}  R_valid={info['R_valid']:.4e}  "
                      f"n_valid={info['n_valid']}/{len(theta)}")
                print(f"  h range: [{info['h_min']:.4e}, {info['h_max']:.4e}], "
                      f"h_theta range: [{info['ht_min']:.4e}, {info['ht_max']:.4e}], "
                      f"corr range: [{info['corr_min']:.4e}, {info['corr_max']:.4e}]")

        loss0, grad0, info0 = self._objective_correction(
            D0.ravel(), self.d0, Z_data, X_data, Xt_data, Xtt_data, h0_data, ht0_data,
            alpha_smooth, alpha_smooth2, alpha_sigma_ridge, sigma_ridge_mode,
            sigma_ridge_q_measure, sigma_ridge_measure, delta_pos, gamma_mono, eta_valid, alpha_q, alpha_amp)
        print("\nInitial LEVEL 1 correction objective:")
        print(f"  loss={loss0:.6e}, grad max={np.max(np.abs(grad0)):.4e}, grad norm={np.linalg.norm(grad0):.4e}")
        for k, v in info0.items():
            print(f"  {k}={v:.4e}")

        result = minimize(fun, D0.ravel(), method='L-BFGS-B', jac=True, callback=callback,
                          options={'maxiter': n_iter_corr, 'ftol': ftol, 'gtol': 1e-9, 'disp': False})
        if result.success or (hasattr(result, 'x') and len(result.x) == self.n_shape_basis * self.K):
            self.D = result.x.reshape(self.n_shape_basis, self.K).copy()
        else:
            self.D = self._last_D.copy()
            print("LEVEL 1 correction optimization may not have converged; using last iterate.")

        print(f"LEVEL 1 correction 优化完成: nit={result.nit}, loss={result.fun:.6e}, converged={result.success}")
        if self._last_corr_info:
            info = self._last_corr_info
            print(f"  J_KL={info['J_KL']:.6f}  R_sig={info['R_sigma_ridge']:.4e}  "
                  f"R_q={info['R_q']:.4e}  R_amp={info['R_amp']:.4e}  "
                  f"R_mono={info['R_mono']:.4e}  R_valid={info['R_valid']:.4e}  "
                  f"n_valid={info['n_valid']}/{len(theta)}")
        return {'base_result': base_result, 'correction_result': result}

    # ---------------- inference ----------------
    def compute_h_theta2(self, q: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Compute the second partial derivative partial^2 h / partial theta^2."""
        if self.d0 is None or self.D is None:
            raise RuntimeError("Model has not been fitted yet.")
        _, _, htt = self._h_ht_htt_given(self.d0, self.D, q, theta)
        return htt

    def compute_b(self, q: np.ndarray, theta: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).ravel()
        theta = np.asarray(theta, dtype=np.float64).ravel()
        return self.compute_b0(q) * self.compute_h(q, theta)

    def compute_b_theta(self, q: np.ndarray, theta: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).ravel()
        theta = np.asarray(theta, dtype=np.float64).ravel()
        return self.compute_b0(q) * self.compute_h_theta(q, theta)

    def compute_sigma_diff(self, q: np.ndarray, theta: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).ravel()
        theta = np.asarray(theta, dtype=np.float64).ravel()
        b0 = self.compute_b0(q)
        h = self.compute_h(q, theta)
        ht = self.compute_h_theta(q, theta)
        sin_theta = np.sin(theta)
        safe_sin = np.where(np.abs(sin_theta) > 1e-10, sin_theta, 1e-10)
        return (b0 ** 2) * np.maximum(h, 0.0) * np.abs(ht) / safe_sin

    def compute_lambda(self, q: np.ndarray, L: int = 4, n_theta: int = 500):
        """Compute lambda_l(q) using Gauss-Legendre quadrature in theta."""
        q = np.asarray(q, dtype=np.float64).ravel()
        xi, wi = np.polynomial.legendre.leggauss(n_theta)
        theta_pts = 0.5 * np.pi * (xi + 1.0)
        wtheta = 0.5 * np.pi * wi
        cos_theta = np.cos(theta_pts)
        Pl_all = np.column_stack([eval_legendre(l, cos_theta) for l in range(L + 1)])
        lambdas_abs = np.zeros((len(q), L + 1), dtype=np.float64)
        lambdas_signed = np.zeros_like(lambdas_abs)
        n_mono_viol = np.zeros(len(q), dtype=int)
        b0_sq = self.compute_b0(q) ** 2
        for i, qi in enumerate(q):
            q_arr = np.full_like(theta_pts, qi)
            h = self.compute_h(q_arr, theta_pts)
            ht = self.compute_h_theta(q_arr, theta_pts)
            weight_abs_shape = np.maximum(h, 0.0) * np.abs(ht)
            weight_signed_shape = np.maximum(-h * ht, 0.0)
            n_mono_viol[i] = int(np.sum(ht > 0))
            for l in range(L + 1):
                factor = (1.0 - Pl_all[:, l])
                Ia = np.sum(weight_abs_shape * factor * wtheta)
                Is = np.sum(weight_signed_shape * factor * wtheta)
                lambdas_abs[i, l] = 2.0 * np.pi * qi * b0_sq[i] * Ia
                lambdas_signed[i, l] = 2.0 * np.pi * qi * b0_sq[i] * Is
        return lambdas_abs, lambdas_signed, n_mono_viol

    def get_base_shape_coefficients(self) -> np.ndarray:
        if self.d0 is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self.d0.copy()

    def get_correction_coefficients(self) -> np.ndarray:
        if self.D is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self.D.copy()

    def get_scale_coefficients(self) -> np.ndarray:
        if self.scale.a is None:
            raise RuntimeError("Scale has not been fitted yet.")
        return self.scale.a.copy()


if __name__ == '__main__':
    pass
