# -*- coding: utf-8 -*-
"""
1d3v non-homogeneous Riemann problem (Maxwell molecules) — NF / DSMC solver.

Algorithm (operator splitting, same as 1d3v_nohomogeneous_Riemanm_problem_Maxwell/main.py):
  each time step dt:
    1. Collision substep: particles are grouped by spatial cell (n_x cells on
       [0, L_x]); random disjoint pairs are formed WITHIN each cell and collide
       following the homogeneous NF scheme (accept prob 1-exp(-K*rho_c*dt/Kn),
       theta sampled from the NF Green-function model at DT=rho_c*dt/Kn, phi
       uniform).  rho_c = n_c*m_p/h_x is the LOCAL mass density of the cell:
       the Boltzmann collision frequency is nu = rho(x)*sigma_tot*q/Kn, so the
       low-density side of the Riemann problem collides proportionally less.
       NOTE: the old main.py had neither branch right: DSMC kept Bird's /h_x
       but dropped the n_c*m_p mass factor (rate x100, still density-
       independent); the CNF branches dropped both (rho_c == 1).
    2. Advection substep: x += v_x*dt with configurable boundary condition
       (--bc): 'periodic' wraps x modulo L_x (v unchanged, x-momentum
       conserved, but the rho jump at the x=0/L_x seam forms a second Riemann
       fan); 'reflect' is a specular wall (v_x flips sign, same as the old
       main.py advecate).

Diagnostics: kinetic energy plus macroscopic profiles (density / mean
velocity / temperature vs x).  A (x, v_x) phase-space density heat map
(100x100 KDE grid, colorbar) is saved at every plot time.  If a DSMC
reference run (reference.py) with matching n_x / Kn / bc exists under
reference(...), its profiles are overlaid on the macroscopic plots, and
reference-based error metrics are recorded: abs/rel L2 and relative entropy
of the full f(x, v) on a 4D KDE grid (20 x-slices x 30^3 velocity points,
same mollifier epsilon=0.01 / truncation 0.5 as the homogeneous solvers,
x scaled by 10 so the kernel std spans one simulation spatial cell).

Collision geometry runs in float64 for machine-precision energy conservation
(NF model and sigma LUT stay float32 — they only affect the deflection angle
distribution and the collision probability, not conservation).

Run from project root:
    python examples/riemann/run.py
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Use LaTeX only if available
try:
    from subprocess import run as _run
    _run(["latex", "--version"], capture_output=True, check=True)
    plt.rcParams["text.usetex"] = True
except Exception:
    plt.rcParams["text.usetex"] = False

# ---------------------------------------------------------------------------
# Path setup (project root = two levels above this script)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "1d3v_nohomogeneous_Riemanm_problem_Maxwell"
ASSET_DIR = SCRIPT_DIR / "assets"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from seeding import set_global_seed  # noqa: E402
from spectra_l1 import Level1TorchEvaluator  # noqa: E402
from nf_generate_samples import sample_from_model, load_nf_model  # noqa: E402

# ---------------------------------------------------------------------------
# Reproducibility & device
# ---------------------------------------------------------------------------
set_global_seed(10)


def get_best_gpu() -> str:
    gpu_mem = []
    for i in range(torch.cuda.device_count()):
        mem = torch.cuda.mem_get_info(i)[0]
        gpu_mem.append(mem)
    return f"cuda:{gpu_mem.index(max(gpu_mem))}" if gpu_mem else "cpu"


DEVICE = torch.device(get_best_gpu())
# float64: collision geometry runs in double precision for machine-level
# energy conservation (NF model itself stays float32)
AXES = torch.eye(3, dtype=torch.float64, device=DEVICE)


# ---------------------------------------------------------------------------
# Helper: precomputed sigma_total lookup table (LUT) for fast runtime eval
# ---------------------------------------------------------------------------

class SigmaTotalLUT:
    """Pre-computed 1-D lookup table for sigma_total(q) on GPU.

    At construction time, evaluates sigma_total on a dense uniform grid in
    [q_min, Q] using the full Gauss-Legendre quadrature.  At runtime, answers
    queries via O(1) linear interpolation per element — no quadrature needed.
    """

    def __init__(self, evaluator: "Level1TorchEvaluator", device,
                 n_grid: int = 4000, n_theta: int = 600):
        import time as _time
        t0 = _time.time()
        q_min = evaluator.q_min
        Q = evaluator.Q
        self.q_min = q_min
        self.Q = Q
        self.n_grid = n_grid
        self.device = device

        # Evaluate on dense grid (in float64 for accuracy, store float32)
        q_grid = torch.linspace(q_min, Q, n_grid, dtype=torch.float64, device=device)
        with torch.inference_mode():
            sigma_vals = evaluator.sigma_total(q_grid, n_theta=n_theta)
        self._table = sigma_vals.to(dtype=torch.float32)  # (n_grid,)
        self._inv_dq = float((n_grid - 1) / (Q - q_min))
        elapsed = _time.time() - t0
        print(f"  SigmaTotalLUT built: {n_grid} pts in [{q_min:.3f}, {Q:.1f}], "
              f"range=[{self._table.min():.5f}, {self._table.max():.5f}], {elapsed:.2f}s")

    @torch.inference_mode()
    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        """Fast vectorized interpolation. Input/output are float32 on device."""
        q_clamped = q.clamp(self.q_min, self.Q)
        idx_f = (q_clamped - self.q_min) * self._inv_dq
        idx_lo = idx_f.long().clamp(0, self.n_grid - 2)
        frac = idx_f - idx_lo.float()
        return self._table[idx_lo] * (1.0 - frac) + self._table[idx_lo + 1] * frac


# ===========================================================================
# Solver class
# ===========================================================================

class Solver1D3V:
    """1d3v non-homogeneous Riemann problem solver (NF collision method).

    Phase-space particles: (v_x, v_y, v_z, x) with x in [0, L_x].
    """

    def __init__(self, T, L_x, n_x, Knudsen, per_particle_mass, bc="periodic",
                 reference_dir=None):
        self.T = T
        self.L_x = L_x
        self.n_x = n_x
        self.Knudsen = Knudsen
        self.per_particle_mass = per_particle_mass
        self.bc = bc
        self.reference_dir = reference_dir
        self.h_x = L_x / n_x

        # Phase-space KDE settings: same mollifier epsilon / truncation
        # radius as the homogeneous solvers; x is scaled by x_scale so the
        # kernel std sqrt(epsilon)=0.1 spans exactly one simulation spatial
        # cell.  2D (x, v_x) 400x400 grid -> density heat map; 4D (x, v)
        # 20 x-slices x 30^3 velocity grid -> error metrics vs reference.
        self.epsilon = 0.01
        self.kde_sigma = 0.5          # kernel truncation radius (scaled coords)
        self.x_scale = 10.0 / L_x     # x in [0, L_x] -> [0, 10]
        self.v_max = 5.0              # velocity grids on [-v_max, v_max]
        self.n_gx, self.n_gv = 400, 400
        self.h_gx = L_x / self.n_gx
        self.h_gv = 2.0 * self.v_max / self.n_gv
        self.n4_x, self.n4_v = 20, 30
        self.h4_v = 2.0 * self.v_max / self.n4_v

    # ------------------------------------------------------------------
    # Reference macroscopic profiles (from reference.py run)
    # ------------------------------------------------------------------
    def get_reference_macroscopic(self, t: float):
        """Load reference (n0, 3) profile at time t, or None if unavailable."""
        if self.reference_dir is None:
            return None
        path = (Path(self.reference_dir) / "data"
                / f"T={np.round(float(t), 10)}_macroscopic_amount.npy")
        return np.load(path) if path.exists() else None

    def get_reference_f_4d(self, t: float):
        """Load reference f(x, v) 4D grid at time t, or None if unavailable."""
        if self.reference_dir is None:
            return None
        path = (Path(self.reference_dir) / "data"
                / f"T={np.round(float(t), 10)}_f_4d.npy")
        return np.load(path) if path.exists() else None

    # ------------------------------------------------------------------
    # Phase-space KDE (heat map + error metrics)
    # ------------------------------------------------------------------
    def kde_f_xvx(self, V_np: np.ndarray, X_np: np.ndarray) -> np.ndarray:
        """Marginal f(x, v_x) on the 2D phase-space grid (CPU, all particles).

        Same Gaussian mollifier KDE as the homogeneous solvers (epsilon,
        kernel truncated at radius kde_sigma), evaluated in scaled
        coordinates (x*x_scale, v_x) where the grid is uniform in both
        directions.  Instead of a cKDTree neighbor query, the regular grid
        is exploited: each particle contributes to the fixed stencil of grid
        points within the truncation radius, accumulated per stencil offset
        with np.bincount — mathematically identical to the tree version but
        O(N * stencil) with fully vectorized passes.
        """
        eps = self.epsilon
        sig = self.kde_sigma
        N = V_np.shape[0]
        px = X_np.ravel() * self.x_scale
        pv = V_np[:, 0]

        hx = self.h_gx * self.x_scale       # scaled grid spacing
        hv = self.h_gv
        x0 = hx / 2.0                       # first grid center (scaled)
        v0 = -self.v_max + hv / 2.0

        # Nearest grid-center index of every particle
        ix = np.rint((px - x0) / hx).astype(np.int64)
        iv = np.rint((pv - v0) / hv).astype(np.int64)

        n_gx, n_gv = self.n_gx, self.n_gv
        Z = np.zeros(n_gx * n_gv)
        reach = int(np.ceil(sig / min(hx, hv)))
        norm = 1.0 / (2.0 * np.pi * eps)            # 2D mollifier prefactor
        r2_max = sig ** 2

        for ox in range(-reach, reach + 1):
            gx_idx = ix + ox
            dx = (gx_idx * hx + x0) - px
            for ov in range(-reach, reach + 1):
                gv_idx = iv + ov
                dv = (gv_idx * hv + v0) - pv
                r2 = dx * dx + dv * dv
                mask = ((r2 <= r2_max) & (gx_idx >= 0) & (gx_idx < n_gx)
                        & (gv_idx >= 0) & (gv_idx < n_gv))
                if not mask.any():
                    continue
                flat = gx_idx[mask] * n_gv + gv_idx[mask]
                w = norm * np.exp(-r2[mask] / (2.0 * eps))
                Z += np.bincount(flat, weights=w, minlength=n_gx * n_gv)

        # Sample density -> physical mass density: /N, total mass, and the
        # x-scaling Jacobian (density w.r.t. the ORIGINAL x coordinate)
        total_mass = self.per_particle_mass * N
        return (Z / N * total_mass * self.x_scale).reshape(n_gx, n_gv)

    def plot_phase_space(self, t, V_np, X_np, save_dir):
        """Heat map (with colorbar) of the (x, v_x) marginal f on the 2D grid.

        Fine 400x400 grid + gouraud shading so the kernel-scale structure is
        properly resolved instead of showing pixel blocks.
        """
        Z = self.kde_f_xvx(V_np, X_np)
        x_c = np.linspace(self.h_gx / 2, self.L_x - self.h_gx / 2, self.n_gx)
        v_c = np.linspace(-self.v_max + self.h_gv / 2,
                          self.v_max - self.h_gv / 2, self.n_gv)
        plt.figure(figsize=(7, 5))
        plt.pcolormesh(x_c, v_c, Z.T, shading="gouraud")
        plt.colorbar(label=r"$f(x, v_x)$")
        plt.xlabel("x")
        plt.ylabel(r"$v_x$")
        plt.title(rf"phase-space density $f(x, v_x)$, t={t}")
        plt.tight_layout()
        plt.savefig(save_dir / "figure" / f"T={t}_phase_space.png", dpi=250)
        plt.close()
        np.save(save_dir / "data" / f"T={t}_f_xvx.npy", Z)

    def kde_f_4d(self, V_np: np.ndarray, X_np: np.ndarray) -> np.ndarray:
        """Full f(x, v) on the 4D grid (n4_x x-slices x n4_v^3), CPU.

        Same mollifier KDE as kde_f_xvx (epsilon, truncation kde_sigma, 4D
        prefactor) in scaled coordinates (x*x_scale, v), with the same
        stencil-offset + np.bincount accumulation; partial squared distances
        prune the stencil early at every nesting level.
        """
        N = V_np.shape[0]
        px = X_np.ravel() * self.x_scale

        hx = (self.L_x / self.n4_x) * self.x_scale   # scaled x spacing (= 0.5)
        hv = self.h4_v                               # (= 1/3)
        x0 = hx / 2.0
        v0 = -self.v_max + hv / 2.0

        ix = np.rint((px - x0) / hx).astype(np.int64)
        iv = [np.rint((V_np[:, k] - v0) / hv).astype(np.int64) for k in range(3)]

        n4x, n4v = self.n4_x, self.n4_v
        Z = np.zeros(n4x * n4v ** 3)
        rx = int(np.ceil(self.kde_sigma / hx))
        rv = int(np.ceil(self.kde_sigma / hv))
        r2_max = self.kde_sigma ** 2
        norm = (2.0 * np.pi * self.epsilon) ** -2    # 4D mollifier prefactor

        for ox in range(-rx, rx + 1):
            gx = ix + ox
            dx2 = ((gx * hx + x0) - px) ** 2
            okx = (gx >= 0) & (gx < n4x) & (dx2 <= r2_max)
            if not okx.any():
                continue
            for o1 in range(-rv, rv + 1):
                g1 = iv[0] + o1
                d2_1 = dx2 + ((g1 * hv + v0) - V_np[:, 0]) ** 2
                ok1 = okx & (g1 >= 0) & (g1 < n4v) & (d2_1 <= r2_max)
                if not ok1.any():
                    continue
                for o2 in range(-rv, rv + 1):
                    g2 = iv[1] + o2
                    d2_2 = d2_1 + ((g2 * hv + v0) - V_np[:, 1]) ** 2
                    ok2 = ok1 & (g2 >= 0) & (g2 < n4v) & (d2_2 <= r2_max)
                    if not ok2.any():
                        continue
                    for o3 in range(-rv, rv + 1):
                        g3 = iv[2] + o3
                        r2 = d2_2 + ((g3 * hv + v0) - V_np[:, 2]) ** 2
                        mask = ok2 & (g3 >= 0) & (g3 < n4v) & (r2 <= r2_max)
                        if not mask.any():
                            continue
                        flat = ((gx[mask] * n4v + g1[mask]) * n4v
                                + g2[mask]) * n4v + g3[mask]
                        w = norm * np.exp(-r2[mask] / (2.0 * self.epsilon))
                        Z += np.bincount(flat, weights=w, minlength=Z.size)

        # /N, total mass, x-scaling Jacobian (density w.r.t. ORIGINAL x)
        total_mass = self.per_particle_mass * N
        return (Z / N * total_mass * self.x_scale).reshape(n4x, n4v, n4v, n4v)

    # ------------------------------------------------------------------
    # Diagnostics (energy + reference-based error metrics)
    # ------------------------------------------------------------------
    def compute_diagnostics(self, V_np: np.ndarray, X_np: np.ndarray,
                            t: float) -> dict:
        """Kinetic energy + reference-based errors (NaN without reference).

        abs_L2 / rel_L2 / rel_entropy compare the full f(x, v) with the
        reference run on the 4D KDE grid (grid measure h4_x*h4_v^3 included).
        """
        N = V_np.shape[0]
        diag = {"energy": 0.5 / N * np.sum(V_np ** 2),
                "abs_L2": np.nan, "rel_L2": np.nan, "rel_entropy": np.nan}

        Z_ref = self.get_reference_f_4d(t)
        if Z_ref is not None:
            Z = self.kde_f_4d(V_np, X_np)
            dm = (self.L_x / self.n4_x) * self.h4_v ** 3
            abs_L2 = np.sqrt(np.sum((Z - Z_ref) ** 2) * dm)
            diag["abs_L2"] = abs_L2
            diag["rel_L2"] = abs_L2 / np.sqrt(np.sum(Z_ref ** 2) * dm)
            pos = (Z > 0) & (Z_ref > 0)
            diag["rel_entropy"] = float(
                np.sum(Z[pos] * np.log(Z[pos] / Z_ref[pos])) * dm)
        return diag

    # ------------------------------------------------------------------
    # Within-cell random disjoint pairing (vectorized over all cells)
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def _pair_within_cells(self, X: torch.Tensor):
        """Group particles by spatial cell and pair them randomly.

        Returns (idx_a, idx_b, rho_pair): disjoint random pairs whose two
        members lie in the same cell (equivalent to the per-cell random_group
        loop of the old main.py, but in one vectorized pass), plus the local
        mass density rho_c = n_c*m_p/h_x of each pair's cell.  In each cell
        with an odd count, one particle is left uncollided — same as the old
        code dropping the last particle of an odd cell.
        """
        N = X.shape[0]
        cell = (X.squeeze(1) * (self.n_x / self.L_x)).long().clamp(0, self.n_x - 1)

        # Random order, then stable sort by cell id: particles end up grouped
        # by cell with random order inside each cell.
        perm = torch.randperm(N, device=DEVICE)
        order = perm[torch.argsort(cell[perm], stable=True)]

        idx_a = order[: N // 2 * 2: 2]
        idx_b = order[1: N // 2 * 2: 2]

        # Drop the (at most n_x-1) pairs straddling a cell boundary
        same_cell = cell[idx_a] == cell[idx_b]
        idx_a, idx_b = idx_a[same_cell], idx_b[same_cell]

        # Local mass density per pair (Boltzmann collision frequency is
        # nu = rho(x)*sigma_tot*q/Kn — proportional to the local density)
        counts = torch.bincount(cell, minlength=self.n_x)
        rho = counts.to(torch.float64) * (self.per_particle_mass / self.h_x)
        return idx_a, idx_b, rho[cell[idx_a]]

    # ------------------------------------------------------------------
    # NF collision step (GPU, fully vectorized over all spatial cells)
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def step_NF(self, dt: float, V: torch.Tensor, X: torch.Tensor,
                nf_model, nf_cfg, sigma_lut: "SigmaTotalLUT") -> torch.Tensor:
        # Collision substep duration: dt / Knudsen, scaled per pair by the
        # local density rho_c (Boltzmann collision frequency nu = rho*K/Kn)
        idx_a, idx_b, rho_pair = self._pair_within_cells(X)
        dt_eff = rho_pair * (dt / self.Knudsen)

        Z = V[idx_a] - V[idx_b]
        module = torch.linalg.norm(Z, dim=1, keepdim=True).clamp(min=1e-12)
        q_flat = module.squeeze(1)

        # Collision frequency: K = sigma_total_fitted(q) * q (via LUT).
        # float32 is enough here — it only affects the collision probability,
        # not energy conservation.
        sigma_tot = sigma_lut(q_flat.to(torch.float32))
        K = sigma_tot.to(torch.float64) * q_flat
        collide = torch.rand(q_flat.shape[0], device=DEVICE) >= torch.exp(-K * dt_eff)

        Z = Z[collide]
        module = module[collide]
        if Z.shape[0] == 0:
            return V

        # NF model runs in float32 (theta/phi precision only affects the
        # deflection angle, not conservation); cast to float64 afterwards.
        # DT is per-pair: the Green function evolves for rho_c*dt/Kn.
        cos_theta = sample_from_model(nf_model, nf_cfg,
                                      q=module.squeeze(1).to(torch.float32),
                                      DT=dt_eff[collide].to(torch.float32))
        Theta = torch.arccos(cos_theta.to(torch.float64).clamp(-1.0, 1.0)).unsqueeze(1)
        Phi = torch.rand(Z.shape[0], 1, device=DEVICE, dtype=torch.float64) * (2.0 * torch.pi)

        Z_normed = Z / module
        dot_abs = torch.abs(Z_normed @ AXES)
        best_axis_idx = torch.argmin(dot_abs, dim=1)
        help_vec = AXES[best_axis_idx]

        u1 = torch.cross(Z_normed, help_vec, dim=1)
        u1 = u1 / u1.norm(dim=1, keepdim=True).clamp(min=1e-12)
        u2 = torch.cross(Z_normed, u1, dim=1)

        # Scattering direction in float64, explicitly renormalized so that
        # |2*z_half| equals |Z| up to one rounding (~1e-16 relative).
        d = (Z_normed * torch.cos(Theta)
             + torch.sin(Theta) * (torch.cos(Phi) * u1 + torch.sin(Phi) * u2))
        d = d / torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-12)
        z_half = d * module / 2.0

        a_idx = idx_a[collide]
        b_idx = idx_b[collide]
        cm = 0.5 * (V[a_idx] + V[b_idx])
        V[a_idx] = cm + z_half
        V[b_idx] = cm - z_half
        return V

    # ------------------------------------------------------------------
    # DSMC collision step (GPU, vectorized; VSS alpha=beta=0)
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def step_DSMC(self, dt: float, V: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """DSMC with VSS alpha=beta=0 (Maxwell molecules), per spatial cell.

        Same within-cell pairing and collision probability as step_NF
        (Maxwell molecules with C=1/(4*pi): sigma_total(q)*q == 1, so the
        accept/reject test of main_NF_no_C0.step_DSMC_GPU passes trivially
        and the pair collision probability is 1-exp(-rho_c*dt/Kn)).  The only
        difference from step_NF is the deflection angle: isotropic
        cos(theta) ~ U(-1,1) (VSS beta=0) instead of the NF Green-function
        sample.  NOTE: Bird's collision-number formula is
        0.5*n_c*(n_c-1)*m_p*(sigma*q)_max*dt/(h_x*Kn) — the /h_x belongs
        together with the cell mass n_c*m_p, forming the local density
        rho_c = n_c*m_p/h_x.  The old main.py DSMC branch kept /h_x but
        dropped n_c*m_p (rate x1/h_x, density-independent); here the full
        rho_c factor is used instead.
        """
        idx_a, idx_b, rho_pair = self._pair_within_cells(X)

        Z = V[idx_a] - V[idx_b]
        module = torch.linalg.norm(Z, dim=1, keepdim=True).clamp(min=1e-12)

        # Maxwell molecules: K = sigma_total(q)*q = 4*pi*C = 1 (C = 1/(4*pi)),
        # so the pair collision probability is 1-exp(-rho_c*dt/Kn)
        dt_eff = rho_pair * (dt / self.Knudsen)
        collide = torch.rand(Z.shape[0], device=DEVICE) >= torch.exp(-dt_eff)

        Z = Z[collide]
        module = module[collide]
        if Z.shape[0] == 0:
            return V

        # VSS beta=0: isotropic scattering, cos(theta) uniform in [-1, 1]
        cos_theta = (2.0 * torch.rand(Z.shape[0], 1, device=DEVICE,
                                      dtype=torch.float64) - 1.0)
        Theta = torch.arccos(cos_theta)
        Phi = torch.rand(Z.shape[0], 1, device=DEVICE, dtype=torch.float64) * (2.0 * torch.pi)

        Z_normed = Z / module
        dot_abs = torch.abs(Z_normed @ AXES)
        best_axis_idx = torch.argmin(dot_abs, dim=1)
        help_vec = AXES[best_axis_idx]

        u1 = torch.cross(Z_normed, help_vec, dim=1)
        u1 = u1 / u1.norm(dim=1, keepdim=True).clamp(min=1e-12)
        u2 = torch.cross(Z_normed, u1, dim=1)

        # Scattering direction in float64, explicitly renormalized so that
        # |2*z_half| equals |Z| up to one rounding (~1e-16 relative).
        d = (Z_normed * torch.cos(Theta)
             + torch.sin(Theta) * (torch.cos(Phi) * u1 + torch.sin(Phi) * u2))
        d = d / torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-12)
        z_half = d * module / 2.0

        a_idx = idx_a[collide]
        b_idx = idx_b[collide]
        cm = 0.5 * (V[a_idx] + V[b_idx])
        V[a_idx] = cm + z_half
        V[b_idx] = cm - z_half
        return V

    # ------------------------------------------------------------------
    # Advection substep: periodic wrap or specular wall reflection
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def advect(self, dt: float, V: torch.Tensor, X: torch.Tensor):
        X[:, 0] = X[:, 0] + V[:, 0] * dt

        if self.bc == "periodic":
            # Wrap into [0, L_x); handles negatives and multiple wraps
            X[:, 0] = torch.remainder(X[:, 0], self.L_x)
        else:  # specular reflection (same as old main.py advecate)
            over = X[:, 0] > self.L_x
            X[over, 0] = 2.0 * self.L_x - X[over, 0]
            V[over, 0] = -V[over, 0]

            under = X[:, 0] < 0.0
            X[under, 0] = -X[under, 0]
            V[under, 0] = -V[under, 0]

        return V, X

    # ------------------------------------------------------------------
    # Macroscopic profiles plot (density / mean velocity / temperature)
    # ------------------------------------------------------------------
    def macroscopic_profile(self, V_np, X_np, per_particle_mass,
                            n0: int = 100) -> np.ndarray:
        """(n0, 3) profile of density / mean velocity / temperature vs x."""
        amount = np.zeros((n0, 3))
        bin_idx = np.digitize(X_np.ravel(), np.linspace(0, self.L_x, n0 + 1)) - 1
        bin_idx = np.clip(bin_idx, 0, n0 - 1)
        for j in range(n0):
            sel = bin_idx == j
            n_j = int(sel.sum())
            amount[j, 0] = n_j * per_particle_mass / (self.L_x / n0)
            if n_j > 0:
                V_j = V_np[sel]
                u_j = V_j.mean(axis=0)
                amount[j, 1] = u_j[0]
                amount[j, 2] = np.mean(np.linalg.norm(V_j - u_j, axis=1) ** 2) / 3.0
        return amount

    def plot_macroscopic(self, t, V_np, X_np, per_particle_mass, save_dir,
                         method_label, n0: int = 100):
        amount = self.macroscopic_profile(V_np, X_np, per_particle_mass, n0)

        centers = np.linspace(self.L_x / n0 / 2, self.L_x - self.L_x / n0 / 2, n0)
        titles = ["density", "macroscopic velocity", "Temperature"]
        ylabels = [r"$\rho$", r"$u$", r"$T$"]
        fnames = ["density", "macroscopic velocity", "temperature"]

        # Reference profiles (same legend style as main_NF_no_C0 cross-sections)
        ref = self.get_reference_macroscopic(t)
        if ref is not None:
            n_ref = ref.shape[0]
            ref_centers = np.linspace(self.L_x / n_ref / 2,
                                      self.L_x - self.L_x / n_ref / 2, n_ref)

        for i in range(3):
            plt.plot(centers, amount[:, i], marker="x", markersize=4, lw=0.9,
                     label=method_label)
            if ref is not None:
                plt.plot(ref_centers, ref[:, i], marker="*", markersize=3, lw=0.9,
                         label="Reference")
            plt.xlabel(r"$x$")
            plt.ylabel(ylabels[i])
            plt.title(titles[i])
            plt.legend(fontsize=11)
            plt.grid(True, alpha=0.3)
            plt.savefig(save_dir / "figure" / f"T={t}_{fnames[i]}.png", dpi=250)
            plt.close()

        np.save(save_dir / "data" / f"T={t}_macroscopic_amount.npy", amount)

    # ------------------------------------------------------------------
    # Main solve loop
    # ------------------------------------------------------------------
    def solve(self, dt, points, per_particle_mass, save_dir,
              nf_model=None, nf_cfg=None, sigma_lut=None, method="NF",
              record_every=0.05, plot_every=0.05, save_f_4d=False):
        """Run the full simulation.

        points : (N, 4) numpy array [v_x, v_y, v_z, x].
        """
        n_steps = int(round(self.T / dt))
        rec_interval = max(1, int(round(record_every / dt)))
        plot_interval = max(1, int(round(plot_every / dt)))

        # float64 for machine-precision conservation
        phase = torch.from_numpy(points).to(dtype=torch.float64, device=DEVICE)
        V, X = phase[:, :3].contiguous(), phase[:, [3]].contiguous()

        # Initial diagnostics & plots
        V_np, X_np = V.cpu().numpy(), X.cpu().numpy()
        self.plot_macroscopic(0.0, V_np, X_np, per_particle_mass, save_dir, method)
        self.plot_phase_space(0.0, V_np, X_np, save_dir)
        if save_f_4d:
            np.save(save_dir / "data" / "T=0.0_f_4d.npy",
                    self.kde_f_4d(V_np, X_np))
        diag = self.compute_diagnostics(V_np, X_np, 0.0)
        history = {k: [v] for k, v in diag.items()}
        print(f"t=0.000 | energy={diag['energy']:.6f}")

        total_time = 0.0

        for step in range(n_steps):
            t0 = time.time()

            if method == "NF":
                V = self.step_NF(dt, V, X, nf_model, nf_cfg, sigma_lut)
            else:  # DSMC
                V = self.step_DSMC(dt, V, X)
            V, X = self.advect(dt, V, X)

            total_time += time.time() - t0
            t_phys = np.round((step + 1) * dt, 10)

            # Record diagnostics
            if (step + 1) % rec_interval == 0:
                V_np, X_np = V.cpu().numpy(), X.cpu().numpy()
                diag = self.compute_diagnostics(V_np, X_np, t_phys)
                for k in history:
                    history[k].append(diag[k])
                msg = f"t={t_phys:.3f} | energy={diag['energy']:.6f}"
                if np.isfinite(diag["abs_L2"]):
                    msg += (f" | abs_L2={diag['abs_L2']:.6f}"
                            f" | rel_L2={diag['rel_L2']:.6f}")
                print(msg)

            # Macroscopic plots + phase-space heat map (+ reference 4D grid
            # when requested)
            if (step + 1) % plot_interval == 0:
                V_np, X_np = V.cpu().numpy(), X.cpu().numpy()
                if save_f_4d:
                    np.save(save_dir / "data" / f"T={t_phys}_f_4d.npy",
                            self.kde_f_4d(V_np, X_np))
                self.plot_macroscopic(t_phys, V_np, X_np, per_particle_mass,
                                      save_dir, method)
                self.plot_phase_space(t_phys, V_np, X_np, save_dir)

            print(f"  step {step+1}/{n_steps} (t={t_phys:.3f}) done")

        print(f"\nTotal step time: {total_time:.2f}s ({total_time/60:.2f}min)")
        return V, X, history, total_time


# ===========================================================================
# Summary plots
# ===========================================================================

def save_summary(history, T, save_dir):
    """Save diagnostic data and summary figure."""
    t_axis = np.linspace(0, T, len(history["energy"]))

    for key, vals in history.items():
        np.save(save_dir / "data" / f"{key}.npy", np.array(vals))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    axes[0, 0].plot(t_axis, history["energy"])
    axes[0, 0].axhline(history["energy"][0], color="r", ls="--", lw=0.8)
    axes[0, 0].set_title("Kinetic energy")

    for ax, key, title in [
        (axes[0, 1], "abs_L2", r"absolute L2 error of $f(x, v)$"),
        (axes[1, 0], "rel_L2", r"relative L2 error of $f(x, v)$"),
        (axes[1, 1], "rel_entropy", "relative entropy vs reference"),
    ]:
        ax.plot(t_axis, history[key])
        ax.set_title(title)

    for ax in axes.ravel():
        ax.set_xlabel("t")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "figure" / "summary.png", dpi=250)
    plt.close(fig)


# ===========================================================================
# Main
# ===========================================================================

def find_reference_dir(data_dir: Path, n_x: int, Knudsen: float, bc: str):
    """Newest reference(...) folder matching the spatial grid, Kn and bc."""
    tag = f"_nx={n_x}_Kn={Knudsen}_bc={bc})"
    cands = sorted(p for p in data_dir.glob("reference(*)") if p.name.endswith(tag))
    return cands[-1] if cands else None


def main():
    parser = argparse.ArgumentParser(
        description="1d3v non-homogeneous Riemann problem (Maxwell) solver: NF / DSMC",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--method", choices=["NF", "DSMC"], default="NF",
                        help="collision method")
    parser.add_argument("--T", type=float, default=0.25, help="total time")
    parser.add_argument("--dt", type=float, default=0.005, help="time step")
    parser.add_argument("--N", type=int, default=5000000, help="number of particles")
    parser.add_argument("--L_x", type=float, default=1.0, help="spatial domain length")
    parser.add_argument("--n_x", type=int, default=100, help="spatial cells")
    parser.add_argument("--Knudsen", type=float, default=1, help="Knudsen number")
    parser.add_argument("--bc", choices=["periodic", "reflect"], default="periodic",
                        help="boundary condition: periodic wrap or specular wall")
    parser.add_argument("--record-every", type=float, default=0.05,
                        help="record diagnostics every N time units")
    parser.add_argument("--plot-every", type=float, default=0.05,
                        help="save phase + macroscopic plots every N time units")
    args = parser.parse_args()

    # --- Initial data (same handling as main.py: direct slice load) ---
    data_dir = DATA_DIR
    init_file = data_dir / "10000000_points_1d3v_nohomogeneous_Riemann_problem.npy"
    points = np.load(init_file)[:args.N]
    N = points.shape[0]
    print(f"Loaded {N} particles | method={args.method} | device={DEVICE}")

    # Riemann (Sod-like) total mass: rho=1 on [0, L_x/2), rho=0.125 on [L_x/2, L_x]
    per_particle_mass = (1.0 * args.L_x / 2 + 0.125 * args.L_x / 2) / N

    # --- Output directory ---
    save_dir = (data_dir / "result"
                / f"{args.method}_T={args.T}_dt={args.dt}_N={N}"
                  f"_nx={args.n_x}_Kn={args.Knudsen}_bc={args.bc}")
    (save_dir / "data").mkdir(parents=True, exist_ok=True)
    (save_dir / "figure").mkdir(parents=True, exist_ok=True)
    print(f"Results -> {save_dir}")

    # --- NF model & sigma_total LUT (loaded only for NF method) ---
    nf_model, nf_cfg, sigma_lut = None, None, None
    if args.method == "NF":
        nf_ckpt = ASSET_DIR / "NF_model.pt"
        nf_model, nf_cfg = load_nf_model(str(nf_ckpt), device=DEVICE)
        print(f"NF model loaded from {nf_ckpt}")
        l1_evaluator = Level1TorchEvaluator.from_file(
            str(ASSET_DIR / "SpectraL1_coefficients.npz"),
            device=str(DEVICE), dtype=torch.float64,
        )
        sigma_lut = SigmaTotalLUT(l1_evaluator, device=DEVICE)
        del l1_evaluator  # free evaluator memory after LUT is built

    # --- Reference macroscopic profiles (optional, from reference.py) ---
    ref_dir = find_reference_dir(data_dir, args.n_x, args.Knudsen, args.bc)
    print(f"Reference: {ref_dir.name if ref_dir else 'none found (plots without reference)'}")

    # --- Solve ---
    solver = Solver1D3V(T=args.T, L_x=args.L_x, n_x=args.n_x, Knudsen=args.Knudsen,
                        per_particle_mass=per_particle_mass, bc=args.bc,
                        reference_dir=ref_dir)
    print(f"Boundary condition: {args.bc}")
    print(f"Collision substep duration rho_c*dt/Kn (rho_c=1) = {args.dt / args.Knudsen:g}")
    V_final, X_final, history, elapsed = solver.solve(
        dt=args.dt, points=points, per_particle_mass=per_particle_mass,
        save_dir=save_dir, nf_model=nf_model, nf_cfg=nf_cfg, sigma_lut=sigma_lut,
        method=args.method,
        record_every=args.record_every, plot_every=args.plot_every,
    )

    # --- Save summary ---
    save_summary(history, args.T, save_dir)
    np.save(save_dir / "data" / "total_time.npy", elapsed)
    print(f"\nDone. Total step time = {elapsed:.2f}s")


if __name__ == "__main__":
    main()
