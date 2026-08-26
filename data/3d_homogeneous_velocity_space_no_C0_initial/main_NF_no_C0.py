# -*- coding: utf-8 -*-
"""
3D homogeneous velocity space (no C0 initial) — multi-method solver.

Methods available:
  - NF        : Normalizing Flow Green-function sampler (GPU, fast)
  - DSMC_GPU  : Direct Simulation Monte Carlo — vectorized GPU (reference)
  - SBM       : Spherical Brownian Motion (numpy, reference)

Run from project root:
    python data/3d_homogeneous_velocity_space_no_C0_initial/main_NF_no_C0.py
    python data/3d_homogeneous_velocity_space_no_C0_initial/main_NF_no_C0.py --method DSMC_GPU
    python data/3d_homogeneous_velocity_space_no_C0_initial/main_NF_no_C0.py --method SBM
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

from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------
# Path setup (project root = two levels above this script)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from no_c0_utils import (  # noqa: E402
    mollifier,
    random_group,
    sphere_brown,
    dsmc_collision_pairs_random_torch,
    VSSKernel,
    VSSKernelNumpy,
)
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
# Reference data directory (grid_value / cross_section, same as main_new.py)
# ---------------------------------------------------------------------------
REFERENCE_DIR = SCRIPT_DIR / "reference(T=100_dt=0.01_N=12000000)"


# ---------------------------------------------------------------------------
# NF model loading (2-dim condition: q, DT — same as BKW case)
# Uses load_nf_model / sample_from_model from nf_generate_samples.py
# ---------------------------------------------------------------------------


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

class Solver3D:
    """3D homogeneous velocity space solver (no C0 initial).

    Supports NF / DSMC_GPU / SBM methods.
    """

    def __init__(self, T, L, n, alpha, beta, epsilon, Lambda, gamma, sigma=0.5):
        self.T = T
        self.L = L
        self.n = n
        self.d = 3
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon
        self.Lambda = Lambda
        self.gamma = gamma
        self.sigma = sigma
        self.h = 2.0 * L / n

        # Velocity grid cell centers for KDE evaluation
        a_ = np.linspace(-L + self.h / 2, L - self.h / 2, n)
        gx, gy, gz = np.meshgrid(a_, a_, a_, indexing="ij")
        self.V_grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

        # Collision kernel (numpy, for DSMC reference)
        self.vss_np = VSSKernelNumpy()
        # Collision kernel (torch, for DSMC_GPU)
        self.vss_torch = VSSKernel()

    # ------------------------------------------------------------------
    # Reference solution (from disk)
    # ------------------------------------------------------------------
    def get_reference(self, t: float) -> np.ndarray:
        """Load reference solution at time t from pre-computed data."""
        t_rounded = np.round(float(t), 1)
        path = REFERENCE_DIR / "data" / f"T={t_rounded}_grid_value.npy"
        return np.load(path)

    def get_reference_cross_section(self, t: float) -> np.ndarray:
        """Load reference cross-section at time t."""
        t_rounded = np.round(float(t), 1)
        path = REFERENCE_DIR / "data" / f"T={t_rounded}_cross_section.npy"
        return np.load(path)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def _kde_grid(self, V: np.ndarray) -> np.ndarray:
        """KDE of f on the velocity grid using ALL particles (CPU, numpy).

        Same math as the original mollifier KDE (kernel truncated at radius
        sigma).  The neighbor search is a single batched cKDTree query with
        parallel workers, so the full particle set can be used without
        touching GPU memory.
        """
        N = V.shape[0]
        tree = cKDTree(V)
        neighbors = tree.query_ball_point(self.V_grid, r=self.sigma, workers=-1)
        Z = np.zeros((self.V_grid.shape[0], 1))
        for i, idx in enumerate(neighbors):
            if idx:
                Z[i] = np.sum(mollifier(self.d, self.V_grid[i] - V[idx],
                                        self.epsilon)) / N
        return Z

    def compute_diagnostics(self, V: np.ndarray, t: float) -> dict:
        """Compute diagnostics using ALL particles for the KDE."""
        N = V.shape[0]

        # Full-particle statistics
        kinetic_energy = 0.5 / N * np.sum(V ** 2)
        P_xx = np.sum(V[:, 0] ** 2) / N
        M_4 = np.sum(np.linalg.norm(V, axis=-1) ** 4) / N

        # KDE on grid (all particles, GPU chunked)
        Z = self._kde_grid(V)

        Z_ref = self.get_reference(t)
        abs_L2 = np.linalg.norm(Z - Z_ref)
        rel_L2 = abs_L2 / np.linalg.norm(Z_ref)

        pos = Z > 0
        entropy = np.sum(Z[pos] * np.log(Z[pos]))

        ratio_pos = (Z > 0) & (Z_ref > 0)
        rel_entropy = np.sum(Z[ratio_pos] * np.log(Z[ratio_pos] / Z_ref[ratio_pos]))

        return {
            "energy": kinetic_energy,
            "abs_L2": abs_L2,
            "rel_L2": rel_L2,
            "entropy": entropy,
            "rel_entropy": rel_entropy,
            "P_xx": P_xx,
            "M_4": M_4,
        }

    # ------------------------------------------------------------------
    # NF collision step (GPU, fully vectorized)
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def step_NF(self, dt: float, V: torch.Tensor, nf_model, nf_cfg,
                sigma_lut: "SigmaTotalLUT" = None) -> torch.Tensor:
        length = V.shape[0]

        # GPU random permutation
        perm = torch.randperm(length, device=DEVICE)
        idx_a = perm[: length // 2 * 2: 2]
        idx_b = perm[1: length // 2 * 2: 2]

        Z = V[idx_a] - V[idx_b]
        module = torch.linalg.norm(Z, dim=1, keepdim=True).clamp(min=1e-12)
        q_flat = module.squeeze()

        # Collision frequency: K = sigma_total_fitted(q) * q (via LUT).
        # float32 is enough here — it only affects the collision probability,
        # not energy conservation.
        sigma_tot = sigma_lut(q_flat.to(torch.float32))
        K = sigma_tot.to(torch.float64) * q_flat
        collide = torch.rand(length // 2, device=DEVICE) >= torch.exp(-K * dt)

        Z = Z[collide]
        module = module[collide]
        if Z.shape[0] == 0:
            return V

        # NF model runs in float32 (theta/phi precision only affects the
        # deflection angle, not conservation); cast to float64 afterwards.
        cos_theta = sample_from_model(nf_model, nf_cfg,
                                      q=module.squeeze().to(torch.float32), DT=dt)
        Theta = torch.arccos(cos_theta.to(torch.float64).clamp(-1.0, 1.0)).unsqueeze(1)
        Phi = torch.rand(Z.shape[0], 1, device=DEVICE, dtype=torch.float64) * (2.0 * torch.pi)

        Z_normed = Z / module
        dot_abs = torch.abs(Z_normed @ AXES)
        best_axis_idx = torch.argmin(dot_abs, dim=1)
        help_vec = AXES[best_axis_idx]

        u1 = torch.cross(Z_normed, help_vec, dim=1)
        u1 = u1 / u1.norm(dim=1, keepdim=True)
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
    # DSMC fast GPU collision step (vectorized)
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def step_DSMC_GPU(self, dt: float, V: torch.Tensor) -> torch.Tensor:
        length = V.shape[0]
        beta_0 = 0.5 * self.beta + 1.0

        if self.alpha >= 0:
            maximum = float(self.vss_np.sigma_total(2.0 * self.L, self.alpha) * 2.0 * self.L)
        else:
            maximum = float(self.vss_np.sigma_total(0.001, self.alpha) * 0.001)

        collision_num = int(np.round(0.5 * (length - 1) * dt * maximum))
        group = dsmc_collision_pairs_random_torch(length, DEVICE, collision_num)

        Z = V[group[:, 0]] - V[group[:, 1]]
        module = torch.linalg.norm(Z, dim=1, keepdim=True).clamp(min=1e-12)
        Z_normed = Z / module

        # Accept/reject
        accept = (maximum * torch.rand(collision_num, device=DEVICE)
                  < self.vss_torch.sigma_total(module.squeeze(), self.alpha) * module.squeeze())

        # VSS deflection angle: theta = arccos(2*U^(1/beta_0) - 1), in float64
        Theta = torch.zeros(collision_num, 1, device=DEVICE, dtype=torch.float64)
        n_accept = accept.sum().item()
        if n_accept > 0:
            Theta[accept] = torch.arccos(
                2.0 * (torch.rand(n_accept, 1, device=DEVICE,
                                  dtype=torch.float64) ** (1.0 / beta_0)) - 1.0)

        Phi = torch.rand(collision_num, 1, device=DEVICE, dtype=torch.float64) * (2.0 * torch.pi)

        dot_abs = torch.abs(Z_normed @ AXES)
        best_axis_idx = torch.argmin(dot_abs, dim=1)
        help_vec = AXES[best_axis_idx]

        u1 = torch.cross(Z_normed, help_vec, dim=1)
        u1 = u1 / u1.norm(dim=1, keepdim=True).clamp(min=1e-12)
        u2 = torch.cross(Z_normed, u1, dim=1)

        # Scattering direction in float64, explicitly renormalized so that
        # |2*Z_new| equals |Z| up to one rounding (~1e-16 relative).
        d = (Z_normed * torch.cos(Theta)
             + torch.sin(Theta) * (torch.cos(Phi) * u1 + torch.sin(Phi) * u2))
        d = d / torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-12)
        Z_new = d * module / 2.0
        cm = 0.5 * (V[group[:, 0]] + V[group[:, 1]])
        V[group[:, 0]] = cm + Z_new
        V[group[:, 1]] = cm - Z_new

        return V

    # ------------------------------------------------------------------
    # SBM collision step (numpy, reference)
    # ------------------------------------------------------------------
    def step_SBM(self, dt: float, V: np.ndarray) -> np.ndarray:
        length = V.shape[0]
        V_out = np.zeros_like(V)
        group = random_group(list(range(length)), group_size=2)

        for i in range(length // 2):
            p1, p2 = group[i, 0], group[i, 1]
            V1, V2 = V[[p1], :], V[[p2], :]
            z = V1 - V2
            z_norm = np.linalg.norm(z)
            z_unit = z / z_norm
            t_bm = (2 * np.sqrt(self.Lambda) * z_norm ** (self.gamma / 2.0)) ** 2 * dt
            q = sphere_brown(d=self.d, t=t_bm, z=z_unit.ravel()).reshape(1, -1)
            z_delta = (q * z_norm - z) / 2.0
            V_out[p1] = (V1 + z_delta).ravel()
            V_out[p2] = (V2 - z_delta).ravel()

        return V_out

    # ------------------------------------------------------------------
    # Cross-section plot
    # ------------------------------------------------------------------
    def plot_cross_section(self, t, V_np, save_dir, method_label, n_pts=200):
        N = V_np.shape[0]
        a = np.linspace(-self.L, self.L, n_pts + 1).reshape(-1, 1)
        zeros = np.zeros_like(a)
        axes_pts = [
            np.hstack([a, zeros, zeros]),
            np.hstack([zeros, a, zeros]),
            np.hstack([zeros, zeros, a]),
        ]
        labels = ["v_x", "v_y", "v_z"]
        fnames = ["vx", "vy", "vz"]

        # Load reference cross-section
        ref_cs = self.get_reference_cross_section(t)

        tree = cKDTree(V_np)
        f_all = np.zeros((n_pts + 1, 3))
        for idx_ax, (pts, lbl, fn) in enumerate(zip(axes_pts, labels, fnames)):
            for j in range(n_pts + 1):
                idx = tree.query_ball_point(pts[j], r=self.sigma)
                if idx:
                    f_all[j, idx_ax] = np.sum(
                        mollifier(self.d, pts[j] - V_np[idx], self.epsilon)) / N
            plt.plot(a, f_all[:, idx_ax], marker="x", markersize=3, lw=0.9,
                     label=method_label)
            plt.plot(a, ref_cs[:, idx_ax], marker="*", markersize=3, lw=0.9,
                     label="Reference")
            plt.xlabel(lbl)
            plt.ylabel("f")
            plt.title(f"cross section of {lbl}, t={t}")
            plt.legend(fontsize=11)
            plt.grid(True, alpha=0.3)
            plt.savefig(save_dir / "figure" / f"T={t}_{fn}_cross_section.png", dpi=250)
            plt.close()

        np.save(save_dir / "data" / f"T={t}_cross_section.npy", f_all)

    # ------------------------------------------------------------------
    # Main solve loop
    # ------------------------------------------------------------------
    def solve(self, dt, V_init, save_dir, method, record_every=1.0,
              nf_model=None, nf_cfg=None, sigma_lut=None):
        """Run the full simulation.

        Parameters
        ----------
        method : 'NF', 'DSMC_GPU', or 'SBM'
        nf_model, nf_cfg, sigma_lut : required only for method='NF'
        """
        n_steps = int(round(self.T / dt))
        rec_interval = int(round(record_every / dt))
        save_interval = int(round(1.0 / dt))

        # Setup initial state (float64 for machine-precision conservation)
        if method in ("NF", "DSMC_GPU"):
            V = torch.from_numpy(V_init).to(dtype=torch.float64, device=DEVICE)
        else:
            V = V_init.copy()

        # Initial diagnostics & plot
        V_np = V.cpu().numpy() if isinstance(V, torch.Tensor) else V
        self.plot_cross_section(0.0, V_np, save_dir, method)
        diag = self.compute_diagnostics(V_np, 0.0)
        history = {k: [v] for k, v in diag.items()}
        print(f"t=0.000 | energy={diag['energy']:.6f} | rel_L2={diag['rel_L2']:.6f}")

        total_time = 0.0

        for step in range(n_steps):
            t0 = time.time()

            if method == "NF":
                V = self.step_NF(dt, V, nf_model, nf_cfg, sigma_lut=sigma_lut)
            elif method == "DSMC_GPU":
                V = self.step_DSMC_GPU(dt, V)
            elif method == "SBM":
                V = self.step_SBM(dt, V)

            total_time += time.time() - t0
            t_phys = (step + 1) * dt

            # Record diagnostics
            if (step + 1) % rec_interval == 0:
                V_np = V.cpu().numpy() if isinstance(V, torch.Tensor) else V
                diag = self.compute_diagnostics(V_np, t_phys)
                for k in history:
                    history[k].append(diag[k])
                print(f"t={t_phys:.3f} | energy={diag['energy']:.6f} "
                      f"| rel_L2={diag['rel_L2']:.6f}")

            # Cross-section plot every 1.0 time unit
            if (step + 1) % save_interval == 0:
                V_np = V.cpu().numpy() if isinstance(V, torch.Tensor) else V
                self.plot_cross_section(t_phys, V_np, save_dir, method)

            print(f"  step {step+1}/{n_steps} (t={t_phys:.3f}) done")

        print(f"\nTotal step time: {total_time:.2f}s ({total_time/60:.2f}min)")
        return V, history, total_time


# ===========================================================================
# Summary plots
# ===========================================================================

def save_summary(history, T, h_d, save_dir):
    """Save diagnostic data and summary figures.

    Saved arrays follow main_new.py conventions:
      abs_L2 scaled by h^{d/2}; entropy / rel_entropy scaled by h^d.
    """
    t_axis = np.linspace(0, T, len(history["energy"]))

    save_scale = {"abs_L2": h_d ** 0.5, "entropy": h_d, "rel_entropy": h_d}
    for key, vals in history.items():
        np.save(save_dir / "data" / f"{key}.npy",
                save_scale.get(key, 1.0) * np.array(vals))

    # --- Standard diagnostics ---
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))

    axes[0, 0].plot(t_axis, history["energy"])
    axes[0, 0].axhline(history["energy"][0], color="r", ls="--", lw=0.8)
    axes[0, 0].set(xlabel="t", ylabel="energy", title="Kinetic energy")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(t_axis, h_d ** 0.5 * np.array(history["abs_L2"]), marker="x",
                    markersize=4, lw=0.9)
    axes[0, 1].set(xlabel="t", ylabel="absolute L2 error", title="Absolute L2 error")
    axes[0, 1].grid(True, alpha=0.3)

    axes[0, 2].plot(t_axis, history["rel_L2"], marker="x", markersize=4, lw=0.9)
    axes[0, 2].set(xlabel="t", ylabel="relative L2 error", title="Relative L2 error")
    axes[0, 2].grid(True, alpha=0.3)

    axes[0, 3].plot(t_axis, h_d * np.array(history["entropy"]), marker="x",
                    markersize=4, lw=0.9)
    axes[0, 3].set(xlabel="t", ylabel="entropy", title="Entropy")
    axes[0, 3].grid(True, alpha=0.3)

    axes[1, 0].plot(t_axis, h_d * np.array(history["rel_entropy"]), marker="x",
                    markersize=4, lw=0.9)
    axes[1, 0].set(xlabel="t", ylabel="relative entropy", title="Relative entropy")
    axes[1, 0].grid(True, alpha=0.3)

    # P_xx relative error: reference = 2/3*exp(-t/2) + 4/3
    P_xx_ref = 2.0 / 3.0 * np.exp(-t_axis / 2.0) + 4.0 / 3.0
    P_xx_arr = np.array(history["P_xx"])
    P_xx_rel_err = np.abs(P_xx_arr - P_xx_ref) / P_xx_ref
    axes[1, 1].plot(t_axis, P_xx_rel_err, marker="x", markersize=4, lw=0.9)
    axes[1, 1].set(xlabel="t", ylabel="P_xx relative error", title="P_xx relative error")
    axes[1, 1].grid(True, alpha=0.3)

    # M_4 relative error: reference = 22/3*exp(-t/3) + 80/3
    M_4_ref = 22.0 / 3.0 * np.exp(-t_axis / 3.0) + 80.0 / 3.0
    M_4_arr = np.array(history["M_4"])
    M_4_rel_err = np.abs(M_4_arr - M_4_ref) / M_4_ref
    axes[1, 2].plot(t_axis, M_4_rel_err, marker="x", markersize=4, lw=0.9)
    axes[1, 2].set(xlabel="t", ylabel="M_4 relative error", title="M_4 relative error")
    axes[1, 2].grid(True, alpha=0.3)

    axes[1, 3].axis("off")

    fig.tight_layout()
    fig.savefig(save_dir / "figure" / "summary.png", dpi=250)
    plt.close(fig)


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="3D homogeneous velocity space (no C0 initial) solver: NF / DSMC_GPU / SBM",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--method", choices=["NF", "DSMC_GPU", "SBM"], default="NF",
                        help="collision method")
    parser.add_argument("--T", type=float, default=10.0, help="total time")
    parser.add_argument("--dt", type=float, default=0.1, help="time step")
    parser.add_argument("--N", type=int, default=500000, help="number of particles")
    parser.add_argument("--L", type=float, default=4.0, help="velocity truncation")
    parser.add_argument("--n", type=int, default=30, help="grid cells per axis")
    parser.add_argument("--epsilon", type=float, default=0.01, help="KDE bandwidth")
    parser.add_argument("--alpha", type=float, default=0.0, help="VSS alpha")
    parser.add_argument("--beta", type=float, default=0.0, help="VSS beta")
    parser.add_argument("--Lambda", type=float, default=1.0/12.0,
                        help="collision strength (2*Lambda_physical)")
    parser.add_argument("--gamma", type=float, default=0.0, help="collision category")
    parser.add_argument("--record-every", type=float, default=1.0,
                        help="record diagnostics every N time units")
    args = parser.parse_args()

    # --- Initial data (same handling as main_new.py: direct slice load) ---
    data_dir = SCRIPT_DIR  # data/3d_homogeneous_velocity_space_no_C0_initial/
    init_file = data_dir / "12000000_points_3d_homogeneous_velocity_space_no_C0_initial.npy"
    points = np.load(init_file)[:args.N]
    N = points.shape[0]
    print(f"Loaded {N} particles | method={args.method} | device={DEVICE}")

    # --- Output directory ---
    save_dir = data_dir / "result" / f"{args.method}_T={args.T}_dt={args.dt}_N={N}"
    (save_dir / "data").mkdir(parents=True, exist_ok=True)
    (save_dir / "figure").mkdir(parents=True, exist_ok=True)
    print(f"Results -> {save_dir}")

    # --- NF model & sigma_total LUT (loaded only for NF method) ---
    nf_model, nf_cfg, sigma_lut = None, None, None
    if args.method == "NF":
        nf_ckpt = data_dir / "NF_model.pt"
        nf_model, nf_cfg = load_nf_model(str(nf_ckpt), device=DEVICE)
        print(f"NF model loaded from {nf_ckpt}")
        l1_evaluator = Level1TorchEvaluator.from_file(
            str(data_dir / "SpectraL1_coefficients.npz"),
            device=str(DEVICE), dtype=torch.float64,
        )
        sigma_lut = SigmaTotalLUT(l1_evaluator, device=DEVICE)
        del l1_evaluator  # free evaluator memory after LUT is built

    # --- Solve ---
    solver = Solver3D(
        T=args.T, L=args.L, n=args.n,
        alpha=args.alpha, beta=args.beta, epsilon=args.epsilon,
        Lambda=args.Lambda, gamma=args.gamma,
    )
    V_final, history, elapsed = solver.solve(
        dt=args.dt, V_init=points, save_dir=save_dir,
        method=args.method, record_every=args.record_every,
        nf_model=nf_model, nf_cfg=nf_cfg, sigma_lut=sigma_lut,
    )

    # --- Save summary ---
    h_d = solver.h ** solver.d
    save_summary(history, args.T, h_d, save_dir)
    np.save(save_dir / "data" / "total_time.npy", elapsed)
    print(f"\nDone. Total step time = {elapsed:.2f}s")


if __name__ == "__main__":
    main()
