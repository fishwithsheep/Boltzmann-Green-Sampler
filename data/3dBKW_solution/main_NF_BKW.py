# -*- coding: utf-8 -*-
"""
3D BKW solution for Maxwell molecules — multi-method solver.

Methods available:
  - NF      : Normalizing Flow Green-function sampler (GPU, fast)
  - SBM     : Spherical Brownian Motion (numpy, reference)
  - DSMC    : Direct Simulation Monte Carlo (numpy, reference)

Run from project root:
    python data/3dBKW_solution/main_NF_BKW.py            # default: NF
    python data/3dBKW_solution/main_NF_BKW.py --method SBM
    python data/3dBKW_solution/main_NF_BKW.py --method DSMC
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

from bkw_utils import (  # noqa: E402 (local file in same directory)
    mollifier,
    random_group,
    sphere_brown,
    dsmc_collision_pairs_random,
    VSSKernelNumpy,
)
from seeding import set_global_seed  # noqa: E402
from nf_generate_samples import sample_from_model, load_nf_model  # noqa: E402
from spectra_l1 import Level1TorchEvaluator  # noqa: E402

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
# Physical constants
# ---------------------------------------------------------------------------
# T0 for BKW: initial time so that K(0) = 0.4
T0 = -6.0 * np.log(0.4)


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
        self._q_grid_f32 = q_grid.to(dtype=torch.float32)
        self._inv_dq = float((n_grid - 1) / (Q - q_min))
        elapsed = _time.time() - t0
        print(f"  SigmaTotalLUT built: {n_grid} pts in [{q_min:.3f}, {Q:.1f}], "
              f"range=[{self._table.min():.5f}, {self._table.max():.5f}], {elapsed:.2f}s")

    @torch.inference_mode()
    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        """Fast vectorized interpolation. Input/output are float32 on device."""
        # Clamp to valid range
        q_clamped = q.clamp(self.q_min, self.Q)
        # Fractional index
        idx_f = (q_clamped - self.q_min) * self._inv_dq
        idx_lo = idx_f.long().clamp(0, self.n_grid - 2)
        frac = idx_f - idx_lo.float()
        # Linear interpolation
        return self._table[idx_lo] * (1.0 - frac) + self._table[idx_lo + 1] * frac


# ===========================================================================
# Solver class
# ===========================================================================

class BKW3D:
    """3D BKW solver supporting NF / SBM / DSMC methods."""

    def __init__(self, T, L, n, alpha, beta, epsilon, sigma=0.5):
        self.T = T
        self.L = L
        self.n = n
        self.d = 3
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon
        self.sigma = sigma
        self.h = 2.0 * L / n

        # Velocity grid cell centers for KDE evaluation
        a_ = np.linspace(-L + self.h / 2, L - self.h / 2, n)
        gx, gy, gz = np.meshgrid(a_, a_, a_, indexing="ij")
        self.V_grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

        # Collision kernel (numpy, for SBM/DSMC reference)
        self.vss_np = VSSKernelNumpy()

    # ------------------------------------------------------------------
    # BKW exact solution
    # ------------------------------------------------------------------
    def exact_solution(self, t: float, V: np.ndarray = None) -> np.ndarray:
        T_abs = t + T0
        K = 1.0 - np.exp(-T_abs / 6.0)
        r2 = np.sum((V if V is not None else self.V_grid) ** 2, axis=-1)
        f = (1.0 / (2.0 * np.pi * K) ** 1.5
             * np.exp(-r2 / (2.0 * K))
             * (2.5 - 1.5 / K + (1.0 - K) / (2.0 * K ** 2) * r2))
        return f.reshape(-1, 1)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def compute_diagnostics(self, V: np.ndarray, t: float) -> dict:
        N = V.shape[0]
        kinetic_energy = 0.5 / N * np.sum(V ** 2)

        tree = cKDTree(V)
        n_cells = self.n ** self.d
        Z = np.zeros((n_cells, 1))
        for i in range(n_cells):
            idx = tree.query_ball_point(self.V_grid[i], r=self.sigma)
            if idx:
                Z[i] = np.sum(mollifier(self.d, self.V_grid[i] - V[idx], self.epsilon)) / N

        Z_exact = self.exact_solution(t)
        rel_L2 = np.linalg.norm(Z - Z_exact) / np.linalg.norm(Z_exact)

        pos = Z > 0
        entropy = np.sum(Z[pos] * np.log(Z[pos]))

        ratio_pos = (Z > 0) & (Z_exact > 0)
        rel_entropy = np.sum(Z[ratio_pos] * np.log(Z[ratio_pos] / Z_exact[ratio_pos]))

        return {"energy": kinetic_energy, "rel_L2": rel_L2,
                "entropy": entropy, "rel_entropy": rel_entropy}

    # ------------------------------------------------------------------
    # NF collision step (GPU, fully vectorized)
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def step_NF(self, dt: float, V: torch.Tensor, nf_model, nf_cfg,
                sigma_lut: "SigmaTotalLUT" = None) -> torch.Tensor:
        length = V.shape[0]
        V_out = V.clone()

        # GPU random permutation (replaces slow Python list shuffle)
        perm = torch.randperm(length, device=DEVICE)
        idx_a = perm[: length // 2 * 2: 2]   # even indices
        idx_b = perm[1: length // 2 * 2: 2]  # odd indices

        Z = V[idx_a] - V[idx_b]
        module = torch.linalg.norm(Z, dim=1, keepdim=True).clamp(min=1e-12)
        q_flat = module.squeeze()  # (n_pairs,)

        # Collision frequency: K = sigma_total_fitted(q) * q (via LUT).
        # float32 is enough here — it only affects the collision probability,
        # not energy conservation.
        sigma_tot = sigma_lut(q_flat.to(torch.float32))
        K = sigma_tot.to(torch.float64) * q_flat  # (n_pairs,)
        no_collision = torch.rand(length // 2, device=DEVICE) < torch.exp(-K * dt)

        Z = Z[~no_collision]
        module = module[~no_collision]
        if Z.shape[0] == 0:
            return V_out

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
        # python E:\Python\learn_Boltzmann_eq_collision_new\data\3dBKW_solution\main_NF_BKW.py
        a_idx = idx_a[~no_collision]
        b_idx = idx_b[~no_collision]
        cm = 0.5 * (V[a_idx] + V[b_idx])
        V_out[a_idx] = cm + z_half
        V_out[b_idx] = cm - z_half
        
        return V_out

    # ------------------------------------------------------------------
    # SBM collision step (numpy, reference)
    # ------------------------------------------------------------------
    def step_SBM(self, dt: float, V: np.ndarray) -> np.ndarray:
        length = V.shape[0]
        Lambda = 1.0 / 12.0  # 2 * (1/24)
        V_out = np.zeros_like(V)
        group = random_group(list(range(length)), group_size=2)

        for i in range(length // 2):
            p1, p2 = group[i, 0], group[i, 1]
            V1, V2 = V[[p1], :], V[[p2], :]
            z = V1 - V2
            z_norm = np.linalg.norm(z)
            z_unit = z / z_norm
            t_bm = (2 * np.sqrt(Lambda) * z_norm ** (self.alpha / 2.0)) ** 2 * dt
            q = sphere_brown(d=self.d, t=t_bm, z=z_unit.ravel()).reshape(1, -1)
            z_delta = (q * z_norm - z) / 2.0
            V_out[p1] = (V1 + z_delta).ravel()
            V_out[p2] = (V2 - z_delta).ravel()

        return V_out

    # ------------------------------------------------------------------
    # DSMC collision step (numpy, reference)
    # ------------------------------------------------------------------
    def step_DSMC(self, dt: float, V: np.ndarray) -> np.ndarray:
        length = V.shape[0]
        if self.alpha >= 0:
            maximum = self.vss_np.sigma_total(2.0 * self.L, self.alpha) * 2.0 * self.L
        else:
            maximum = self.vss_np.sigma_total(0.001, self.alpha) * 0.001

        collision_num = int(np.round(0.5 * (length - 1) * dt * maximum))
        pairs = dsmc_collision_pairs_random(list(range(length)), collision_num)

        for p1, p2 in pairs:
            V1, V2 = V[[p1], :], V[[p2], :]
            z = V1 - V2
            z_norm = np.linalg.norm(z)
            if z_norm < 1e-14:
                continue

            if maximum * np.random.rand() < self.vss_np.sigma_total(z_norm, self.alpha) * z_norm:
                Z_normed = z / z_norm
                theta = np.arccos(2 * np.random.rand() - 1)
                phi = np.random.rand() * 2 * np.pi

                help_vector = np.array([[0, 0, 1.0]])
                if abs(Z_normed @ help_vector.T) > 0.95:
                    help_vector = np.array([[0, 1.0, 0]])

                u_1 = np.cross(Z_normed, help_vector)
                u_1 = u_1 / np.linalg.norm(u_1)
                u_2 = np.cross(Z_normed, u_1)

                z_half = (Z_normed * np.cos(theta)
                          + np.sin(theta) * (np.cos(phi) * u_1 + np.sin(phi) * u_2)
                          ) * z_norm / 2.0
                V[p1] = (0.5 * (V1 + V2) + z_half).ravel()
                V[p2] = (0.5 * (V1 + V2) - z_half).ravel()

        return V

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
        labels = [r"$v_x$", r"$v_y$", r"$v_z$"]
        fnames = ["vx", "vy", "vz"]

        tree = cKDTree(V_np)
        f_all = np.zeros((n_pts + 1, 3))
        for idx_ax, (pts, lbl, fn) in enumerate(zip(axes_pts, labels, fnames)):
            for j in range(n_pts + 1):
                idx = tree.query_ball_point(pts[j], r=self.sigma)
                if idx:
                    f_all[j, idx_ax] = np.sum(mollifier(self.d, pts[j] - V_np[idx], self.epsilon)) / N
            plt.plot(a, f_all[:, idx_ax], marker="x", markersize=3, lw=0.9, label=method_label)
            plt.plot(a, self.exact_solution(t, pts), marker="*", markersize=3, lw=0.9, label="Exact")
            plt.xlabel(lbl)
            plt.ylabel(r"$f$")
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
        method : 'NF', 'SBM', or 'DSMC'
        nf_model, nf_cfg, sigma_lut : required only for method='NF'
        """
        n_steps = int(round(self.T / dt))
        rec_interval = int(round(record_every / dt))
        save_interval = int(round(1.0 / dt))

        # Setup initial state (float64 for machine-precision conservation)
        if method == "NF":
            V = torch.from_numpy(V_init).to(dtype=torch.float64, device=DEVICE)
        else:
            V = V_init.copy()

        # Initial diagnostics & plot
        V_np = V.cpu().numpy() if isinstance(V, torch.Tensor) else V
        self.plot_cross_section(0.0, V_np, save_dir, method)
        diag = self.compute_diagnostics(V_np, 0.0)
        history = {k: [v] for k, v in diag.items()}
        print(f"t=0.000 | energy={diag['energy']} | rel_L2={diag['rel_L2']}")

        total_time = 0.0

        for step in range(n_steps):
            t0 = time.time()

            if method == "NF":
                V = self.step_NF(dt, V, nf_model, nf_cfg, sigma_lut=sigma_lut)
            elif method == "SBM":
                V = self.step_SBM(dt, V)
            elif method == "DSMC":
                V = self.step_DSMC(dt, V)

            total_time += time.time() - t0
            t_phys = (step + 1) * dt

            # Record diagnostics
            if (step + 1) % rec_interval == 0:
                V_np = V.cpu().numpy() if isinstance(V, torch.Tensor) else V
                diag = self.compute_diagnostics(V_np, t_phys)
                for k in history:
                    history[k].append(diag[k])
                print(f"t={t_phys} | energy={diag['energy']} "
                      f"| rel_L2={diag['rel_L2']}")

            # Cross-section plot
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
    """Save diagnostic data and summary figure."""
    t_axis = np.linspace(0, T, len(history["energy"]))

    for key, vals in history.items():
        np.save(save_dir / "data" / f"{key}.npy", np.array(vals))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    axes[0, 0].plot(t_axis, history["energy"])
    axes[0, 0].axhline(history["energy"][0], color="r", ls="--", lw=0.8)
    axes[0, 0].set(xlabel="t", ylabel="energy", title="Kinetic energy")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(t_axis, history["rel_L2"], marker="x", markersize=4, lw=0.9)
    axes[0, 1].set(xlabel="t", ylabel=r"relative $L_2$ error", title=r"Relative $L_2$ error")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(t_axis, h_d * np.array(history["entropy"]), marker="x", markersize=4, lw=0.9)
    axes[1, 0].set(xlabel="t", ylabel="entropy", title="Entropy")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(t_axis, h_d * np.array(history["rel_entropy"]), marker="x", markersize=4, lw=0.9)
    axes[1, 1].set(xlabel="t", ylabel="relative entropy", title="Relative entropy")
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_dir / "figure" / "summary.png", dpi=250)
    plt.close(fig)


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="3D BKW solver: NF / SBM / DSMC",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--method", choices=["NF", "SBM", "DSMC"], default="NF",
                        help="collision method")
    parser.add_argument("--T", type=float, default=10.0, help="total time")
    parser.add_argument("--dt", type=float, default=0.1, help="time step")
    parser.add_argument("--N", type=int, default=500000, help="number of particles")
    parser.add_argument("--L", type=float, default=4.0, help="velocity truncation")
    parser.add_argument("--n", type=int, default=30, help="grid cells per axis")
    parser.add_argument("--epsilon", type=float, default=0.01, help="KDE bandwidth")
    parser.add_argument("--alpha", type=float, default=0.0, help="VSS alpha")
    parser.add_argument("--beta", type=float, default=0.0, help="VSS beta")
    parser.add_argument("--record-every", type=float, default=1.0,
                        help="record diagnostics every N time units")
    args = parser.parse_args()

    # --- Initial data ---
    data_dir = PROJECT_ROOT / "data" / "3dBKW_solution"
    points = np.load(data_dir / "10000000_points_3d-Maxwell.npy")[:args.N]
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
    solver = BKW3D(
        T=args.T, L=args.L, n=args.n,
        alpha=args.alpha, beta=args.beta, epsilon=args.epsilon,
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
