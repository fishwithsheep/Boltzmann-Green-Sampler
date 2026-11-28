# -*- coding: utf-8 -*-
"""
Plot diagnostics for 1d3v Riemann problem (Maxwell molecules, reflect BC).

Generates separate PDF figures comparing:
  - reference (DSMC) solution
  - NF N=500000
  - NF N=1000000
  - NF N=5000000

Quantities plotted:
  - Energy (time series, 4 lines)
  - Relative L2 error (time series, 3 lines, no reference)
  - Density at T=0.25 (spatial profile, 4 lines)
  - Macroscopic velocity at T=0.25 (spatial profile, 4 lines)
  - Temperature at T=0.25 (spatial profile, 4 lines)
  - Phase space f(x, v_x) at T=0.25 (heat map, separate for each N)

All fonts 30, legend frameon, no title, output PDF.

Usage (run from project root):
    python scripts/plot_riemann.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Use real LaTeX if available, otherwise fall back to mathtext.
try:
    from subprocess import run as _run
    _run(["latex", "--version"], capture_output=True, check=True)
    plt.rcParams["text.usetex"] = True
except Exception:
    plt.rcParams["text.usetex"] = False

# ============================================================
# Global configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CASE_FOLDER = "data/1d3v_nohomogeneous_Riemanm_problem_Maxwell"
REF_DIR = "reference(T=0.25_dt=0.001_N=10000000_nx=100_Kn=1_bc=reflect)/data"
NF_DIRS = [
    "result/NF_T=0.25_dt=0.005_N=500000_nx=100_Kn=1_bc=reflect/data",
    "result/NF_T=0.25_dt=0.005_N=5000000_nx=100_Kn=1_bc=reflect/data",
]

T_PLOTS = [0.05, 0.25]     # times for spatial profiles and phase space
L_X = 1.0            # spatial domain length
N_X = 100            # number of spatial bins

FONT_SIZE = 30

# line colours / labels
C_REF = "#000000"
C_NF5 = "#1f77b4"
C_NF50 = "#ff7f0e"
L_REF = r"$Reference$"
L_NF5 = r"$N=500000$"
L_NF50 = r"$N=5000000$"


# ============================================================
# Helpers
# ============================================================

def _load(path) -> np.ndarray | None:
    p = Path(path)
    if not p.exists():
        return None
    return np.load(str(p))


def _style_ax(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, fontsize=FONT_SIZE)
    ax.set_ylabel(ylabel, fontsize=FONT_SIZE)
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE)
    ax.legend(fontsize=FONT_SIZE, frameon=True)
    ax.grid(True, alpha=0.3)


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), format="pdf")
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# Plot: time series (energy, rel_L2)
# ============================================================

def plot_time_series(npy_name, ylabel, ref_values=None):
    """Plot a 1-D time series.

    *ref_values*: array or None (no reference line).
    """
    folder = PROJECT_ROOT / CASE_FOLDER

    fig, ax = plt.subplots(figsize=(12, 8))

    if ref_values is not None:
        # Reference has more time points, interpolate to match NF time axis
        t_ref_full = np.linspace(0, T_PLOTS[-1], len(ref_values))
        ax.plot(t_ref_full, ref_values, "-", color=C_REF, lw=1.8, label=L_REF)

    colors = [C_NF5, C_NF50]
    labels = [L_NF5, L_NF50]
    for nf_dir, color, label in zip(NF_DIRS, colors, labels):
        data = _load(folder / nf_dir / f"{npy_name}.npy")
        if data is None:
            print(f"  [skip] {npy_name} not found in {nf_dir}")
            continue
        t = np.linspace(0, T_PLOTS[-1], len(data))
        ax.plot(t, data, "-", color=color, lw=3, label=label)

    _style_ax(ax, r"$t$", ylabel)
    fig.tight_layout()
    _save(fig, folder / "plot" / f"{npy_name}.pdf")


# ============================================================
# Plot: spatial profile (density, velocity, temperature)
# ============================================================

def plot_spatial_profile(npy_name, ylabel, file_label, t_val, col_idx=0):
    """Plot spatial profile at time t_val.
    
    col_idx: 0=density, 1=velocity, 2=temperature
    """
    folder = PROJECT_ROOT / CASE_FOLDER
    x_centers = np.linspace(L_X / N_X / 2, L_X - L_X / N_X / 2, N_X)

    fig, ax = plt.subplots(figsize=(12, 8))

    # --- NF ---
    colors = [C_NF5, C_NF50]
    labels = [L_NF5, L_NF50]
    for nf_dir, color, label in zip(NF_DIRS, colors, labels):
        nf_data = _load(folder / nf_dir / f"T={t_val}_macroscopic_amount.npy")
        if nf_data is None:
            print(f"  [skip] macroscopic_amount not found in {nf_dir}")
            continue
        ax.plot(x_centers, nf_data[:, col_idx], "-", color=color, lw=6, label=label)
        
    # --- reference ---
    ref_data = _load(folder / REF_DIR / f"T={t_val}_macroscopic_amount.npy")
    if ref_data is not None:
        ax.plot(x_centers, ref_data[:, col_idx], "--", color=C_REF, lw=2, label=L_REF)

    _style_ax(ax, r"$x$", ylabel)
    fig.tight_layout()
    _save(fig, folder / "plot" / f"{file_label}_T{t_val}.pdf")


# ============================================================
# Plot: phase space heat map
# ============================================================

def plot_phase_space(t_val):
    """Plot phase space f(x, v_x) heat map at time t_val for each NF case."""
    folder = PROJECT_ROOT / CASE_FOLDER

    colors = [C_NF5, C_NF50]
    labels = [L_NF5, L_NF50]
    for nf_dir, color, label in zip(NF_DIRS, colors, labels):
        f_xvx = _load(folder / nf_dir / f"T={t_val}_f_xvx.npy")
        if f_xvx is None:
            print(f"  [skip] f_xvx not found in {nf_dir}")
            continue

        n_gx, n_gv = f_xvx.shape
        x_c = np.linspace(L_X / n_gx / 2, L_X - L_X / n_gx / 2, n_gx)
        # v_max is typically 4.0 for this problem
        v_max = 4.0
        v_c = np.linspace(-v_max + v_max / n_gv, v_max - v_max / n_gv, n_gv)

        fig, ax = plt.subplots(figsize=(12, 8))
        pcm = ax.pcolormesh(x_c, v_c, f_xvx.T, shading="gouraud", cmap="coolwarm")
        cbar = fig.colorbar(pcm, ax=ax)
        cbar.set_label(r"$f(x, v_x)$", fontsize=FONT_SIZE)          # 设置标签字体大小
        cbar.ax.tick_params(labelsize=FONT_SIZE)                   # 设置刻度字体大小
        ax.set_xlabel(r"$x$", fontsize=FONT_SIZE)
        ax.set_ylabel(r"$v_x$", fontsize=FONT_SIZE)
        ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE)
        fig.tight_layout()

        # Extract N from directory name
        n_str = nf_dir.split("N=")[1].split("_")[0]
        _save(fig, folder / "plot" / f"phase_space_N{n_str}_T{t_val}.pdf")


# ============================================================
# Main
# ============================================================

def main():
    folder = PROJECT_ROOT / CASE_FOLDER
    print(f"\n{'='*60}")
    print(f"  1d3v Riemann problem (reflect BC)")
    print(f"{'='*60}")

    # ---- Energy ----
    print("\n[Energy]")
    ref_energy = _load(folder / REF_DIR / "energy.npy")
    plot_time_series("energy", r"$\mathcal{E}$", ref_values=ref_energy)

    # ---- Relative L2 error (no reference) ----
    print("\n[Relative L2 error]")
    plot_time_series("rel_L2", r"$\varepsilon_{\mathrm{rel}}$", ref_values=None)

    # ---- Spatial profiles at T=0.05 and T=0.25 ----
    for t_val in T_PLOTS:
        print(f"\n[Density at T={t_val}]")
        plot_spatial_profile("macroscopic_amount", r"$\rho$", "density", t_val, col_idx=0)

        print(f"\n[Macroscopic velocity at T={t_val}]")
        plot_spatial_profile("macroscopic_amount", r"$u$", "macroscopic_velocity", t_val, col_idx=1)

        print(f"\n[Temperature at T={t_val}]")
        plot_spatial_profile("macroscopic_amount", r"$T$", "temperature", t_val, col_idx=2)

    # ---- Phase space at T=0.05 and T=0.25 ----
    for t_val in T_PLOTS:
        print(f"\n[Phase space f(x, v_x) at T={t_val}]")
        plot_phase_space(t_val)

    print(f"\n{'='*60}")
    print("All done.")


if __name__ == "__main__":
    main()
