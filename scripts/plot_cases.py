# -*- coding: utf-8 -*-
"""
Plot diagnostics for three data cases (BKW, Ar, no_C0).

For each case, generates separate PDF figures comparing:
  - reference / analytic solution
  - NF N=500000
  - NF N=5000000

Quantities plotted:
  - Energy (3 lines)
  - Relative L2 error (2 lines, no reference)
  - v_x / v_y / v_z cross section at T=1 and T=10 (3 lines)
  - P_xx and M_4 (only no_C0, 3 lines)

All fonts 30, legend frameon, no title, output PDF.

Usage (run from project root):
    python scripts/plot_cases.py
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

my_colors = [
    "#1f77b4",  # 蓝
    "#d62728",  # 红
    "#ff7f0e",  # 橙
    "#9467bd",  # 紫
    "#8c564b",  # 棕
    ]

PROJECT_ROOT = Path(__file__).resolve().parent.parent

L = 4.0               # velocity truncation
N_PTS = 200           # cross-section grid resolution
CROSS_TS = [1.0, 10.0]  # times for cross-section plots
NF_T = 10.0           # NF simulation total time
NF_N_POINTS = 11   # number of recorded time points (T=0..10, step 1)

FONT_SIZE = 30

# line colours / labels
C_REF = "#000000"
C_NF5 = "#1f77b4"
C_NF50 = "#ff7f0e"
L_REF = r"$Reference$"
L_NF5 = r"$N=500000$"
L_NF50 = r"$N=5000000$"


# ============================================================
# Case definitions
# ============================================================

CASES = {
    "BKW": {
        "folder": "data/3dBKW_solution",
        "ref_type": "analytic_bkw",
        "ref_dir": None,
        "nf_dirs": [
            "result/NF_T=10.0_dt=0.1_N=500000/data",
            "result/NF_T=10.0_dt=0.1_N=5000000/data",
        ],
        "has_P_xx_M_4": False,
    },
    "Ar": {
        "folder": "data/3d_homogeneous_velocity_space_Ar",
        "ref_type": "precomputed",
        "ref_dir": "reference(T=100_dt=0.01_N=10000000)/data",
        "nf_dirs": [
            "result/NF_T=10.0_dt=0.1_N=500000/data",
            "result/NF_T=10.0_dt=0.1_N=5000000/data",
        ],
        "has_P_xx_M_4": False,
    },
    "no_C0": {
        "folder": "data/3d_homogeneous_velocity_space_no_C0_initial",
        "ref_type": "precomputed",
        "ref_dir": "reference(T=100_dt=0.01_N=12000000)/data",
        "nf_dirs": [
            "result/NF_T=10.0_dt=0.1_N=500000/data",
            "result/NF_T=10.0_dt=0.1_N=5000000/data",
        ],
        "has_P_xx_M_4": True,
    },
}


# ============================================================
# BKW analytic solution
# ============================================================

_T0_BKW = -6.0 * np.log(0.4)


def bkw_exact(t: float, V: np.ndarray) -> np.ndarray:
    """BKW exact density at time *t* evaluated at points *V* (N, 3)."""
    T_abs = t + _T0_BKW
    K = 1.0 - np.exp(-T_abs / 6.0)
    r2 = np.sum(V ** 2, axis=-1)
    return (
        1.0 / (2.0 * np.pi * K) ** 1.5
        * np.exp(-r2 / (2.0 * K))
        * (2.5 - 1.5 / K + (1.0 - K) / (2.0 * K ** 2) * r2)
    )


def bkw_cross_section(t: float):
    """Return (velocity_axis, cross_section[201, 3]) for the BKW exact solution."""
    a = np.linspace(-L, L, N_PTS + 1).reshape(-1, 1)
    z = np.zeros_like(a)
    pts = [np.hstack([a, z, z]), np.hstack([z, a, z]), np.hstack([z, z, a])]
    cs = np.column_stack([bkw_exact(t, p) for p in pts])
    return a.flatten(), cs


# ============================================================
# no_C0 analytic references
# ============================================================

def p_xx_ref(t: np.ndarray) -> np.ndarray:
    """P_xx reference: 2/3 * exp(-t/2) + 4/3."""
    return 2.0 / 3.0 * np.exp(-np.asarray(t, dtype=float) / 2.0) + 4.0 / 3.0


def m_4_ref(t: np.ndarray) -> np.ndarray:
    """M_4 reference: 22/3 * exp(-t/3) + 80/3."""
    return 22.0 / 3.0 * np.exp(-np.asarray(t, dtype=float) / 3.0) + 80.0 / 3.0


# ============================================================
# Helpers
# ============================================================

def _load(path) -> np.ndarray | None:
    p = Path(path)
    if not p.exists():
        return None
    return np.load(str(p))


def _nf_time(n: int) -> np.ndarray:
    return np.linspace(0, NF_T, n)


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
# Plot: time series (energy, rel_L2, P_xx, M_4)
# ============================================================

def plot_time_series(case_name, cfg, npy_name, ylabel, ref_values=None):
    """Plot a 1-D time series.

    *ref_values*: array of length NF_N_POINTS, or None (no reference line).
    """
    folder = PROJECT_ROOT / cfg["folder"]
    t_nf = _nf_time(NF_N_POINTS)

    fig, ax = plt.subplots(figsize=(12, 8))

    if ref_values is not None:
        ax.plot(t_nf, ref_values, "-", color=C_REF, lw=3, label=L_REF)

    for nf_dir, color, label in zip(cfg["nf_dirs"], [C_NF5, C_NF50], [L_NF5, L_NF50]):
        data = _load(folder / nf_dir / f"{npy_name}.npy")
        if data is None:
            print(f"  [skip] {npy_name} not found in {nf_dir}")
            continue
        t = _nf_time(len(data))
        ax.plot(t, data, "-", color=color, lw=3, label=label)

    _style_ax(ax, r"$t$", ylabel)
    fig.tight_layout()
    _save(fig, folder / "plot" / f"{npy_name}.pdf")


def plot_relative_error(case_name, cfg, npy_name, ylabel, ref_func):
    """Plot relative error: |value - ref| / ref.

    *ref_func*: callable that takes time array and returns reference values.
    """
    folder = PROJECT_ROOT / cfg["folder"]
    t_nf = _nf_time(NF_N_POINTS)
    ref_values = ref_func(t_nf)

    fig, ax = plt.subplots(figsize=(12, 8))

    for nf_dir, color, label in zip(cfg["nf_dirs"], [C_NF5, C_NF50], [L_NF5, L_NF50]):
        data = _load(folder / nf_dir / f"{npy_name}.npy")
        if data is None:
            print(f"  [skip] {npy_name} not found in {nf_dir}")
            continue
        t = _nf_time(len(data))
        rel_err = np.abs(data - ref_values[:len(data)]) / ref_values[:len(data)]
        ax.plot(t, rel_err, "-", color=color, lw=3, label=label)

    _style_ax(ax, r"$t$", ylabel)
    fig.tight_layout()
    _save(fig, folder / "plot" / f"{npy_name}_rel_error.pdf")


# ============================================================
# Plot: cross section
# ============================================================

def plot_cross_section(case_name, cfg, axis_idx, axis_label, file_label, t_val):
    """Plot cross section along one velocity axis at T=*t_val*.

    *axis_label*  — LaTeX string for the x-axis (e.g. r"$v_x$").
    *file_label*  — safe string for the filename (e.g. "v_x").
    """
    folder = PROJECT_ROOT / cfg["folder"]
    a = np.linspace(-L, L, N_PTS + 1)

    fig, ax = plt.subplots(figsize=(12, 8))

    # --- NF ---
    for nf_dir, color, label, marker in zip(cfg["nf_dirs"], [C_NF5, C_NF50], [L_NF5, L_NF50], ["o", "s"]):
        nf_cs = _load(folder / nf_dir / f"T={t_val}_cross_section.npy")
        if nf_cs is None:
            print(f"  [skip] cross section not found in {nf_dir}")
            continue
        ax.plot(a, nf_cs[:, axis_idx], "-", color=color, lw=6, label=label)
        
        # --- reference ---
    if cfg["ref_type"] == "analytic_bkw":
        _, cs = bkw_cross_section(t_val)
        ax.plot(a, cs[:, axis_idx], "--", color=C_REF, lw=2, label=L_REF)
    else:
        ref_cs = _load(folder / cfg["ref_dir"] / f"T={t_val}_cross_section.npy")
        if ref_cs is not None:
            ax.plot(a, ref_cs[:, axis_idx], "--", color=C_REF, lw=2, label=L_REF)

    _style_ax(ax, axis_label, r"$f$")
    fig.tight_layout()
    _save(fig, folder / "plot" / f"{file_label}_cross_T{t_val}.pdf")


# ============================================================
# Main
# ============================================================

def main():
    for case_name, cfg in CASES.items():
        print(f"\n{'='*60}")
        print(f"  Case: {case_name}")
        print(f"{'='*60}")

        folder = PROJECT_ROOT / cfg["folder"]
        t_nf = _nf_time(NF_N_POINTS)

        # ---- Energy ----
        print("\n[Energy]")
        if cfg["ref_type"] == "analytic_bkw":
            ref_energy = np.full(NF_N_POINTS, 1.5)
        else:
            ref_data = _load(folder / cfg["ref_dir"] / "particle_energy.npy")
            ref_energy = ref_data[:NF_N_POINTS] if ref_data is not None else None
        plot_time_series(case_name, cfg, "energy", r"$\mathcal{E}$",
                         ref_values=ref_energy)

        # ---- Relative L2 error (no reference) ----
        print("\n[Relative L2 error]")
        plot_time_series(case_name, cfg, "rel_L2", r"$\varepsilon_{\mathrm{rel}}$",
                         ref_values=None)

        # ---- Cross sections (T=1 and T=10) ----
        for t_val in CROSS_TS:
            for idx, latex_lbl, file_lbl in [
                (0, r"$v_x$", "v_x"),
                (1, r"$v_y$", "v_y"),
                (2, r"$v_z$", "v_z"),
            ]:
                print(f"\n[{file_lbl} cross section T={t_val}]")
                plot_cross_section(case_name, cfg, idx, latex_lbl, file_lbl, t_val)

        # ---- P_xx and M_4 relative error (only no_C0) ----
        if cfg["has_P_xx_M_4"]:
            print("\n[P_xx relative error]")
            plot_relative_error(case_name, cfg, "P_xx", r"$\varepsilon_{\mathrm{rel},P_{xx}}$", p_xx_ref)

            print("\n[M_4 relative error]")
            plot_relative_error(case_name, cfg, "M_4", r"$\varepsilon_{\mathrm{rel},M_4}$", m_4_ref)

    print(f"\n{'='*60}")
    print("All done.")


if __name__ == "__main__":
    main()
