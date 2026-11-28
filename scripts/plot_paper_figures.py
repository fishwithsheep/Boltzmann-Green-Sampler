"""
Generate publication figures (main + supplement) from a fitted SpectraL1 model.

Reads the fitted coefficients (``*_coefficients.npz``), the fit config
(``*_fit_config.json``) and the pipeline config (``config.json``) from an
experiment folder, then produces two publication-quality figures:

  * ``main_figure.png``  — 1x4 panel:

      (1) g(q,theta) = sigma(q,theta)*sin(theta) for selected |q|
          (fitted solid, theory dashed)
      (2) eigenvalue curves lambda_l(q), l=1,3,5
          (fitted solid, theory dashed)
      (3) max relative eigenvalue error over l=1..10 on [q_min, Q]
          (log scale)
      (4) high-l convergence  E_l^infty = ||lambda_l - q*sigma_total||_1
          / ||q*sigma_total||_1  on [q_min, Q]  (log scale)

  * ``supplement_figure.png`` — 2x3 panel:

      Row 1: b, partial_theta b, g   (fitted solid, theory dashed)
      Row 2: |error b|, |error partial_theta b|, |error g|  (log scale)

Usage
-----
Run from the ``src`` directory (or from the project root — the script adds
``src`` to ``sys.path`` automatically)::

    python scripts/plot_paper_figures.py <folder>

Examples::

    python scripts/plot_paper_figures.py 20260806_230010_SpectraL1eigen_NFgreen
    python scripts/plot_paper_figures.py experiments/20260721_233527_SpectraL1eigen_NFgreen
    python scripts/plot_paper_figures.py examples/argon/assets

If ``config.json`` is missing from the folder, supply the VSS parameters
explicitly on the command line::

    python scripts/plot_paper_figures.py <folder> --alpha 1.0 --beta 2.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = True

# ---------------------------------------------------------------------------
# Ensure src/ is importable regardless of the working directory.
# ---------------------------------------------------------------------------
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch
from spectra_l1 import (
    Level1TorchEvaluator,
    theory_lambda_values,
    _vss_true_b,
    _vss_true_b_theta,
)

my_colors = [
    "#1f77b4",  # 蓝
    "#d62728",  # 红
    "#ff7f0e",  # 橙
    "#9467bd",  # 紫
    "#8c564b",  # 棕
    ]

# ============================================================
# Path / config resolution
# ============================================================

def _resolve_folder(folder_arg: str) -> Path:
    """Resolve the experiment folder from a CLI argument.

    Accepts an absolute path, a folder name under ``experiments/``, or a
    relative path from the project root (e.g. ``data/3d_..._Ar``).
    """
    p = Path(folder_arg)
    if p.is_absolute() and p.is_dir():
        return p
    project_root = _SRC_DIR.parent
    for candidate in (project_root / "experiments" / folder_arg,
                      project_root / folder_arg):
        if candidate.is_dir():
            return candidate
    if p.is_dir():
        return p
    raise FileNotFoundError(
        f"Folder not found: {folder_arg}\n"
        f"  tried: {p}, {project_root / 'experiments' / folder_arg}, "
        f"{project_root / folder_arg}")


def _load_config(folder: Path) -> dict:
    """Load ``config.json`` from the folder (returns ``{}`` if absent)."""
    path = folder / "config.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _find_coef_stem(folder: Path) -> Path:
    """Find the coefficient file stem (e.g. ``.../SpectraL1``).

    Globs for ``*_coefficients.npz`` and strips the suffix.
    """
    npzs = sorted(folder.glob("*_coefficients.npz"))
    if not npzs:
        raise FileNotFoundError(f"No *_coefficients.npz found in {folder}")
    npz = npzs[0]
    stem_name = npz.name[:-len("_coefficients.npz")]
    return folder / stem_name


def _get_params(config: dict, args: argparse.Namespace) -> dict:
    """Extract physical parameters from ``config.json`` with CLI fallbacks."""
    pipeline = config.get("pipeline", {})
    C_default = 1.0 / (4.0 * np.pi)
    return {
        "alpha":      float(args.alpha if args.alpha is not None
                            else pipeline.get("alpha_true", 1.0)),
        "beta":       float(args.beta if args.beta is not None
                            else pipeline.get("beta_true", 2.0)),
        "C":          float(args.C if args.C is not None
                            else pipeline.get("C", C_default)),
        "q_min":      float(pipeline.get("q_min", 0.05)),
        "Q":          float(pipeline.get("Q", 10.0)),
        "n_theta":    int(pipeline.get("n_theta_eval", 600)),
        "signed":     bool(pipeline.get("signed", False)),
    }



# ============================================================
# Fitted-value helpers (Level1TorchEvaluator)
# ============================================================

def _fitted_b_btheta_g(evaluator: Level1TorchEvaluator,
                        q_val: float, theta_np: np.ndarray):
    """Compute fitted b, b_theta, g at scalar *q* for a theta array.

    Returns three numpy arrays of shape ``(len(theta_np),)``::

        b       = b0(q) * h(q, theta)
        b_theta = b0(q) * h_theta(q, theta)
        g       = b0(q)^2 * max(h, 0) * |h_theta|
    """
    q_t = torch.as_tensor([q_val], dtype=evaluator.dtype, device=evaluator.device)
    theta_t = torch.as_tensor(theta_np, dtype=evaluator.dtype,
                              device=evaluator.device)
    h, ht = evaluator.h_and_htheta(q_t, theta_t)
    b0_val = float(evaluator.b0(q_t).item())
    h_np = h.detach().cpu().numpy()
    ht_np = ht.detach().cpu().numpy()
    b = b0_val * h_np
    b_theta = b0_val * ht_np
    g = (b0_val ** 2) * np.maximum(h_np, 0.0) * np.abs(ht_np)
    return b, b_theta, g


def _fitted_lambda(evaluator: Level1TorchEvaluator, l_list, q_np,
                   n_theta: int, signed: bool):
    """Fitted eigenvalues ``lambda_l(q)`` for a list of *l* values.

    Returns numpy array of shape ``(len(q_np), len(l_list))``.
    """
    q_t = torch.as_tensor(q_np, dtype=evaluator.dtype, device=evaluator.device)
    lam = evaluator.compute_lambda(l_list, q_t, n_theta=n_theta, signed=signed)
    return lam.detach().cpu().numpy()


def _fitted_q_sigma_total(evaluator: Level1TorchEvaluator, q_np, n_theta: int):
    """Fitted ``q * sigma_total(q)`` — the l->infinity limit of lambda_l.

    Returns numpy array of shape ``(len(q_np),)``.
    """
    q_t = torch.as_tensor(q_np, dtype=evaluator.dtype, device=evaluator.device)
    sig = evaluator.sigma_total(q_t, n_theta=n_theta)
    return q_np * sig.detach().cpu().numpy()


# ============================================================
# Main figure (1x4)
# ============================================================

def make_main_figure(evaluator: Level1TorchEvaluator, params: dict,
                     save_dir: Path):
    """Generate the 1x4 main publication figure."""
    #plt.style.use('seaborn-v0_8-whitegrid')
    alpha = params["alpha"]
    beta = params["beta"]
    C = params["C"]
    q_min = params["q_min"]
    Q = params["Q"]
    n_theta = params["n_theta"]
    signed = params["signed"]

    # grids
    q_plot = np.linspace(q_min, Q, 300)
    theta_arr = np.linspace(0.001, np.pi - 0.001, 300)
    q_list = [0.5, 1.0, 2.0, 5.0]
    l_selected = [1, 2, 3, 4, 5]
    L_conv = 10

    fig, axes = plt.subplots(3, 1, figsize=(9,25))

    # ---- Panel 1: g(q, theta) = sigma * sin(theta) for selected q ----
    ax = axes[0]
    lam_fit = _fitted_lambda(evaluator, l_selected, q_plot, n_theta, signed)
    lam_theo = theory_lambda_values(q_plot, max(l_selected),
                                    alpha, beta, C=C)
    
    l_colors = my_colors[:len(l_selected)]
    for i, l in enumerate(l_selected):
        c = l_colors[i]
        #ax.plot(q_plot, lam_theo[:, l], '--', color=c, lw=1.3)
        ax.plot(q_plot, lam_fit[:, i], '-', color=c, lw=3,
                label=rf'$\ell={l}$')
    #ax.set_title(r'Eigenvalue curves $\lambda_l(q)$'
     #            '\n(dashed=theory, solid=fit)', fontsize=11)
    ax.set_xlabel(r'$|q|$', fontsize=30)
    ax.set_ylabel(r"$\lambda_{\ell}$", fontsize=30)
    ax.tick_params(axis='both', labelsize=30)
    ax.legend(fontsize=30, framealpha=0.6,frameon=True)
    ax.grid(True, alpha=0.3, which='both')

    # ---- Panel 2: eigenvalue curves lambda_l(q), l=1,2,5 ----
    ax = axes[1]
    for i, l in enumerate(l_selected):
        c = l_colors[i]
        #ax.plot(q_plot, lam_theo[:, l], '--', color=c, lw=1.3)
        ax.plot(q_plot, np.abs(lam_fit[:, i]-lam_theo[:, l])/np.maximum(lam_theo[:, l], 1e-30), '-', color=c, lw=3,
                label=rf'$\ell={l}$')
    #ax.set_title(r'Eigenvalue curves $\lambda_l(q)$'
     #            '\n(dashed=theory, solid=fit)', fontsize=11)
    ax.set_xlabel(r'$|q|$', fontsize=30)
    ax.set_ylabel(r"$\varepsilon_{\mathrm{rel},\lambda_{\ell}}$", fontsize=30)
    ax.tick_params(axis='both', labelsize=30)
    ax.legend(fontsize=30, framealpha=0.6,frameon=True)
    ax.grid(True, alpha=0.3, which='both')

    # ---- Panel 3: max relative eigenvalue error, l=1..10 ----
    #ax = axes[2]
    l_all = list(range(1, L_conv + 1))
    #lam_fit_all = _fitted_lambda(evaluator, l_all, q_plot, n_theta, signed)
    #lam_theo_all = theory_lambda_values(q_plot, L_conv, alpha, beta, C=C)
    #rel_err = np.abs(lam_fit_all - lam_theo_all[:, 1:L_conv + 1]) \
    #    / np.maximum(np.,abs(lam_theo_all[:, 1:L_conv + 1]), 1e-30)
    #max_rel = np.max(rel_err, axis=1)
    #ax.plot(q_plot, max_rel, '-', color='crimson', lw=3)
    #ax.set_yscale('log')
    #ax.set_title(r'Max relative error of $\lambda_l$, $l=1\ldots10$',
    #             fontsize=11)
    #ax.set_xlabel(r'$|q|$', fontsize=30)
    #ax.set_ylabel(r'$\max_l\varepsilon_{\mathrm{rel}}$', fontsize=30)
    #ax.tick_params(axis='both', labelsize=30)
    #ax.grid(True, alpha=0.3, which='both')

    # ---- Panel 4: high-l convergence E_l^infty ----
    ax = axes[2]
    n_quad = 300
    xi, wi = np.polynomial.legendre.leggauss(n_quad)
    q_quad = 0.5 * (Q - q_min) * (xi + 1.0) + q_min
    wq = 0.5 * (Q - q_min) * wi
    lam_conv = _fitted_lambda(evaluator, l_all, q_quad, n_theta, signed)
    q_sig = _fitted_q_sigma_total(evaluator, q_quad, n_theta)
    denom = np.sum(np.abs(q_sig) * wq)
    E_l = np.zeros(L_conv)
    for i in range(L_conv):
        numer = np.sum(np.abs(lam_conv[:, i] - q_sig) * wq)
        E_l[i] = numer / max(denom, 1e-30)
    ax.plot(np.arange(1, L_conv + 1), E_l, 'o-', color='darkblue',
            lw=3, ms=5)
    ax.set_yscale('log')
    #ax.set_title(r'High-$l$ convergence $E_l^\infty$'
    #             '\n'
    #             r'$\|\lambda_l-q\sigma_{\rm tot}\|_1\,/\,\|q\sigma_{\rm tot}\|_1$',
    #             fontsize=11)
    ax.set_xlabel(r'$\ell$', fontsize=30)
    ax.set_ylabel(r'$E_{\ell}^{\infty}$', fontsize=30)
    ax.tick_params(axis='both', labelsize=30)
    ax.set_xticks(np.arange(1, L_conv + 1))
    ax.grid(True, alpha=0.3, which='both')

    #fig.suptitle(
    #    f'($\\alpha$={alpha}, $\\beta$={beta})',
    #   fontsize=13, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path = save_dir / 'main_figure.pdf'
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  saved: {out_path}")
    return out_path


# ============================================================
# Supplement figure (2x3)
# ============================================================

def make_supplement_figure(evaluator: Level1TorchEvaluator, params: dict,
                           save_dir: Path):
    """Generate the 2x3 supplement figure."""
    #plt.style.use('seaborn-v0_8-whitegrid')
    alpha = params["alpha"]
    beta = params["beta"]
    C = params["C"]

    theta_arr = np.linspace(0.001, np.pi - 0.001, 300)
    q_list = [0.5, 1.0, 2.0, 5.0]
    palette = my_colors[:len(q_list)]

    fig, axes = plt.subplots(2, 3, figsize=(31, 16))

    for qv, color in zip(q_list, palette):
        b_fit, bt_fit, g_fit = _fitted_b_btheta_g(evaluator, qv, theta_arr)
        b_theo = _vss_true_b(qv, theta_arr, alpha, beta, C)
        bt_theo = _vss_true_b_theta(qv, theta_arr, alpha, beta, C)
        sigmasintheta_theo = -b_theo*bt_theo

        # row 1: values (theory dashed, fit solid)
        #axes[0, 0].plot(theta_arr, b_theo, '--', color=color, lw=3)
        axes[0, 0].plot(theta_arr, b_fit, '-', color=color, lw=3,
                        label=rf'$|q|='+f'{qv}$')
        axes[0, 0].set_ylabel(r'$b$', fontsize=30)
        #axes[0, 1].plot(theta_arr, bt_theo, '--', color=color, lw=3)
        axes[0, 1].plot(theta_arr, bt_fit, '-', color=color, lw=3,
                        label=rf'$|q|='+f'{qv}$')
        axes[0, 1].set_ylabel(r'$\partial b/\partial\theta$', fontsize=30)
        #axes[0, 2].plot(theta_arr, sigmasintheta_theo, '--', color=color, lw=3)
        axes[0, 2].plot(theta_arr, -b_fit*bt_fit, '-', color=color, lw=3,
                        label=rf'$|q|='+f'{qv}$')
        axes[0, 2].set_ylabel(r'$\sigma\sin\theta$', fontsize=30)

        # row 2: absolute errors (log scale)
        axes[1, 0].plot(theta_arr, np.abs(b_fit - b_theo), '-',
                        color=color, lw=3, label=rf'$|q|='+f'{qv}$')
        axes[1, 0].set_ylabel(r'$\varepsilon_{\mathrm{abs},b}$', fontsize=30)
        axes[1, 1].plot(theta_arr, np.abs(bt_fit - bt_theo), '-',
                        color=color, lw=3, label=rf'$|q|='+f'{qv}$')
        axes[1, 1].set_ylabel(r'$\varepsilon_{\mathrm{abs},\partial b/\partial\theta}$', fontsize=30)
        axes[1, 2].plot(theta_arr, np.abs(-b_fit*bt_fit - sigmasintheta_theo), '-',
                        color=color, lw=3, label=rf'$|q|='+f'{qv}$')
        axes[1, 2].set_ylabel(r'$\varepsilon_{\mathrm{abs},\sigma\sin\theta}$', fontsize=30)

    for j in range(3):
        #axes[0, j].set_title(val_titles[j] +
        #                    '\n(dashed=theory, solid=fit)', fontsize=11)
        axes[0, j].set_xlabel(r'$\theta$', fontsize=30)
        axes[0, j].tick_params(axis='both', labelsize=30)
        axes[0, j].legend(fontsize=30, ncol=2, framealpha=0.6,frameon=True)
        axes[0, j].grid(True, alpha=0.3, which='both')
        axes[1, j].set_yscale('log')
       # axes[1, j].set_title(err_titles[j], fontsize=11)
        axes[1, j].set_xlabel(r'$\theta$', fontsize=30)
        axes[1, j].tick_params(axis='both', labelsize=30)
        axes[1, j].legend(fontsize=30, ncol=2, framealpha=0.6,frameon=True)
        axes[1, j].grid(True, alpha=0.3, which='both')

    #fig.suptitle(
    #    f'Fit quality: b, $\\partial b/\\partial\\theta$, g  '
    #    f'($\\alpha$={alpha}, $\\beta$={beta}, $C$={C:.4g})',
    #    fontsize=13, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path = save_dir / 'supplement_figure.pdf'
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  saved: {out_path}")
    return out_path


# ============================================================
# CLI
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='plot_paper_figures',
        description='Generate publication figures from a fitted SpectraL1 model.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('folder',
                   help='experiment folder name or path '
                        '(e.g. 20260806_230010_SpectraL1eigen_NFgreen)')
    p.add_argument('--alpha', type=float, default=None,
                   help='override alpha_true (used when config.json is missing)')
    p.add_argument('--beta', type=float, default=None,
                   help='override beta_true (used when config.json is missing)')
    p.add_argument('--C', type=float, default=None,
                   help='override C amplitude constant (used when '
                        'config.json is missing)')
    p.add_argument('--device', default='cpu',
                   help='torch device for the evaluator')
    p.add_argument('--no-supplement', dest='supplement',
                   action='store_false',
                   help='skip generating the supplement figure')
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    folder = _resolve_folder(args.folder)
    print(f"Experiment folder: {folder}")

    config = _load_config(folder)
    if not config:
        print("  WARNING: config.json not found; using CLI args / defaults "
              "for physical parameters.")
    params = _get_params(config, args)
    print(f"  alpha={params['alpha']}, beta={params['beta']}, "
          f"C={params['C']:.6g}")
    print(f"  q_min={params['q_min']}, Q={params['Q']}, "
          f"n_theta={params['n_theta']}, signed={params['signed']}")

    stem = _find_coef_stem(folder)
    print(f"  Loading model from: {stem}")
    evaluator = Level1TorchEvaluator.from_file(stem, device=args.device)

    print("\nGenerating main figure (1x3)...")
    make_main_figure(evaluator, params, folder)

    if args.supplement:
        print("Generating supplement figure (2x3)...")
        make_supplement_figure(evaluator, params, folder)

    print("\nDone.")


if __name__ == '__main__':
    main()
