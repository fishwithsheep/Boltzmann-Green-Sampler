# -*- coding: utf-8 -*-
"""
Re-run the x-space forecast plot from ``NF_SpectraL1_green.forecast_nf`` using
a saved checkpoint, without re-training.

Given an experiment folder (e.g. ``30260806_225930_SpectraL1eigen_NFgreen``),
this script:

1.  Reads ``config.json`` and rebuilds the :class:`NFConfig`.
2.  Loads the SpectraL1 eigenvalue model referenced in the config.
3.  Creates the :class:`ConditionalMonotoneFourierNF` model and restores
    weights from ``Para/epoch_5000.pt``.
4.  Generates ``forecast_batch_size`` samples (same as training) and plots the
    x = tanh(y/2) histogram for q=1, dt=0.1, together with the SpectraL1
    Green target and the analytic reference.
5.  Saves the figure as PDF in the experiment folder.

Usage (run from project root on Linux)::

    python scripts/plot_nf_forecast_x.py 30260806_225930_SpectraL1eigen_NFgreen
    python scripts/plot_nf_forecast_x.py experiments/30260806_225930_SpectraL1eigen_NFgreen --epoch 5000
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

# Ensure the src directory is importable regardless of the CWD.
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import NF_SpectraL1_green as nf_mod
from NF_SpectraL1_green import (
    NFConfig,
    ConditionalMonotoneFourierNF,
    load_nf_config,
    set_seed,
    get_best_gpu,
    green_function_spectra_target,
    green_function_analytic_reference,
)
from spectra_l1 import load_eigenvalue_fn
plt.rcParams["text.usetex"] = True


# ============================================================
# Path resolution
# ============================================================

def _resolve_folder(folder_arg: str) -> Path:
    """Resolve an experiment folder from a CLI argument.

    Supports: absolute paths, paths relative to CWD, and bare folder names
    (interpreted as ``experiments/<name>`` relative to CWD).
    """
    p = Path(folder_arg)
    if p.is_absolute() and p.is_dir():
        return p

    if p.is_dir():
        return p.resolve()

    # Try experiments/<name> relative to CWD (typical Linux usage).
    candidate = Path("experiments") / folder_arg
    if candidate.is_dir():
        return candidate.resolve()

    # Try experiments/<name> relative to the project root.
    candidate = _SRC_DIR.parent / "experiments" / folder_arg
    if candidate.is_dir():
        return candidate.resolve()

    raise FileNotFoundError(
        f"Experiment folder not found: {folder_arg}\n"
        f"Tried: {p}, experiments/{folder_arg}, "
        f"{_SRC_DIR.parent / 'experiments' / folder_arg}"
    )


# ============================================================
# Device / evaluator setup
# ============================================================

def _setup_device(cfg: NFConfig):
    """Bind the module-level ``device`` used by all NF helpers."""
    if cfg.device and cfg.device != "auto":
        nf_mod.device = torch.device(cfg.device)
    else:
        nf_mod.device = torch.device(get_best_gpu())
    print(f"Device: {nf_mod.device}")


def _setup_evaluator(cfg: NFConfig):
    """Load the SpectraL1 eigenvalue model so target/reference curves work."""
    nf_mod._EIG_FN = load_eigenvalue_fn(
        cfg.spectra_params_path,
        device=str(nf_mod.device),
        n_theta=cfg.spectra_n_theta,
        dtype=torch.float32,
    )
    nf_mod._EVALUATOR = nf_mod._EIG_FN.evaluator
    print(f"Loaded SpectraL1 eigenvalue model from: {cfg.spectra_params_path}")


# ============================================================
# Forecast sampling (mirrors forecast_nf, x-space only)
# ============================================================

@torch.no_grad()
def _sample_forecast(
    model: ConditionalMonotoneFourierNF,
    cfg: NFConfig,
    q_value: float,
    dt_value: float,
):
    """Generate NF forecast samples and return y on CPU."""
    device = nf_mod.device
    chunk_size = min(cfg.forecast_batch_size, cfg.forecast_chunk_size)

    # Same base distribution as training: z ~ N(base_mean, base_std^2).
    z_all = torch.randn(cfg.forecast_batch_size, 1, device=device) * cfg.base_std + cfg.base_mean

    y_chunks = []
    for start in range(0, cfg.forecast_batch_size, chunk_size):
        stop = min(start + chunk_size, cfg.forecast_batch_size)
        z0 = z_all[start:stop]
        bs = stop - start
        temp = torch.ones(size=[bs, 1], device=device)
        cond = torch.cat([q_value * temp, dt_value * temp], dim=1)
        y = model.sample(z0, cond)
        y_chunks.append(y.detach().cpu())

    return torch.cat(y_chunks, dim=0)


def _plot_x_space(
    forecast_y_cpu: torch.Tensor,
    cfg: NFConfig,
    q_value: float,
    dt_value: float,
    output_path: str,
):
    """Plot the x = tanh(y/2) histogram with target and reference curves."""
    device = nf_mod.device

    # x-space grid
    nu_x = torch.linspace(-1, 1, cfg.grid_num + 1)
    forecast_x_cpu = torch.tanh(forecast_y_cpu / 2.0)

    # Histogram of NF samples (density=True so the bar heights sum to 1/Δx).
    nu_x_np = nu_x.numpy()
    x_centers = (nu_x_np[:-1] + nu_x_np[1:]) / 2

    # Target: Green function from fitted SpectraL1 eigenvalues.
    temp_x = torch.ones(size=[cfg.grid_num, 1], device=device)
    x_mid = ((nu_x[:-1] + nu_x[1:]).to(device).reshape(-1, 1)) / 2.0

    target_x = green_function_spectra_target(
        cfg.green_lmax,
        dt_value * temp_x,
        x_mid,
        q_value * temp_x,
    ).cpu().flatten()

    # Analytic reference (only plotted, not used as training target).
    reference_x = None
    if cfg.plot_analytic_reference:
        reference_x = green_function_analytic_reference(
            cfg.green_lmax,
            dt_value * temp_x,
            x_mid,
            q_value * temp_x,
            cfg,
        ).cpu().flatten()

    # ---- figure ----
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        forecast_x_cpu.flatten().numpy(),
        bins=nu_x_np,
        label=r"$NF$ $samples$",
        range=(-1, 1),
        density=True,
        #edgecolor="black",
        #histtype="step",
        alpha=0.9,
    )
    ax.plot(
        x_centers,
        target_x.numpy(),
        label=r"$G_{L_{\max}}^{\mathrm{c}}$ $target$",
        #marker="x",
        linewidth=4,
        #markersize=4.7,
    )
    if reference_x is not None:
        ax.plot(
            x_centers,
            reference_x.numpy(),
            label=r"$\widehat{G}^{\mathrm{c}}$ $reference$",
            #marker="o",
            linestyle="--",
            linewidth=3,
            #markersize=5.0,
            color='black'
        )

    ax.legend(fontsize=30, frameon=True)
    ax.set_xlabel(r"$\mu$", fontsize=30)
    ax.set_ylabel(r"$Probability$ $density$", fontsize=30)
    ax.tick_params(axis="both", which="major", labelsize=30)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    fig.savefig(output_path, format="pdf")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ============================================================
# Main
# ============================================================

def build_parser():
    parser = argparse.ArgumentParser(
        description="Plot NF x-space forecast histogram from a saved checkpoint.",
    )
    parser.add_argument(
        "folder",
        help="Experiment folder name or path (e.g. 30260806_225930_SpectraL1eigen_NFgreen)",
    )
    parser.add_argument(
        "--epoch", type=int, default=5000,
        help="Checkpoint epoch to load (default: 5000)",
    )
    parser.add_argument(
        "--q", type=float, default=1.0,
        help="q value for forecast (default: 1.0)",
    )
    parser.add_argument(
        "--dt", type=float, default=0.1,
        help="DT value for forecast (default: 0.1)",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Compute device override (e.g. cpu, cuda:0). Default: from config.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output PDF path. Default: <folder>/forecast_x_q{q}_dt{dt}_epoch{epoch}.pdf",
    )
    return parser


def main():
    args = build_parser().parse_args()

    folder = _resolve_folder(args.folder)
    config_path = folder / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in: {folder}")

    # ---- load config ----
    cfg = load_nf_config(str(config_path))
    if args.device is not None:
        cfg.device = args.device
    print(f"Experiment folder: {folder}")
    print(f"alpha_true={cfg.alpha_true}, beta_true={cfg.beta_true}, C={cfg.C}")

    # ---- seed / device / evaluator ----
    set_seed(cfg.seed)
    _setup_device(cfg)
    _setup_evaluator(cfg)

    # ---- model ----
    model = ConditionalMonotoneFourierNF(cfg).to(nf_mod.device)

    ckpt_path = folder / "Para" / f"epoch_{args.epoch}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    state_dict = torch.load(str(ckpt_path), map_location=nf_mod.device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded checkpoint: {ckpt_path}")

    # ---- forecast ----
    forecast_y_cpu = _sample_forecast(model, cfg, args.q, args.dt)

    # ---- plot ----
    if args.output is not None:
        output_path = args.output
    else:
        output_path = str(
            folder / f"forecast_x_q{args.q}_dt{args.dt}_epoch{args.epoch}.pdf"
        )
    _plot_x_space(forecast_y_cpu, cfg, args.q, args.dt, output_path)


if __name__ == "__main__":
    main()
