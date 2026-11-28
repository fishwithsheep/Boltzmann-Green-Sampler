"""
Plot the maximum relative entropy (over 9 q×DT combinations) vs. epoch
for three SpectraL1eigen_NFgreen experiment runs, output to PDF.

Each ``relative_entropy_forecast.pt`` is a tensor of shape [3, 3, N_epoch]:
  dim 0 = 3 q values,  dim 1 = 3 DT values,  dim 2 = N_epoch forecast steps.
The "9 data" are the 3×3 = 9 (q, DT) combinations; for each epoch we take
the maximum across all 9, producing one 1-D curve per experiment.

Three experiment folders are compared:
  - 30260806_225930  (alpha=0.0,  beta=0.0)
  - 30260806_225933  (alpha=1.0,  beta=2.0)
  - 30260806_230010  (alpha=0.384, beta=1.3248)

Usage::

    python scripts/plot_relative_entropy.py
    python scripts/plot_relative_entropy.py --output my_plot.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
plt.rcParams["text.usetex"] = True

import torch

my_colors = [
    "#1f77b4",  # 蓝
    "#ff7f0e",  # 橙
    "#d62728",  # 红
    "#9467bd",  # 紫
    "#8c564b",  # 棕
    ]


# ============================================================
# Configuration
# ============================================================

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXPERIMENTS = [
    "20260806_225920_SpectraL1eigen_NFgreen",
    #"20260806_225933_SpectraL1eigen_NFgreen",
    "20260806_230010_SpectraL1eigen_NFgreen"
]

DATA_REL = "Data/relative_entropy_forecast.pt"


# ============================================================
# Helpers
# ============================================================

def _load_max_entropy(folder: Path) -> np.ndarray:
    """Load the forecast tensor and return max over the 9 (q, DT) combos.

    The tensor has shape [n_q, n_DT, n_epoch]; we flatten the first two
    dims and take the element-wise maximum along that axis.
    """
    pt_path = folder / DATA_REL
    if not pt_path.exists():
        raise FileNotFoundError(f"{pt_path} not found")
    t = torch.load(pt_path, weights_only=False)
    if not torch.is_tensor(t):
        raise TypeError(f"Expected a tensor, got {type(t)} in {pt_path}")
    # flatten [n_q, n_DT, n_epoch] -> [n_q*n_DT, n_epoch], then max axis 0
    flat = t.reshape(-1, t.shape[-1])          # (9, n_epoch)
    return flat.max(dim=0).values.numpy()      # (n_epoch,)


def _load_alpha_beta(folder: Path) -> tuple[float, float]:
    """Read alpha_true / beta_true from the folder's config.json."""
    cfg_path = folder / "config.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    p = cfg["pipeline"]
    return float(p["alpha_true"]), float(p["beta_true"])


# ============================================================
# Plot
# ============================================================

def make_plot(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))

    colors = my_colors

    for exp_name, color in zip(EXPERIMENTS, colors):
        folder = _PROJECT_ROOT / "experiments" / exp_name
        max_ent = _load_max_entropy(folder)
        alpha, beta = _load_alpha_beta(folder)
        n = len(max_ent)
        x = np.arange(n)*100
        label = rf"$\alpha={alpha}, \beta={beta}$"
        ax.plot(x, max_ent, "-", color=color, lw=3, label=label)

    ax.set_xlabel(r"$Epoch$", fontsize=30)
    ax.set_ylabel(r"$Relative$ $entropy$", fontsize=30)
    ax.set_yscale("log")
    ax.tick_params(axis="both", which="major", labelsize=30)
    ax.legend(fontsize=30, frameon=True)
    ax.grid(True, which='both', linestyle='--', linewidth=0.3, alpha=0.6, color='black')

    fig.tight_layout()
    fig.savefig(str(output), format="pdf")
    plt.close(fig)
    print(f"Saved: {output}")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Plot max relative entropy for three experiments (PDF).")
    default_out = _PROJECT_ROOT / "experiments" / "relative_entropy_max.pdf"
    parser.add_argument("--output", "-o", default=str(default_out),
                        help=f"output PDF path (default: {default_out})")
    args = parser.parse_args()
    make_plot(Path(args.output))


if __name__ == "__main__":
    main()
