# -*- coding: utf-8 -*-
"""
DSMC reference solution for the 1d3v Riemann problem (Maxwell molecules).

Runs the same Solver1D3V as main_NF_Riemann.py with method=DSMC at high
resolution (default N=10000000, dt=0.001) and saves, every 0.01 time units:
  - the three macroscopic profiles (density / mean velocity / temperature
    vs x, one line-plot data file per output time),
  - the (x, v_x) phase-space density heat map (T={t}_phase_space.png +
    400x400 grid data T={t}_f_xvx.npy), and
  - the full f(x, v) on the 4D KDE grid, 20 x-slices x 30^3 velocity points
    (T={t}_f_4d.npy), used by main_NF_Riemann.py for abs/rel L2 and
    relative entropy error metrics,
into

    reference(T={T}_dt={dt}_N={N}_nx={n_x}_Kn={Kn}_bc={bc})/{data,figure}

main_NF_Riemann.py automatically picks the newest reference(...) folder with
matching n_x / Kn / bc and overlays these profiles onto its own plots.

Run from project root:
    python data/1d3v_nohomogeneous_Riemanm_problem_Maxwell/DSMC_reference.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from main_NF_Riemann import DEVICE, Solver1D3V, save_summary  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description="1d3v Riemann problem DSMC reference run (Maxwell molecules)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--T", type=float, default=0.25, help="total time")
    parser.add_argument("--dt", type=float, default=0.001, help="time step")
    parser.add_argument("--N", type=int, default=10000000, help="number of particles")
    parser.add_argument("--L_x", type=float, default=1.0, help="spatial domain length")
    parser.add_argument("--n_x", type=int, default=100, help="spatial cells")
    parser.add_argument("--Knudsen", type=float, default=1, help="Knudsen number")
    parser.add_argument("--bc", choices=["periodic", "reflect"], default="periodic",
                        help="boundary condition: periodic wrap or specular wall")
    parser.add_argument("--save-every", type=float, default=0.01,
                        help="save macroscopic profiles every N time units")
    args = parser.parse_args()

    # --- Initial data (same file as main_NF_Riemann.py) ---
    init_file = SCRIPT_DIR / "10000000_points_1d3v_nohomogeneous_Riemann_problem.npy"
    points = np.load(init_file)[:args.N]
    N = points.shape[0]
    print(f"Loaded {N} particles | method=DSMC (reference) | device={DEVICE}")

    # Riemann (Sod-like) total mass: rho=1 on [0, L_x/2), rho=0.125 on [L_x/2, L_x]
    per_particle_mass = (1.0 * args.L_x / 2 + 0.125 * args.L_x / 2) / N

    # --- Output directory (name must end with _nx=..._Kn=..._bc=... so that
    # main_NF_Riemann.find_reference_dir can match it) ---
    save_dir = (SCRIPT_DIR
                / f"reference(T={args.T}_dt={args.dt}_N={N}"
                  f"_nx={args.n_x}_Kn={args.Knudsen}_bc={args.bc})")
    (save_dir / "data").mkdir(parents=True, exist_ok=True)
    (save_dir / "figure").mkdir(parents=True, exist_ok=True)
    print(f"Reference results -> {save_dir}")

    # --- Solve (pure DSMC, no NF model needed) ---
    solver = Solver1D3V(T=args.T, L_x=args.L_x, n_x=args.n_x, Knudsen=args.Knudsen,
                        per_particle_mass=per_particle_mass, bc=args.bc)
    print(f"Boundary condition: {args.bc}")
    V_final, X_final, history, elapsed = solver.solve(
        dt=args.dt, points=points, per_particle_mass=per_particle_mass,
        save_dir=save_dir, method="DSMC",
        record_every=args.save_every, plot_every=args.save_every,
        save_f_4d=True,
    )

    # --- Save summary ---
    save_summary(history, args.T, save_dir)
    np.save(save_dir / "data" / "total_time.npy", elapsed)
    print(f"\nDone. Total step time = {elapsed:.2f}s")


if __name__ == "__main__":
    main()
