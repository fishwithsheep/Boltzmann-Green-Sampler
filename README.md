# Boltzmann Green Sampler

A particle method for the Boltzmann equation using amortized Green-function sampling.

## Run from the repository root

Use an environment with NumPy, SciPy, Matplotlib and PyTorch. Install a PyTorch build that matches your CPU or CUDA environment. The case directories contain their model checkpoints, fitted coefficients, and configuration files. Generate large initial particle arrays using the corresponding sampling script in each case directory before running a solver.

- Fit scattering spectra and train the conditional flow: `python src/SpectraL1eigen_NFgreen.py --help`
- Run the BKW case: `python data/3dBKW_solution/main_NF_BKW.py --help`
- Run the Riemann case: `python data/1d3v_nohomogeneous_Riemanm_problem_Maxwell/main_NF_Riemann.py --help`

## Code and experiment data

Keep generated particle arrays, training runs, reference calculations, and solver outputs in their case directories on the machine that ran them. Git tracks the code, configurations, published plots, and the checkpoints and coefficient files used as case inputs. Historical generated results originally tracked in Git can be recovered from commit `e1c28c1`.

Use GitHub as the canonical origin. For a server change, commit on that server, transfer the commit to the local computer, and push from the local computer. Fetch the published revision locally before forwarding it to the other server. Compare commit IDs after each transfer.
