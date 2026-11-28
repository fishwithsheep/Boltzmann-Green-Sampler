# Reproduce the published cases

Run the commands from the repository root. Each example has run.py and sample_initial.py. Riemann also provides reference.py for its reference simulation. The shipped checkpoints, coefficient files and matching JSON configurations live together in each example's assets directory.

```sh
python examples/argon/run.py --help
python examples/riemann/reference.py --help
python scripts/train.py --help
python scripts/plot_paper_figures.py --help
```

To generate particles for a case with no existing initial array, run `python examples/<case>/sample_initial.py`. Generation writes to the paths below. The BKW generator uses its original Metropolis–Hastings procedure.

| Case | Initial particle array under data/ |
| --- | --- |
| bkw | 3dBKW_solution/10000000_points_3d-Maxwell.npy |
| argon | 3d_homogeneous_velocity_space_Ar/10000000_points_3d_homogeneous_velocity_space.npy |
| maxwell_discontinuous | 3d_homogeneous_velocity_space_no_C0_initial/12000000_points_3d_homogeneous_velocity_space_no_C0_initial.npy |
| riemann | 1d3v_nohomogeneous_Riemanm_problem_Maxwell/10000000_points_1d3v_nohomogeneous_Riemann_problem.npy |

Local solver output and optional reference data stay below those case data directories. Training output stays in `experiments/`. These paths also let updated checkouts reuse existing runs. To make fresh plots after reproducing the runs, use `scripts/plot_cases.py` and `scripts/plot_riemann.py`. A plot of an archived training run can be generated with `scripts/plot_paper_figures.py`, passing the run folder. Published snapshots are available under `figures/`. Historical generated outputs previously tracked in Git are available at commit `e1c28c1`.

## Update the three checkouts

Use GitHub as the canonical origin. Commit server changes on the source server, transfer the commit to the local computer, and push from the local computer. Fetch and verify the published commit locally before forwarding it to the second server. Compare commit IDs after each transfer. Keep large run artifacts on their respective machines.
