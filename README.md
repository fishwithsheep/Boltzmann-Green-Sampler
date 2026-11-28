# Boltzmann Green Sampler

A particle method for the Boltzmann equation that uses amortized Green-function sampling for binary collisions.

[Architecture](docs/figures/network_construction.png) · [Reproduction guide](docs/reproduce.md) · [License](LICENSE)

## Quick start

Install the scientific Python dependencies in your environment. Select a PyTorch build appropriate for your CPU or CUDA installation.

```sh
python -m pip install -r requirements.txt
python scripts/train.py --help
python examples/bkw/run.py --help
```

The examples use case-specific initial-particle arrays. On a fresh checkout, run the case's `sample_initial.py` to generate them or supply the corresponding existing array at the data path in the [reproduction guide](docs/reproduce.md).

| Example | Solver | Published figures |
| --- | --- | --- |
| BKW and Maxwell molecules | [examples/bkw](examples/bkw/) | [BKW](docs/figures/bkw/) |
| Argon and anisotropic VSS | [examples/argon](examples/argon/) | [Argon](docs/figures/argon/) |
| Maxwell molecules with discontinuous initial data | [examples/maxwell_discontinuous](examples/maxwell_discontinuous/) | [Discontinuous Maxwell](docs/figures/maxwell_discontinuous/) |
| Spatial Riemann problem | [examples/riemann](examples/riemann/) | [Riemann](docs/figures/riemann/) |

## Repository map

- [src/](src/) contains scattering-spectrum reconstruction, the normalizing flow, and angular sampling.
- [examples/](examples/) contains the four paper cases. Each case ships its configuration and inference assets in its assets directory.
- [scripts/](scripts/) contains training, diagnostics, and figure-generation entry points.
- [docs/](docs/) contains the reproduction guide and published figures.
- [legacy/landau/](legacy/landau/) contains earlier Landau and spherical-Brownian-motion experiments.
