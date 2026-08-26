"""
SpectraL1eigen_NFgreen -- end-to-end pipeline:

    sample (VSS ground truth) -> SpectraL1 eigenvalue fit -> NF green function.

One main program that chains three modules end to end:

    1. ``sample``            : generate VSS ground-truth training arrays.
    2. ``spectra_l1``        : fit the LEVEL 1 kernel, evaluate the eigenvalues
                               ``lambda_l(q)`` and the Green function ``G(q, mu)``,
                               and save the learned coefficients.
    3. ``NF_SpectraL1_green``: train the conditional normalizing-flow that learns
                               the Green function, using the freshly fitted
                               coefficients.

Every run creates ONE timestamped folder
``experiments/<ts>_SpectraL1eigen_NFgreen/`` and writes ALL outputs into it:

    * ``<opt-name>_coefficients.npz`` : learned coefficients a / d0 / D
                                        (the NF payload),
    * ``<opt-name>_fit_config.json``  : dimensions, spline knots, B_mean and the
                                        fitting-stage hyperparameters,
    * ``<opt-name>_result.png`` / ``_eigen.png`` : fit-quality and eigenvalue
                                        figures,
    * ``log.txt``                     : full run log (pipeline + fit + NF),
    * ``config.json``                 : the single source of truth for the run --
                                        ``pipeline`` / ``fit`` / ``nf`` sections
                                        written up front, then read back by every
                                        stage (and reusable for later NF inference
                                        via ``NF_SpectraL1_green.load_nf_config``),
    * ``Para/`` ``Data/`` ``Forecast/``       : NF checkpoints, losses, forecasts
                                        and diagnostics (when stage 3 runs).

Evaluation results (eigenvalues / Green function) are printed and plotted but
not persisted separately -- the model itself (the ``.npz``) is the only saved
fit artifact, and is consumed directly by the NF stage.

Usage
-----
Run from the ``src`` directory:

    python  src/SpectraL1eigen_NFgreen.py                 # full pipeline, all defaults
    python  src/SpectraL1eigen_NFgreen.py --no-nf         # stop after the fit (inspect fit only)
    python  src/SpectraL1eigen_NFgreen.py --opt-name myrun
    python  src/SpectraL1eigen_NFgreen.py --no-plot
    python  src/SpectraL1eigen_NFgreen.py --out-dir <path>
    python  src/SpectraL1eigen_NFgreen.py --help          # list every parameter

Common knobs (see :func:`build_parser` for the full list, all with sensible
defaults):

    * pipeline       : --no-nf, --out-dir
    * problem/grid   : --Q, --q-min            (shared by the fit AND the NF
                                                condition range, single source)
    * data (VSS)     : --alpha-true, --beta-true, --C, --n-angle, --n-sigma,
                       --seed, --angle-noise, --sigma-noise, --q-noise
    * model capacity : --K, --n-scale-basis, --n-shape-basis, --n-quad-u,
                       --n-quad-theta, --theta-sigma-eps, --scale-ridge
    * regularization : --alpha-sigma-ridge, --sigma-ridge-mode,
                       --sigma-ridge-measure, --alpha-q, ...
    * optimizer      : --n-iter-base, --n-iter-corr, --ftol, --no-fit-base
    * evaluation     : --l-max, --q-eval, --n-theta-eval, --signed,
                       --green-lmax, --green-dt, --green-n-mu, --device
    * NF training    : --nf-epochs, --nf-train-batch-size, --nf-test-batch-size,
                       --nf-forecast-batch-size, --nf-lr-start, ...

Configuration
-------------
``main`` builds the run's ``config.json`` FIRST (``pipeline`` / ``fit`` / ``nf``
sections), then every stage reconstructs its own config by reading that file --
so the JSON is the single source of truth. The ``nf`` section stores
``spectra_params_path`` as a bare filename resolved relative to the config's
folder, which keeps the run portable: hand the trained model plus this
``config.json`` to a later inference step and
``NF_SpectraL1_green.load_nf_config`` rebuilds the exact NFConfig with no code
changes. A ``--no-nf`` run omits the ``nf`` section entirely.

Devices
-------
A SINGLE ``--device`` knob controls the whole run:

    * ``auto`` (default): the SpectraL1 fit / evaluation runs on CPU (it is a
      numpy / scipy solver anyway), while the NF stage picks the best GPU via
      ``get_best_gpu()`` (falling back to CPU). This mirrors the natural cost of
      each stage under one setting.
    * an explicit value (e.g. ``cpu``, ``cuda:0``): BOTH stages use exactly that
      device.

The chosen device is recorded in ``config.json`` (``pipeline.device`` and, when
the NF stage runs, ``nf.device``), so a run stays reproducible and portable.

Design
------
The LEVEL 1 regression itself (``CollisionKernelMethod2Level1``) is solved with
SciPy L-BFGS-B on numpy arrays, so the *optimized parameters are produced in
numpy* and stored as an ``.npz`` archive.  The stored parameters fully describe
the model

    b(q, theta) = b0(q) * h(q, theta),
    b0(q)       = exp( Bspline_scale(u(q)) @ a ),
    h(q, theta) = (1 - x) + X(theta) @ d0
                  + sum_{m,r} D[m,r] Z_m(u(q)) chi_r(theta),

with x = theta/pi, chi_r(theta) = x(1-x) P_{r-1}(2x-1),
Z_m(u) = Bspline_shape_m(u) - B_mean[m], and u(q) the normalized log-q.

The tensor evaluator ``Level1TorchEvaluator`` reconstructs b0, h, h_theta and
the eigenvalues entirely with torch tensors (autograd-friendly wrt q and
theta), reusing exactly the same math as the numpy solver so the results match.
The NF stage loads this evaluator once via ``load_eigenvalue_fn(...)`` and calls
the returned closure many times (do NOT re-fit per step).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np

import sample
import spectra_l1
from spectra_l1 import Level1Hyperparams


# ============================================================
# Central configuration (single source of truth)
# ============================================================

@dataclass
class PipelineConfig:
    """All user-tunable pipeline parameters live here."""

    # --- pipeline control ---
    run_nf: bool = True          # False => stop after fitting (inspect fit only)

    # --- VSS ground truth ---
    alpha_true: float = 1.0
    beta_true: float = 2.0
    C: float = 1.0 / (4.0 * np.pi)

    # --- sampling (VSS ground truth + noise) ---
    n_angle: int = 100_000
    n_sigma: int = 100_000
    seed: int = 10
    angle_noise: float = 0.01
    sigma_noise: float = 0.02
    q_noise: float = 0.01

    # --- fit range (SHARED: NF q-range is derived from these) ---
    Q: float = 10.0
    q_min: float = 0.05

    # --- fit-quality evaluation / diagnostics ---
    l_max: int = 5
    q_eval: Sequence[float] = field(
        default_factory=lambda: [0.05, 0.1, 0.2, 1.0, 2.0, 5.0, 10.0]
    )
    n_theta_eval: int = 600
    signed: bool = False
    green_lmax: int = 10
    green_dt: float = 0.1
    green_n_mu: int = 201
    plot: bool = True

    # --- misc ---
    # Single device knob for the whole run:
    #   "auto" -> fit on CPU (numpy solver), NF on best GPU (get_best_gpu());
    #   explicit value (e.g. "cpu", "cuda:0") -> BOTH stages use it.
    device: str = "auto"
    opt_name: str = "SpectraL1"  # coefficient file stem: <opt_name>_coefficients.npz

    # --- optional NF hyperparameter overrides (only non-None entries are applied) ---
    nf_overrides: dict = field(default_factory=dict)


# ============================================================
# Logging
# ============================================================

class _Tee:
    """Duplicate stdout to a log file."""

    def __init__(self, filepath):
        self.file = open(filepath, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


# ============================================================
# CLI
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    The arguments are a superset of :func:`spectra_l1.build_parser`: the data /
    model / regularization / optimizer / evaluation groups are identical, and two
    extra groups are added -- *pipeline control* and *NF training overrides*.
    """
    p = argparse.ArgumentParser(
        prog="SpectraL1eigen_NFgreen",
        description="Pipeline: sample -> SpectraL1 eigenvalue fit -> NF green function.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- pipeline control ---
    g = p.add_argument_group('pipeline control')
    g.add_argument('--no-nf', dest='run_nf', action='store_false',
                   help='stop after the SpectraL1 fit (inspect fit quality only)')
    g.add_argument('--out-dir', default=None,
                   help='output directory (default: experiments/<ts>_SpectraL1eigen_NFgreen)')

    # --- problem / grid (shared by fit AND NF condition range) ---
    g = p.add_argument_group('problem / grid')
    g.add_argument('--Q', type=float, default=10.0)
    g.add_argument('--q-min', type=float, default=0.05)

    # --- model capacity ---
    g = p.add_argument_group('model capacity')
    g.add_argument('--K', type=int, default=4)
    g.add_argument('--n-scale-basis', type=int, default=10)
    g.add_argument('--n-shape-basis', type=int, default=5)
    g.add_argument('--n-quad-u', type=int, default=80)
    g.add_argument('--n-quad-theta', type=int, default=220)
    g.add_argument('--theta-sigma-eps', type=float, default=0.01)
    g.add_argument('--scale-ridge', type=float, default=1e-10)

    # --- regularization ---
    g = p.add_argument_group('regularization')
    g.add_argument('--alpha-smooth', type=float, default=0.0)
    g.add_argument('--alpha-smooth2', type=float, default=0.0)
    g.add_argument('--alpha-sigma-ridge', type=float, default=1e-2)
    g.add_argument('--sigma-ridge-mode', choices=['raw', 'normalized'], default='normalized')
    g.add_argument('--sigma-ridge-q-measure', choices=['uniform_q', 'log_q'], default='uniform_q')
    g.add_argument('--sigma-ridge-measure', choices=['eta', 'theta'], default='eta')
    g.add_argument('--delta-pos', type=float, default=0.0)
    g.add_argument('--gamma-mono', type=float, default=0.0)
    g.add_argument('--eta-valid', type=float, default=0.0)
    g.add_argument('--alpha-q', type=float, default=5.0)
    g.add_argument('--alpha-amp', type=float, default=0.0)

    # --- optimizer ---
    g = p.add_argument_group('optimizer')
    g.add_argument('--n-iter-base', type=int, default=1000)
    g.add_argument('--n-iter-corr', type=int, default=2000)
    g.add_argument('--log-every', type=int, default=100)
    g.add_argument('--grad-clip', type=float, default=None)
    g.add_argument('--ftol', type=float, default=1e-12)
    g.add_argument('--no-fit-base', dest='fit_base', action='store_false')

    # --- data generation (VSS ground truth + noise) ---
    g = p.add_argument_group('data generation')
    g.add_argument('--alpha-true', type=float, default=1.0)
    g.add_argument('--beta-true', type=float, default=2.0)
    g.add_argument('--C', type=float, default=1.0 / (4.0 * np.pi),
                   help='VSS amplitude constant (default 1/(4 pi); '
                        'sigma_total = 4 pi C q^{alpha-1})')
    g.add_argument('--n-angle', type=int, default=100000)
    g.add_argument('--n-sigma', type=int, default=100000)
    g.add_argument('--seed', type=int, default=10)
    g.add_argument('--angle-noise', type=float, default=0.01,
                   help='additive Gaussian noise on theta')
    g.add_argument('--sigma-noise', type=float, default=0.02,
                   help='multiplicative Gaussian noise on sigma_total')
    g.add_argument('--q-noise', type=float, default=0.01,
                   help='multiplicative errors-in-variables noise on q labels')

    # --- evaluation / output ---
    g = p.add_argument_group('evaluation / output')
    g.add_argument('--opt-name', default='SpectraL1',
                   help='optimization name used in the coefficient file stem')
    g.add_argument('--l-max', type=int, default=5, help='evaluate lambda_l for l=0..l-max')
    g.add_argument('--q-eval', type=float, nargs='+',
                   default=[0.05, 0.1, 0.2, 1.0, 2.0, 5.0, 10.0])
    g.add_argument('--n-theta-eval', type=int, default=600)
    g.add_argument('--signed', action='store_true',
                   help='use signed weight max(-h*h_theta,0) instead of abs')
    g.add_argument('--green-lmax', type=int, default=10,
                   help='highest Legendre order in the Green-function expansion')
    g.add_argument('--green-dt', type=float, default=0.1, help='Green-function time step Delta_t')
    g.add_argument('--green-n-mu', type=int, default=201,
                   help='number of mu=cos(angle) points in [-1, 1] for the Green function')
    g.add_argument('--device', dest='device', default='auto',
                   help="single device for the whole run: 'auto' (default) runs "
                        "the fit on CPU and the NF on the best GPU; an explicit "
                        "value (e.g. 'cpu', 'cuda:0') is used by BOTH stages")
    g.add_argument('--no-plot', dest='plot', action='store_false',
                   help='skip generating the result / eigen figures')

    # --- NF training (optional overrides; default None => use NFConfig defaults) ---
    g = p.add_argument_group('NF training overrides')
    g.add_argument('--nf-epochs', type=int, default=None)
    g.add_argument('--nf-train-batch-size', type=int, default=None)
    g.add_argument('--nf-test-batch-size', type=int, default=None,
                   help='must be >= 2500 (internal chunk size)')
    g.add_argument('--nf-forecast-batch-size', type=int, default=None)
    g.add_argument('--nf-lr-start', type=float, default=None)
    g.add_argument('--nf-lr-min', type=float, default=None)
    g.add_argument('--nf-lr-schedule', choices=['warmup_cosine', 'legacy', 'constant'], default=None)
    g.add_argument('--nf-lr-warmup-epochs', type=int, default=None)
    g.add_argument('--nf-lr-hold-epochs', type=int, default=None)
    g.add_argument('--nf-test-interval', type=int, default=None)
    g.add_argument('--nf-forecast-interval', type=int, default=None)
    g.add_argument('--nf-checkpoint-interval', type=int, default=None)
    return p


def _cfg_from_args(args) -> tuple[PipelineConfig, Level1Hyperparams]:
    """Build the pipeline config and the fit hyperparameters from parsed args."""
    cfg = PipelineConfig(
        run_nf=args.run_nf,
        alpha_true=args.alpha_true,
        beta_true=args.beta_true,
        C=args.C,
        n_angle=args.n_angle,
        n_sigma=args.n_sigma,
        seed=args.seed,
        angle_noise=args.angle_noise,
        sigma_noise=args.sigma_noise,
        q_noise=args.q_noise,
        Q=args.Q,
        q_min=args.q_min,
        l_max=args.l_max,
        q_eval=list(args.q_eval),
        n_theta_eval=args.n_theta_eval,
        signed=args.signed,
        green_lmax=args.green_lmax,
        green_dt=args.green_dt,
        green_n_mu=args.green_n_mu,
        plot=args.plot,
        device=args.device,
        opt_name=args.opt_name,
    )

    hp = Level1Hyperparams(
        Q=args.Q, q_min=args.q_min,
        K=args.K, n_scale_basis=args.n_scale_basis, n_shape_basis=args.n_shape_basis,
        n_quad_u=args.n_quad_u, n_quad_theta=args.n_quad_theta,
        theta_sigma_eps=args.theta_sigma_eps, scale_ridge=args.scale_ridge,
        alpha_smooth=args.alpha_smooth, alpha_smooth2=args.alpha_smooth2,
        alpha_sigma_ridge=args.alpha_sigma_ridge,
        sigma_ridge_mode=args.sigma_ridge_mode,
        sigma_ridge_q_measure=args.sigma_ridge_q_measure,
        sigma_ridge_measure=args.sigma_ridge_measure,
        delta_pos=args.delta_pos, gamma_mono=args.gamma_mono, eta_valid=args.eta_valid,
        alpha_q=args.alpha_q, alpha_amp=args.alpha_amp,
        n_iter_base=args.n_iter_base, n_iter_corr=args.n_iter_corr,
        log_every=args.log_every, grad_clip=args.grad_clip, ftol=args.ftol,
        fit_base=args.fit_base,
    )

    # Collect only the NF overrides the user actually passed (non-None).
    nf_overrides = {}
    for cli_name, cfg_name in (
        ('nf_epochs', 'epochs'),
        ('nf_train_batch_size', 'train_batch_size'),
        ('nf_test_batch_size', 'test_batch_size'),
        ('nf_forecast_batch_size', 'forecast_batch_size'),
        ('nf_lr_start', 'lr_start'),
        ('nf_lr_min', 'lr_min'),
        ('nf_lr_schedule', 'lr_schedule'),
        ('nf_lr_warmup_epochs', 'lr_warmup_epochs'),
        ('nf_lr_hold_epochs', 'lr_hold_epochs'),
        ('nf_test_interval', 'test_interval'),
        ('nf_forecast_interval', 'forecast_interval'),
        ('nf_checkpoint_interval', 'checkpoint_interval'),
    ):
        val = getattr(args, cli_name)
        if val is not None:
            nf_overrides[cfg_name] = val
    cfg.nf_overrides = nf_overrides

    return cfg, hp


# ============================================================
# Helpers
# ============================================================

def _make_run_dir() -> Path:
    """Create the unified timestamped run folder under ``experiments/``."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (Path(__file__).resolve().parent.parent
               / "experiments" / f"{timestamp}_SpectraL1eigen_NFgreen")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _resolve_fit_device(device: str) -> str:
    """Concrete torch device string for the fit / evaluation stage.

    ``auto`` -> ``cpu`` (the fit is a numpy / scipy solver; keeping its torch
    evaluator on CPU also avoids initialising CUDA on a ``--no-nf`` run). Any
    explicit value is passed through unchanged so both stages share it.
    """
    return "cpu" if device == "auto" else device


def _print_config(cfg: PipelineConfig, hp: Level1Hyperparams) -> None:
    print("=" * 60)
    print("Pipeline: sample -> SpectraL1 eigen fit -> NF green")
    print("=" * 60)
    print("\n[PipelineConfig]")
    for k, v in asdict(cfg).items():
        print(f"  {k} = {v}")
    print("\n[Level1Hyperparams]")
    for k, v in hp.to_dict().items():
        print(f"  {k} = {v}")


# ============================================================
# Pipeline stages
# ============================================================

def _write_config(cfg: PipelineConfig, hp: Level1Hyperparams, save_dir: Path) -> Path:
    """Write the unified ``config.json`` (single source of truth) up front.

    Layout::

        {"pipeline": {...}, "fit": {...}, "nf": {...}}   # nf only when run_nf

    The ``nf`` section is derived from ``NFConfig`` defaults + the shared fit
    range + ``nf_overrides``, with ``seed`` forwarded so NF training is
    reproducible too. ``spectra_params_path`` is stored as a bare filename that
    ``NF_SpectraL1_green.load_nf_config`` resolves relative to this file, so the
    run stays portable for later inference.
    """
    pipeline_dict = {k: v for k, v in asdict(cfg).items() if k != "nf_overrides"}
    payload = {"pipeline": pipeline_dict, "fit": hp.to_dict()}

    if cfg.run_nf:
        # Import the NF module only when the NF stage is requested.
        import NF_SpectraL1_green as nf

        nf_cfg = nf.NFConfig()
        # The NF q-range is derived from PipelineConfig.q_min / PipelineConfig.Q
        # when the unified config is loaded. It is intentionally not duplicated
        # in the saved nf section below.
        nf_cfg.spectra_n_theta = cfg.n_theta_eval
        nf_cfg.seed = cfg.seed
        nf_cfg.alpha_true = cfg.alpha_true
        nf_cfg.beta_true = cfg.beta_true
        nf_cfg.C = cfg.C
        # Single device knob: forward it so "auto" -> best GPU inside run_nf,
        # and an explicit value binds both stages to the same device.
        nf_cfg.device = cfg.device
        # Portable: bare filename resolved relative to config.json at load time.
        nf_cfg.spectra_params_path = f"{cfg.opt_name}_coefficients.npz"
        # Apply user overrides (epochs / batch sizes / lr / intervals).
        for k, v in cfg.nf_overrides.items():
            setattr(nf_cfg, k, v)

        # Do not store q_min/q_max twice. The pipeline section is the single
        # source of truth: pipeline.q_min and pipeline.Q define both the
        # SpectraL1 fit range and the NF condition range.
        nf_section = asdict(nf_cfg)
        nf_section.pop("q_min", None)
        nf_section.pop("q_max", None)
        payload["nf"] = nf_section

    config_path = save_dir / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return config_path


def _run_pipeline(config_path: Path, save_dir: Path) -> None:
    # Every stage reconstructs its config from the JUST-written config.json,
    # so that file is the single source of truth for the whole run.
    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cfg = PipelineConfig(**data["pipeline"])
    hp = Level1Hyperparams(**data["fit"])
    _print_config(cfg, hp)

    # ----- Stage 1: samples -----
    print("\n[Stage 1/3] Generating VSS samples (module: sample)...")
    samples = sample.sample(
        cfg.Q, cfg.q_min, cfg.alpha_true, cfg.beta_true,
        cfg.n_angle, cfg.n_sigma, seed=cfg.seed,
        angle_noise=cfg.angle_noise, sigma_noise=cfg.sigma_noise,
        q_noise=cfg.q_noise, C=cfg.C,
    )
    q_angle, theta, q_sigma, sigma_total = samples
    print(f"  angle samples: q in [{q_angle.min():.4f}, {q_angle.max():.4f}], "
          f"n={q_angle.size}")
    print(f"  sigma samples: q in [{q_sigma.min():.4f}, {q_sigma.max():.4f}], "
          f"n={q_sigma.size}")

    # ----- Stage 2: SpectraL1 eigenvalue fit -----
    print("\n[Stage 2/3] Fitting SpectraL1 eigenvalue model (module: spectra_l1)...")
    eval_opts = dict(
        l_max=cfg.l_max, q_eval=list(cfg.q_eval), n_theta_eval=cfg.n_theta_eval,
        signed=cfg.signed, green_lmax=cfg.green_lmax, green_dt=cfg.green_dt,
        green_n_mu=cfg.green_n_mu, plot=cfg.plot,
        alpha_true=cfg.alpha_true, beta_true=cfg.beta_true, C=cfg.C,
    )
    coef_path = spectra_l1.run_fit(
        hp, samples, save_dir, opt_name=cfg.opt_name,
        device=_resolve_fit_device(cfg.device), eval_opts=eval_opts,
    )
    print(f"  coefficients ready: {coef_path}")

    # ----- Stage 3: NF green function (optional) -----
    if not cfg.run_nf or "nf" not in data:
        print("\n[Stage 3/3] SKIPPED (--no-nf): fit-only inspection run.")
        return

    print("\n[Stage 3/3] Training NF green function (module: NF_SpectraL1_green)...")
    # Imported lazily so a fit-only run does not initialise the NF/GPU stack.
    import NF_SpectraL1_green as nf

    # Rebuild the NFConfig straight from config.json (the same loader inference
    # uses); this resolves spectra_params_path relative to the run folder.
    nf_cfg = nf.load_nf_config(config_path)
    nf.run_nf(nf_cfg, out_dir=str(save_dir))


def main():
    parser = build_parser()
    args = parser.parse_args()
    cfg, hp = _cfg_from_args(args)

    if args.out_dir is not None:
        save_dir = Path(args.out_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    else:
        save_dir = _make_run_dir()

    tee = _Tee(save_dir / "log.txt")
    sys.stdout = tee
    try:
        config_path = _write_config(cfg, hp, save_dir)
        _run_pipeline(config_path, save_dir)
    finally:
        sys.stdout = tee.stdout
        tee.close()
        print(f"Log saved: {save_dir / 'log.txt'}")
        print(f"Output directory: {save_dir}")


if __name__ == "__main__":
    main()
