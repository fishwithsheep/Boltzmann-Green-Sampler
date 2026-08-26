# -*- coding: utf-8 -*-
"""
Sample the target (Green-function) distribution from a trained conditional NF.

This module is inference-only: given a trained
:class:`~NF_SpectraL1_green.ConditionalMonotoneFourierNF` checkpoint (a plain
``state_dict`` saved by ``NF_SpectraL1_green.run_nf`` as ``Para/epoch_*.pt``),
it draws latent samples from the NF base distribution ``z ~ N(base_mean,
base_std^2)`` and pushes them forward through the flow to produce samples of the
learned target distribution for a given condition ``(q, DT)``:

    z ~ N(base_mean, base_std^2)          # NF default base / initial distribution
    y = f_NF(z | q, DT)                    # strictly monotone 1D flow
    x = tanh(y / 2)                        # physical (Green-function) sample

No ODE solve, no eigenvalue evaluator and no SpectraL1 coefficients are needed
for pure sampling -- those are only used when *training* the flow or evaluating
its target density. The network architecture matches the trained checkpoint
because the model is rebuilt from the exact :class:`NF_SpectraL1_green.NFConfig`
defaults (the same defaults consumed by ``SpectraL1eigen_NFgreen.py``); the
condition-normalization buffers are restored from the ``state_dict`` on load.

Design notes
------------
* All data lives on **torch tensors**. The compute device is inferred from the
  input ``q`` tensor (``q.device``), and everything -- model, base samples,
  conditions, output -- is placed on that same device for global consistency.
* ``q`` must be a ``torch.Tensor`` (1-D or column vector); each element is a
  per-sample condition value. ``DT`` may be a scalar float (broadcast) or a
  ``torch.Tensor`` of matching length.
* The checkpoint path has **no default**. Passing an empty path raises, and the
  optional :func:`build_parser` CLI marks it ``required`` so a missing value
  aborts with a clear "argument is required" message.
* Reproducibility uses :func:`seeding.set_global_seed`.
* There is intentionally **no** ``main`` / ``__main__`` block: the module is a
  library whose entry point is the sample-generating function
  :func:`generate_samples` (or :func:`sample_from_model` when reusing a loaded
  model across many calls).

Typical use
-----------
    import torch
    from nf_generate_samples import generate_samples

    q = torch.linspace(0.1, 5.0, 200000, device="cuda:0")
    x = generate_samples("path/to/epoch_5000.pt", q=q, DT=0.1)
    # x is a 1-D tensor on cuda:0

    # Reuse a loaded model for many queries (avoids reloading):
    from nf_generate_samples import load_nf_model, sample_from_model
    model, cfg = load_nf_model("path/to/epoch_5000.pt")
    q1 = torch.full((100000,), 0.5, device="cuda:0")
    x1 = sample_from_model(model, cfg, q=q1, DT=0.1)
    q2 = torch.full((100000,), 2.0, device="cuda:0")
    x2 = sample_from_model(model, cfg, q=q2, DT=1.0, seed=42)
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence, Union

import torch

# Make the sibling ``src`` modules importable regardless of the caller's CWD.
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from NF_SpectraL1_green import (  # noqa: E402
    NFConfig,
    ConditionalMonotoneFourierNF,
    get_best_gpu,
    load_nf_config,
)
from seeding import set_global_seed  # noqa: E402


# ============================================================
# Config resolution
# ============================================================

def resolve_config(config: Union[None, str, NFConfig] = None) -> NFConfig:
    """Turn the ``config`` argument into a concrete :class:`NFConfig`.

    * ``None``            -> the NF default config (``NFConfig()``), i.e. the same
      defaults ``SpectraL1eigen_NFgreen.py`` builds the NF stage from.
    * an :class:`NFConfig` -> used as-is.
    * a path to a pipeline ``config.json`` -> rebuilt via
      :func:`NF_SpectraL1_green.load_nf_config` (restores the exact structural
      hyperparameters and condition ranges of the trained run).
    """
    if config is None:
        return NFConfig()
    if isinstance(config, NFConfig):
        return config
    if isinstance(config, str):
        return load_nf_config(config)
    raise TypeError(
        f"config must be None, a path str, or an NFConfig instance, got {type(config)!r}"
    )


# ============================================================
# Model loading
# ============================================================

def _extract_state_dict(obj):
    """Return a raw ``state_dict`` from a loaded checkpoint object.

    ``run_nf`` saves a plain ``model.state_dict()``, but this also accepts the
    common wrappers ``{"state_dict": ...}`` / ``{"model_state_dict": ...}``.
    """
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            inner = obj.get(key)
            if isinstance(inner, dict):
                return inner
    return obj


def load_nf_model(
    ckpt_path: str,
    config: Union[None, str, NFConfig] = None,
    device: Optional[Union[str, torch.device]] = None,
    strict: bool = True,
):
    """Load a trained conditional NF from a checkpoint ``.pt`` file.

    Parameters
    ----------
    ckpt_path : path to the saved ``state_dict`` (``Para/epoch_*.pt``). This has
        **no default**; an empty/missing value raises.
    config : see :func:`resolve_config`. Defaults to the NF default config.
    device : device to load the model onto. If ``None``, loads to CPU first
        (the model will be moved to ``q.device`` automatically in
        :func:`sample_from_model`). Pass a device if you know the target device
        upfront and want to avoid a later ``.to()`` call.
    strict : forwarded to ``load_state_dict`` (default True so architecture
        mismatches surface immediately).

    Returns
    -------
    (model, cfg) : the evaluated model and the resolved :class:`NFConfig`.
    """
    if not ckpt_path:
        raise ValueError(
            "A checkpoint path is required (no default). Pass the trained NF "
            "'.pt' file, e.g. load_nf_model('.../Para/epoch_5000.pt')."
        )
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"NF checkpoint not found: {ckpt_path}")

    cfg = resolve_config(config)

    if device is None:
        dev = torch.device("cpu")
    elif isinstance(device, torch.device):
        dev = device
    else:
        dev = torch.device(device)

    model = ConditionalMonotoneFourierNF(cfg).to(dev)
    checkpoint = torch.load(ckpt_path, map_location=dev)
    state_dict = _extract_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=strict)
    model.eval()
    return model, cfg


# ============================================================
# Sampling helpers
# ============================================================

def _infer_n_samples(
    q: torch.Tensor,
    DT: Union[float, torch.Tensor],
    n_samples: Optional[int],
) -> int:
    """Infer ``n_samples`` from q / DT tensors.

    ``q`` is always a tensor. If ``n_samples`` is explicitly provided it takes
    precedence (with a consistency check); otherwise the length is read from
    ``q.numel()``. A scalar tensor (numel==1) means ``n_samples`` must be given.
    """
    lq = q.numel()
    ldt = DT.numel() if isinstance(DT, torch.Tensor) else 1

    if n_samples is not None:
        if lq > 1 and lq != n_samples:
            raise ValueError(
                f"q has {lq} elements but n_samples={n_samples}; they must match."
            )
        if ldt > 1 and ldt != n_samples:
            raise ValueError(
                f"DT has {ldt} elements but n_samples={n_samples}; they must match."
            )
        return int(n_samples)

    # Infer from tensor lengths.
    if lq > 1 and ldt > 1 and lq != ldt:
        raise ValueError(
            f"q ({lq} elements) and DT ({ldt} elements) have different lengths; "
            "pass n_samples explicitly or align them."
        )
    inferred = max(lq, ldt)
    if inferred <= 1:
        raise ValueError(
            "n_samples must be specified when q is a scalar tensor."
        )
    return inferred


def _build_condition_column(
    q: torch.Tensor,
    DT: Union[float, torch.Tensor],
    n_samples: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple:
    """Build [n_samples, 1] condition columns for q and DT on ``device``."""
    # --- q (always tensor) ---
    q_flat = q.to(device=device, dtype=dtype).reshape(-1)
    if q_flat.numel() == 1:
        q_col = q_flat.expand(n_samples).reshape(n_samples, 1).contiguous()
    elif q_flat.numel() == n_samples:
        q_col = q_flat.reshape(n_samples, 1)
    else:
        raise ValueError(
            f"q must have 1 or n_samples={n_samples} elements, got {q_flat.numel()}."
        )

    # --- DT (float or tensor) ---
    if isinstance(DT, torch.Tensor):
        dt_flat = DT.to(device=device, dtype=dtype).reshape(-1)
    else:
        dt_flat = torch.tensor([float(DT)], device=device, dtype=dtype)

    if dt_flat.numel() == 1:
        dt_col = dt_flat.expand(n_samples).reshape(n_samples, 1).contiguous()
    elif dt_flat.numel() == n_samples:
        dt_col = dt_flat.reshape(n_samples, 1)
    else:
        raise ValueError(
            f"DT must have 1 or n_samples={n_samples} elements, got {dt_flat.numel()}."
        )

    return q_col, dt_col


def sample_base(
    n_samples: int,
    cfg: NFConfig,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Draw ``n_samples`` from the NF base distribution ``N(base_mean, base_std^2)``."""
    z = torch.randn(n_samples, 1, device=device, generator=generator)
    return z * cfg.base_std + cfg.base_mean


# ============================================================
# Core sampling function
# ============================================================

@torch.no_grad()
def sample_from_model(
    model: ConditionalMonotoneFourierNF,
    cfg: NFConfig,
    q: torch.Tensor,
    DT: Union[float, torch.Tensor],
    n_samples: Optional[int] = None,
    *,
    return_space: str = "x",
    seed: Optional[int] = None,
    chunk_size: Optional[int] = None,
) -> Union[torch.Tensor, tuple]:
    """Push base samples through an already-loaded NF for condition ``(q, DT)``.

    The compute device is taken from ``q.device``; the model is automatically
    moved to that device if it is not already there.

    Parameters
    ----------
    model, cfg : as returned by :func:`load_nf_model`.
    q : ``torch.Tensor`` — per-sample condition values. Shape ``(n,)`` or
        ``(n, 1)``; a scalar tensor is broadcast when ``n_samples`` is given.
    DT : ``float`` or ``torch.Tensor`` — Delta_t condition. A scalar is
        broadcast to every sample; a tensor must have matching length.
    n_samples : number of samples to generate. When ``q`` has more than one
        element this is inferred automatically; required when q is scalar.
    return_space : ``"x"`` (default) returns the physical samples
        ``x = tanh(y/2)``; ``"y"`` returns the raw flow output ``y``; ``"both"``
        returns ``(x, y)``.
    seed : if given, seeds all RNGs via :func:`seeding.set_global_seed` before
        drawing base samples (reproducible output).
    chunk_size : optional cap on the per-forward batch size to bound GPU memory.

    Returns
    -------
    A 1-D ``torch.Tensor`` on ``q.device`` (``x`` or ``y``), or a tuple
    ``(x, y)`` when ``return_space == "both"``.
    """
    if not isinstance(q, torch.Tensor):
        raise TypeError(
            f"q must be a torch.Tensor, got {type(q).__name__}. "
            "Wrap with torch.tensor(...) if needed."
        )

    n_samples = _infer_n_samples(q, DT, n_samples)
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")
    space = return_space.lower()
    if space not in ("x", "y", "both"):
        raise ValueError(f"return_space must be 'x', 'y' or 'both', got {return_space!r}.")

    if seed is not None:
        set_global_seed(int(seed))

    # --- device from q, ensure global consistency ---
    device = q.device
    model.to(device)
    model.eval()
    dtype = torch.float32

    step = int(chunk_size) if chunk_size else n_samples
    step = max(1, min(step, n_samples))

    # Pre-build full condition columns on device.
    q_full, DT_full = _build_condition_column(q, DT, n_samples, device, dtype)

    y_parts = []
    for start in range(0, n_samples, step):
        stop = min(start + step, n_samples)
        m = stop - start

        z = sample_base(m, cfg, device)
        cond = torch.cat([q_full[start:stop], DT_full[start:stop]], dim=1)
        y = model.sample(z, cond)
        y_parts.append(y.detach())

        if device.type == "cuda":
            torch.cuda.empty_cache()

    y_all = torch.cat(y_parts, dim=0).reshape(-1)  # (n_samples,) on device

    if space == "y":
        return y_all

    x_all = torch.tanh(y_all / 2.0)
    if space == "x":
        return x_all
    return x_all, y_all


# ============================================================
# Convenience one-call entry point
# ============================================================

def generate_samples(
    ckpt_path: str,
    q: torch.Tensor,
    DT: Union[float, torch.Tensor],
    n_samples: Optional[int] = None,
    *,
    config: Union[None, str, NFConfig] = None,
    seed: Optional[int] = None,
    return_space: str = "x",
    strict: bool = True,
    chunk_size: Optional[int] = None,
) -> Union[torch.Tensor, tuple]:
    """Load a checkpoint and generate target-distribution samples in one call.

    This is the primary convenience entry point (load + sample). For many
    queries against the same checkpoint, load once with :func:`load_nf_model`
    and call :func:`sample_from_model` repeatedly to avoid reloading.

    The device is determined by ``q.device``: the model is loaded and moved to
    that device automatically for global consistency.

    ``ckpt_path`` is required and has no default; see :func:`load_nf_model`.
    ``n_samples`` is optional when ``q`` has more than one element.
    See :func:`sample_from_model` for the full parameter / return docs.
    """
    if not isinstance(q, torch.Tensor):
        raise TypeError(
            f"q must be a torch.Tensor, got {type(q).__name__}."
        )

    # Load model directly to q's device for efficiency.
    model, cfg = load_nf_model(ckpt_path, config=config, device=q.device, strict=strict)
    return sample_from_model(
        model,
        cfg,
        q,
        DT,
        n_samples,
        return_space=return_space,
        seed=seed,
        chunk_size=chunk_size,
    )


# ============================================================
# Optional CLI wiring (no main / no __main__ execution)
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    """Build an argument parser for command-line integration.

    ``--ckpt`` is ``required`` with no default: a missing value makes argparse
    abort with a clear "the following arguments are required" message. This
    module deliberately has no ``main``; wire ``parse_args`` /
    :func:`generate_samples` from an external entry point when a CLI is needed.
    """
    p = argparse.ArgumentParser(
        prog="nf_generate_samples",
        description="Generate target-distribution samples from a trained conditional NF checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ckpt", "--ckpt-path", dest="ckpt_path", required=True,
                   help="path to the trained NF checkpoint '.pt' (required, no default)")
    p.add_argument("--q", type=float, nargs='+', required=True,
                   help="condition q value(s); scalar or multiple values (one per sample)")
    p.add_argument("--DT", "--dt", dest="DT", type=float, required=True,
                   help="condition Delta_t value")
    p.add_argument("--n-samples", type=int, default=None,
                   help="number of samples (inferred from --q length if omitted)")
    p.add_argument("--config", default=None,
                   help="optional pipeline config.json to rebuild the exact NFConfig "
                        "(default: NF default config)")
    p.add_argument("--device", default="auto",
                   help="compute device for q tensor, e.g. 'cpu' / 'cuda:0' / 'auto'")
    p.add_argument("--seed", type=int, default=None,
                   help="optional global seed for reproducibility")
    p.add_argument("--return-space", choices=["x", "y"], default="x",
                   help="'x' = tanh(y/2) physical sample, 'y' = raw flow output")
    p.add_argument("--out", default=None,
                   help="optional .pt path to save the generated samples tensor")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments using :func:`build_parser`."""
    return build_parser().parse_args(argv)
