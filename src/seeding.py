"""
Global random-seed control for full reproducibility.

Call :func:`set_global_seed` once at the start of an entry point to pin the
random state of *every* library the pipeline may touch (Python ``random``,
NumPy, and PyTorch on both CPU and CUDA), plus ``PYTHONHASHSEED``.  Model-level
samplers that take an explicit ``seed`` (e.g. ``CollisionModel.sample``) remain
independently reproducible; this just guarantees a deterministic global state.
"""

from __future__ import annotations

import os
import random

import numpy as np

try:  # torch is optional for pure-numpy usage
    import torch
except Exception:  # pragma: no cover
    torch = None


def set_global_seed(seed: int = 10, deterministic: bool = True) -> int:
    """Fix the RNG seed across all libraries.

    Parameters
    ----------
    seed : the integer seed to apply everywhere.
    deterministic : if True, also request deterministic algorithms / disable
        cuDNN autotuning so repeated runs match bit-for-bit where possible.

    Returns
    -------
    seed : the applied seed (for convenient logging).
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                # older torch, or an op without a deterministic impl
                pass

    return seed
