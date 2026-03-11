"""
Utilities for reproducible experiments.

Setting a global random seed ensures that data shuffling and parameter
initialization can be reproduced across runs.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def set_global_seed(seed: Optional[int]) -> None:
    """
    Set global random seeds for supported libraries.

    Parameters
    ----------
    seed:
        Seed value to use. If ``None``, this function does nothing.
    """

    if seed is None:
        return

    # NumPy RNG controls all stochasticity in this project (data
    # shuffling, parameter initialization, etc.).
    np.random.seed(seed)

