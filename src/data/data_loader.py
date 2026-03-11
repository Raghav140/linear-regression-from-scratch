"""
Data loading utilities.

This module provides helper functions to load a CSV dataset into
NumPy arrays and to create a simple train/test split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def load_csv_dataset(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a CSV file and return features and targets as NumPy arrays.

    The file is expected to contain two columns: 'feature' and 'target'.

    Parameters
    ----------
    path:
        Path to the CSV file.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        A tuple `(x, y)` where:
        - `x` has shape (n_samples, 1)
        - `y` has shape (n_samples, 1)
    """

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    if "feature" not in df.columns or "target" not in df.columns:
        raise ValueError("CSV must contain 'feature' and 'target' columns.")

    x = df["feature"].to_numpy(dtype=float).reshape(-1, 1)
    y = df["target"].to_numpy(dtype=float).reshape(-1, 1)
    return x, y


def train_test_split(
    x: np.ndarray,
    y: np.ndarray,
    test_size: float,
    random_seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split features and targets into train and test sets.

    Parameters
    ----------
    x:
        Features of shape (n_samples, 1).
    y:
        Targets of shape (n_samples, 1).
    test_size:
        Fraction of samples to allocate to the test set (between 0 and 1).
    random_seed:
        Seed used to shuffle the data before splitting.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        `(x_train, x_test, y_train, y_test)`
    """

    if x.shape != y.shape:
        raise ValueError("Shapes of x and y must match.")
    if x.ndim != 2 or x.shape[1] != 1:
        raise ValueError("Expected x to have shape (n_samples, 1).")
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be between 0 and 1.")

    n_samples = x.shape[0]
    rng = np.random.default_rng(seed=random_seed)
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    test_count = int(n_samples * test_size)
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    x_train, y_train = x[train_indices], y[train_indices]
    x_test, y_test = x[test_indices], y[test_indices]

    return x_train, x_test, y_train, y_test

