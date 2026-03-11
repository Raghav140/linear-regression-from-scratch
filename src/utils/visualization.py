"""
Visualization utilities using Matplotlib.

These helpers create:
- a scatter plot of the dataset
- a regression line overlay
- a training loss curve
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np


def _ensure_output_dir(path: Path) -> None:
    """Create the parent directory of a path if it does not exist."""

    path.parent.mkdir(parents=True, exist_ok=True)


def plot_data_with_regression_line(
    x: np.ndarray,
    y: np.ndarray,
    weight: float,
    bias: float,
    output_path: Optional[Path] = None,
) -> None:
    """
    Create a scatter plot of the dataset and overlay the learned regression line.

    Parameters
    ----------
    x:
        Input features of shape (n_samples, 1) or (n_samples,).
    y:
        Targets of shape (n_samples, 1) or (n_samples,).
    weight:
        Learned slope parameter `w`.
    bias:
        Learned intercept parameter `b`.
    output_path:
        Optional path to save the figure. If omitted, the plot is shown
        interactively.
    """

    x_flat = x.ravel()
    y_flat = y.ravel()

    x_line = np.linspace(x_flat.min(), x_flat.max(), 100)
    y_line = weight * x_line + bias

    plt.figure(figsize=(6, 4))
    plt.scatter(x_flat, y_flat, color="blue", label="Data points")
    plt.plot(x_line, y_line, color="red", label="Regression line")
    plt.title("Linear Regression Fit")
    plt.xlabel("Feature")
    plt.ylabel("Target")
    plt.legend()
    plt.tight_layout()

    if output_path is not None:
        _ensure_output_dir(output_path)
        plt.savefig(output_path)
        plt.close()
    else:
        plt.show()


def plot_loss_curve(
    losses: List[float],
    output_path: Optional[Path] = None,
) -> None:
    """
    Plot training loss over epochs.

    Parameters
    ----------
    losses:
        List of loss values, one per epoch.
    output_path:
        Optional path to save the figure. If omitted, the plot is shown
        interactively.
    """

    epochs = np.arange(1, len(losses) + 1)

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, losses, marker="o", color="green")
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    if output_path is not None:
        _ensure_output_dir(output_path)
        plt.savefig(output_path)
        plt.close()
    else:
        plt.show()

