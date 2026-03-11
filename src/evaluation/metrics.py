"""
Evaluation metrics implemented from scratch.

This module contains simple NumPy-based implementations of common
regression metrics.
"""

from __future__ import annotations

import numpy as np


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Mean Squared Error (MSE).

    Parameters
    ----------
    y_true:
        Ground-truth target values.
    y_pred:
        Predicted target values.

    Returns
    -------
    float
        MSE value.
    """

    y_true_flat = y_true.ravel()
    y_pred_flat = y_pred.ravel()
    if y_true_flat.shape != y_pred_flat.shape:
        raise ValueError("Shapes of y_true and y_pred must match.")
    errors = y_true_flat - y_pred_flat
    return float(np.mean(errors**2))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Mean Absolute Error (MAE).

    Parameters
    ----------
    y_true:
        Ground-truth target values.
    y_pred:
        Predicted target values.

    Returns
    -------
    float
        MAE value.
    """

    y_true_flat = y_true.ravel()
    y_pred_flat = y_pred.ravel()
    if y_true_flat.shape != y_pred_flat.shape:
        raise ValueError("Shapes of y_true and y_pred must match.")
    errors = np.abs(y_true_flat - y_pred_flat)
    return float(np.mean(errors))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute the coefficient of determination (R² score).

    R² measures how much of the variance in the target is explained by
    the model. A perfect model has R² = 1.0.

    Parameters
    ----------
    y_true:
        Ground-truth target values.
    y_pred:
        Predicted target values.

    Returns
    -------
    float
        R² score.
    """

    y_true_flat = y_true.ravel()
    y_pred_flat = y_pred.ravel()
    if y_true_flat.shape != y_pred_flat.shape:
        raise ValueError("Shapes of y_true and y_pred must match.")

    ss_res = float(np.sum((y_true_flat - y_pred_flat) ** 2))
    ss_tot = float(np.sum((y_true_flat - np.mean(y_true_flat)) ** 2))
    if ss_tot == 0.0:
        # All targets are identical; R² is not well-defined. We return 0.0
        # to indicate that the model does not explain any variance.
        return 0.0
    return 1.0 - ss_res / ss_tot

