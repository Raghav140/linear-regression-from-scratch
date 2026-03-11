"""
Configuration utilities for linear regression experiments.

This module defines a simple, explicit configuration object that
collects all important hyperparameters and paths in one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExperimentConfig:
    """
    Configuration for a linear regression experiment.

    Attributes
    ----------
    learning_rate:
        Gradient descent step size.
    epochs:
        Number of passes over the training set.
    random_seed:
        Global random seed for reproducibility.
    test_split:
        Fraction of the dataset used for evaluation (between 0 and 1).
    data_path:
        Path to the CSV file containing the dataset.
    model_path:
        Path where the trained model is saved.
    plots_dir:
        Directory where plots (loss curve, regression line) are stored.
    """

    learning_rate: float = 0.01
    epochs: int = 1000
    random_seed: int = 42
    test_split: float = 0.2
    data_path: Path = Path("data") / "sample_dataset.csv"
    model_path: Path = Path("artifacts") / "linear_regression_model.npz"
    plots_dir: Path = Path("artifacts") / "plots"


def get_default_config() -> ExperimentConfig:
    """
    Return a default `ExperimentConfig` instance.

    This function can be extended in the future to read configuration
    from a file format such as JSON or YAML.
    """

    return ExperimentConfig()

