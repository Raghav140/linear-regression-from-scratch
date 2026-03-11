"""
Configuration utilities for linear regression experiments.

This module defines a simple, explicit configuration object that
collects all important hyperparameters and paths in one place.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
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
    l2_reg:
        L2 regularization strength applied to the model weight. A value
        of 0.0 disables regularization.
    """

    learning_rate: float = 0.01
    epochs: int = 1000
    random_seed: int = 42
    test_split: float = 0.2
    data_path: Path = Path("data") / "sample_dataset.csv"
    model_path: Path = Path("artifacts") / "linear_regression_model.npz"
    plots_dir: Path = Path("artifacts") / "plots"
    l2_reg: float = 0.0


def get_default_config() -> ExperimentConfig:
    """
    Return a default `ExperimentConfig` instance.

    This function can be extended in the future to read configuration
    from a file format such as JSON or YAML.
    """

    return ExperimentConfig()


def load_config_from_json(path: str | Path) -> ExperimentConfig:
    """
    Load an `ExperimentConfig` from a JSON file.

    The JSON file can contain any subset of the fields defined in
    `ExperimentConfig`, for example:

    {
      "learning_rate": 0.01,
      "epochs": 1500,
      "random_seed": 123,
      "test_split": 0.25,
      "data_path": "data/sample_dataset.csv",
      "model_path": "artifacts/linear_regression_model.npz",
      "plots_dir": "artifacts/plots",
      "l2_reg": 0.0
    }
    """

    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Config file not found: {path_obj}")

    with path_obj.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    cfg = ExperimentConfig()

    if "learning_rate" in raw:
        cfg.learning_rate = float(raw["learning_rate"])
    if "epochs" in raw:
        cfg.epochs = int(raw["epochs"])
    if "random_seed" in raw:
        cfg.random_seed = int(raw["random_seed"])
    if "test_split" in raw:
        cfg.test_split = float(raw["test_split"])
    if "data_path" in raw:
        cfg.data_path = Path(raw["data_path"])
    if "model_path" in raw:
        cfg.model_path = Path(raw["model_path"])
    if "plots_dir" in raw:
        cfg.plots_dir = Path(raw["plots_dir"])
    if "l2_reg" in raw:
        cfg.l2_reg = float(raw["l2_reg"])

    return cfg


