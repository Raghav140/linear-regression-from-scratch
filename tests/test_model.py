"""
Unit tests for the LinearRegression model.

These tests focus on:
- output shape of predictions
- whether training reduces loss
- whether gradients update parameters
"""

from __future__ import annotations

import numpy as np

from src.model.linear_regression import LinearRegression, LinearRegressionConfig
from src.training.trainer import Trainer
from src.utils.logger import get_logger


def generate_synthetic_data() -> tuple[np.ndarray, np.ndarray]:
    """Generate a small synthetic dataset following y = 2x + 1."""

    x = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y = 2.0 * x + 1.0
    return x, y


def test_prediction_shape() -> None:
    """Model predictions should have the same number of samples as inputs."""

    x, y = generate_synthetic_data()
    config = LinearRegressionConfig(learning_rate=0.01, epochs=10)
    model = LinearRegression(config=config)
    model._initialize_parameters()  # type: ignore[attr-defined]

    preds = model.predict(x)
    assert preds.shape == y.ravel().shape


def test_training_reduces_loss() -> None:
    """Training with gradient descent should reduce the loss."""

    x, y = generate_synthetic_data()
    config = LinearRegressionConfig(learning_rate=0.05, epochs=200)
    model = LinearRegression(config=config)
    logger = get_logger(name="test_training", log_dir=None)
    trainer = Trainer(model=model, logger=logger)

    # Compute initial loss before training.
    model._initialize_parameters()  # type: ignore[attr-defined]
    initial_preds = model.predict(x)
    initial_loss = model.compute_loss(y.ravel(), initial_preds)

    result = trainer.train(x_train=x, y_train=y)
    final_loss = result.losses[-1]

    assert final_loss < initial_loss


def test_gradients_update_parameters() -> None:
    """
    A single gradient update step should change the parameters.
    """

    x, y = generate_synthetic_data()
    config = LinearRegressionConfig(learning_rate=0.01, epochs=1)
    model = LinearRegression(config=config)
    model._initialize_parameters()  # type: ignore[attr-defined]

    assert model.weight is not None and model.bias is not None
    initial_weight = model.weight
    initial_bias = model.bias

    preds = model.predict(x)
    dw, db = model.compute_gradients(
        x=x,
        y_true=y.ravel(),
        y_pred=preds,
    )
    model.update_parameters(dw, db)

    assert model.weight != initial_weight or model.bias != initial_bias

