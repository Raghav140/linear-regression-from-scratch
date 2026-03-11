"""
Linear Regression model implemented from scratch using NumPy.

This module defines a beginner-friendly but professionally structured
`LinearRegression` class that mimics a tiny ML library API.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


@dataclass
class LinearRegressionConfig:
    """
    Configuration for the `LinearRegression` model.

    Attributes
    ----------
    learning_rate:
        Step size used by gradient descent.
    epochs:
        Number of passes over the training data.
    Attributes
    ----------
    learning_rate:
        Step size used by gradient descent.
    epochs:
        Number of passes over the training data.
    l2_reg:
        Strength of L2 regularization applied to the weight parameter.
        Set to 0.0 to disable regularization.
    """

    learning_rate: float = 0.01
    epochs: int = 1000
    l2_reg: float = 0.0


class LinearRegression:
    """
    Simple univariate linear regression model (y = w * x + b).

    This implementation:
    - Uses Mean Squared Error (MSE) as the loss function.
    - Updates parameters with vanilla gradient descent.
    - Computes gradients manually using the derivatives of MSE.
    """

    def __init__(self, config: LinearRegressionConfig | None = None) -> None:
        """
        Initialize the LinearRegression model.

        Parameters
        ----------
        config:
            Optional configuration object. If omitted, sensible defaults are used.
        """

        self.config: LinearRegressionConfig = config or LinearRegressionConfig()

        # Model parameters (initialized lazily when `fit` is called).
        self.weight: float | None = None
        self.bias: float | None = None

        # Keep track of training loss over epochs.
        self.loss_history: list[float] = []

    def _initialize_parameters(self) -> None:
        """Initialize weight and bias with small random values."""

        # Using a small random initialization helps break symmetry,
        # similar to how we initialize parameters in larger neural networks.
        rng = np.random.default_rng()
        self.weight = rng.normal(loc=0.0, scale=0.01)
        self.bias = 0.0

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Predict target values for given input features.

        Parameters
        ----------
        x:
            Input features of shape (n_samples,) or (n_samples, 1).

        Returns
        -------
        np.ndarray
            Predicted targets of shape (n_samples,).
        """

        if self.weight is None or self.bias is None:
            raise RuntimeError("Model parameters are not initialized. Call `fit` first or `load_model`.")

        x_flat = self._ensure_1d(x)
        return self.weight * x_flat + self.bias

    @staticmethod
    def _ensure_1d(x: np.ndarray) -> np.ndarray:
        """
        Ensure that the input is a 1D NumPy array.

        This project focuses on univariate regression, so we flatten
        any (n_samples, 1) arrays into (n_samples,).
        """

        if x.ndim == 2 and x.shape[1] == 1:
            return x.ravel()
        if x.ndim != 1:
            raise ValueError("Only univariate inputs are supported. Expected shape (n_samples,) or (n_samples, 1).")
        return x

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        r"""
        Compute Mean Squared Error (MSE) loss.

        MSE is defined as:

        \[
        \text{MSE} = \\frac{1}{N} \\sum_{i=1}^{N} (y_i - \\hat{y}_i)^2
        \]

        Parameters
        ----------
        y_true:
            Ground-truth target values of shape (n_samples,).
        y_pred:
            Predicted target values of shape (n_samples,).

        Returns
        -------
        float
            The scalar MSE loss.
        """

        if y_true.shape != y_pred.shape:
            raise ValueError("Shapes of y_true and y_pred must match.")
        errors = y_true - y_pred

        mse = float(np.mean(errors**2))

        # Optional L2 regularization term (ridge penalty) on the weight.
        reg_term = 0.0
        if self.config.l2_reg > 0.0 and self.weight is not None:
            reg_term = float(self.config.l2_reg * (self.weight**2))

        return mse + reg_term

    def compute_gradients(
        self,
        x: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Tuple[float, float]:
        r"""
        Compute gradients of the MSE loss with respect to weight and bias.

        For the model \\( \\hat{y} = w x + b \\) and MSE loss:

        \[
        \\frac{\\partial \\text{MSE}}{\\partial w}
            = -\\frac{2}{N} \\sum_{i=1}^{N} x_i (y_i - \\hat{y}_i)
        \]

        \[
        \\frac{\\partial \\text{MSE}}{\\partial b}
            = -\\frac{2}{N} \\sum_{i=1}^{N} (y_i - \\hat{y}_i)
        \]

        Parameters
        ----------
        x:
            Input features of shape (n_samples,) or (n_samples, 1).
        y_true:
            Ground-truth target values of shape (n_samples,).
        y_pred:
            Predicted target values of shape (n_samples,).

        Returns
        -------
        Tuple[float, float]
            Gradients (dw, db).
        """

        x_flat = self._ensure_1d(x)
        if y_true.shape != y_pred.shape:
            raise ValueError("Shapes of y_true and y_pred must match.")

        n_samples: int = x_flat.shape[0]
        errors = y_true - y_pred

        # Derivatives of MSE with respect to w and b.
        dw = (-2.0 / n_samples) * float(np.sum(x_flat * errors))
        db = (-2.0 / n_samples) * float(np.sum(errors))

        # L2 regularization gradient: d/dw (lambda * w^2) = 2 * lambda * w
        if self.config.l2_reg > 0.0 and self.weight is not None:
            dw += 2.0 * float(self.config.l2_reg * self.weight)

        return dw, db

    def update_parameters(self, dw: float, db: float) -> None:
        r"""
        Update model parameters using gradient descent.

        The update rule is:

        \[
        w \\leftarrow w - \\eta \\cdot \\frac{\\partial \\text{MSE}}{\\partial w}
        \]
        \[
        b \\leftarrow b - \\eta \\cdot \\frac{\\partial \\text{MSE}}{\\partial b}
        \]

        where \\( \\eta \\) is the learning rate.

        Parameters
        ----------
        dw:
            Gradient of the loss with respect to the weight.
        db:
            Gradient of the loss with respect to the bias.
        """

        if self.weight is None or self.bias is None:
            raise RuntimeError("Model parameters are not initialized.")

        lr = self.config.learning_rate
        self.weight -= lr * dw
        self.bias -= lr * db

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """
        Train the model using batch gradient descent.

        Parameters
        ----------
        x:
            Input features of shape (n_samples,) or (n_samples, 1).
        y:
            Target values of shape (n_samples,).
        """

        x_flat = self._ensure_1d(x)
        y_flat = self._ensure_1d(y)
        if x_flat.shape != y_flat.shape:
            raise ValueError("Shapes of x and y must match.")

        if self.weight is None or self.bias is None:
            self._initialize_parameters()

        self.loss_history.clear()

        for _ in range(self.config.epochs):
            y_pred = self.predict(x_flat)
            loss = self.compute_loss(y_flat, y_pred)
            self.loss_history.append(loss)

            dw, db = self.compute_gradients(x_flat, y_flat, y_pred)
            self.update_parameters(dw, db)

    def to_dict(self) -> Dict[str, float]:
        """
        Serialize model parameters and configuration to a Python dictionary.

        Returns
        -------
        Dict[str, float]
            Dictionary containing parameters and configuration values.
        """

        if self.weight is None or self.bias is None:
            raise RuntimeError("Model parameters are not initialized.")

        data: Dict[str, float] = {
            "weight": float(self.weight),
            "bias": float(self.bias),
        }
        data.update({f"config_{k}": float(v) for k, v in asdict(self.config).items()})
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "LinearRegression":
        """
        Create a `LinearRegression` instance from a dictionary.

        Parameters
        ----------
        data:
            Dictionary containing serialized model parameters. Expected keys:
            - 'weight'
            - 'bias'
            - 'config_learning_rate'
            - 'config_epochs'

        Returns
        -------
        LinearRegression
            A new model instance with restored parameters.
        """

        config = LinearRegressionConfig(
            learning_rate=float(data.get("config_learning_rate", 0.01)),
            epochs=int(data.get("config_epochs", 1000)),
        )
        model = cls(config=config)
        model.weight = float(data["weight"])
        model.bias = float(data["bias"])
        return model

    def save_model(self, path: str | Path) -> None:
        """
        Save model parameters to a `.npz` file.

        Parameters
        ----------
        path:
            Destination file path. Parent directories are created if necessary.
        """

        if self.weight is None or self.bias is None:
            raise RuntimeError("Cannot save an untrained model. Call `fit` first.")

        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            path_obj,
            weight=self.weight,
            bias=self.bias,
            learning_rate=self.config.learning_rate,
            epochs=self.config.epochs,
        )

    @classmethod
    def load_model(cls, path: str | Path) -> "LinearRegression":
        """
        Load model parameters from a `.npz` file.

        Parameters
        ----------
        path:
            Path to the saved model file.

        Returns
        -------
        LinearRegression
            Model instance with loaded parameters and configuration.
        """

        path_obj = Path(path)
        if not path_obj.exists():
            raise FileNotFoundError(f"Model file not found: {path_obj}")

        data = np.load(path_obj)
        config = LinearRegressionConfig(
            learning_rate=float(data["learning_rate"]),
            epochs=int(data["epochs"]),
        )
        model = cls(config=config)
        model.weight = float(data["weight"])
        model.bias = float(data["bias"])
        return model

