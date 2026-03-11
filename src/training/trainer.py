"""
Training loop utilities.

The `Trainer` coordinates model training, logging, and loss tracking.
It is intentionally simple and focused on clarity for educational
purposes while still reflecting a professional structure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from src.model.linear_regression import LinearRegression


@dataclass
class TrainingResult:
    """
    Container for training artefacts.

    Attributes
    ----------
    losses:
        List of loss values, one per epoch.
    final_weight:
        Learned weight parameter.
    final_bias:
        Learned bias parameter.
    """

    losses: List[float]
    final_weight: float
    final_bias: float


class Trainer:
    """
    Simple trainer that runs batch gradient descent for linear regression.
    """

    def __init__(self, model: LinearRegression, logger) -> None:
        """
        Create a new trainer.

        Parameters
        ----------
        model:
            The `LinearRegression` model to train.
        logger:
            Logger used to report progress.
        """

        self.model = model
        self.logger = logger

    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> TrainingResult:
        """
        Run the training loop.

        This method implements batch gradient descent using the model's
        helper methods to compute predictions, losses, and gradients.

        Parameters
        ----------
        x_train:
            Training features of shape (n_samples, 1) or (n_samples,).
        y_train:
            Training targets of shape (n_samples, 1) or (n_samples,).

        Returns
        -------
        TrainingResult
            Object containing the loss history and final parameters.
        """

        # Ensure model parameters are initialized.
        if self.model.weight is None or self.model.bias is None:
            self.model._initialize_parameters()  # type: ignore[attr-defined]

        self.model.loss_history.clear()

        epochs = self.model.config.epochs
        for epoch in range(1, epochs + 1):
            y_pred = self.model.predict(x_train)
            loss = self.model.compute_loss(y_train.ravel(), y_pred)
            self.model.loss_history.append(loss)

            dw, db = self.model.compute_gradients(
                x=x_train,
                y_true=y_train.ravel(),
                y_pred=y_pred,
            )
            self.model.update_parameters(dw, db)

            if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 10) == 0:
                self.logger.info("Epoch %d/%d - Loss: %.6f", epoch, epochs, loss)

        assert self.model.weight is not None and self.model.bias is not None
        return TrainingResult(
            losses=self.model.loss_history.copy(),
            final_weight=float(self.model.weight),
            final_bias=float(self.model.bias),
        )

