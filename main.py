"""
Command-line interface for training and evaluating the linear regression model.

Example
-------
Train with custom hyperparameters:

    python main.py --epochs 1000 --lr 0.01
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np

from src.config.config import ExperimentConfig, get_default_config, load_config_from_json
from src.data.data_loader import load_csv_dataset, train_test_split
from src.evaluation.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.model.linear_regression import LinearRegression, LinearRegressionConfig
from src.training.trainer import Trainer
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed
from src.utils.visualization import plot_data_with_regression_line, plot_loss_curve


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """

    parser = argparse.ArgumentParser(
        description="Linear Regression from scratch using NumPy.",
    )
    parser.add_argument("--data-path", type=str, default=None, help="Path to CSV dataset.")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate for gradient descent.")
    parser.add_argument("--random-seed", type=int, default=None, help="Random seed for reproducibility.")
    parser.add_argument("--test-split", type=float, default=None, help="Fraction of data used for testing.")
    parser.add_argument("--model-path", type=str, default=None, help="Path to save or load the model (.npz).")
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="Optional path to a JSON config file overriding default hyperparameters.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable saving of plots (loss curve and regression line).",
    )
    parser.add_argument(
        "--predict",
        nargs="+",
        type=float,
        default=None,
        help="If provided, run in prediction mode using a saved model and the given feature values.",
    )
    return parser.parse_args()


def build_experiment_config(args: argparse.Namespace) -> ExperimentConfig:
    """
    Construct an `ExperimentConfig` instance, overriding defaults with CLI arguments.
    """

    if args.config_path is not None:
        cfg = load_config_from_json(args.config_path)
    else:
        cfg = get_default_config()

    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.random_seed is not None:
        cfg.random_seed = args.random_seed
    if args.test_split is not None:
        cfg.test_split = args.test_split
    if args.data_path is not None:
        cfg.data_path = Path(args.data_path)
    if args.model_path is not None:
        cfg.model_path = Path(args.model_path)

    return cfg


def run_training(cfg: ExperimentConfig, save_plots: bool) -> None:
    """
    Train the linear regression model and report metrics.
    """

    set_global_seed(cfg.random_seed)

    logger = get_logger(name="training", log_dir=Path("logs"))
    logger.info("Starting training with config: %s", cfg)

    # Load data and create splits.
    x, y = load_csv_dataset(cfg.data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        x=x,
        y=y,
        test_size=cfg.test_split,
        random_seed=cfg.random_seed,
    )

    # Initialize model and trainer.
    model_config = LinearRegressionConfig(
        learning_rate=cfg.learning_rate,
        epochs=cfg.epochs,
        l2_reg=cfg.l2_reg,
    )
    model = LinearRegression(config=model_config)
    trainer = Trainer(model=model, logger=logger)

    # Train.
    result = trainer.train(x_train=x_train, y_train=y_train)
    logger.info("Training finished. Final loss: %.6f", result.losses[-1])

    # Save model.
    model.save_model(cfg.model_path)
    logger.info("Model saved to %s", cfg.model_path)

    # Evaluate on test data.
    y_pred_test = model.predict(x_test)
    mse = mean_squared_error(y_test, y_pred_test)
    mae = mean_absolute_error(y_test, y_pred_test)
    r2 = r2_score(y_test, y_pred_test)

    logger.info("Test MSE: %.6f", mse)
    logger.info("Test MAE: %.6f", mae)
    logger.info("Test R2:  %.6f", r2)

    print("=== Evaluation on test set ===")
    print(f"MSE: {mse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"R2:  {r2:.6f}")

    # Visualizations.
    if save_plots:
        plots_dir = cfg.plots_dir
        loss_path = plots_dir / "loss_curve.png"
        line_path = plots_dir / "regression_line.png"

        plot_loss_curve(result.losses, output_path=loss_path)
        plot_data_with_regression_line(
            x=x,
            y=y,
            weight=result.final_weight,
            bias=result.final_bias,
            output_path=line_path,
        )
        logger.info("Plots saved to %s", plots_dir)


def run_prediction(model_path: Path, features: List[float]) -> None:
    """
    Run prediction mode given a saved model and list of feature values.
    """

    model = LinearRegression.load_model(model_path)
    x = np.array(features, dtype=float).reshape(-1, 1)
    preds = model.predict(x)

    print(f"Loaded model from: {model_path}")
    print("Input feature(s):", features)
    print("Predicted target(s):", preds.tolist())


def main() -> None:
    """Entry point for the CLI."""

    args = parse_args()

    # Prediction-only mode.
    if args.predict is not None:
        if args.model_path is None:
            raise ValueError("--model-path is required when using --predict.")
        run_prediction(model_path=Path(args.model_path), features=args.predict)
        return

    # Training + evaluation mode.
    cfg = build_experiment_config(args)
    run_training(cfg=cfg, save_plots=not args.no_plots)


if __name__ == "__main__":
    main()

