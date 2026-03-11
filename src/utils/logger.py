"""
Logging utilities.

This module configures a simple logger that writes training progress to
both the console and a log file.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


def get_logger(name: str = "linear_regression", log_dir: Optional[Path] = None) -> logging.Logger:
    """
    Create and configure a logger.

    Parameters
    ----------
    name:
        Name of the logger.
    log_dir:
        Optional directory where a log file will be created. If omitted,
        only console logging is enabled.

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """

    logger = logging.getLogger(name)
    if logger.handlers:
        # Logger already configured.
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler.
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Optional file handler.
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_path = log_dir / "training.log"
        file_handler = logging.FileHandler(file_path)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger

