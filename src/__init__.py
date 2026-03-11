"""
Top-level package for the Linear Regression from scratch project.

This package exposes a small, library-like API built around a
NumPy-only implementation of univariate linear regression.
"""

from .model.linear_regression import LinearRegression, LinearRegressionConfig

__all__ = ["LinearRegression", "LinearRegressionConfig"]

