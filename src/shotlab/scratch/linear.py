"""Straight lines from scratch: least squares, gradient descent, ridge and Poisson regression.

A model here is an intercept plus one number per feature:

    prediction = intercept + coef[0] * feature_0 + coef[1] * feature_1 + ...

X always has one row per example and one column per feature. The intercept is kept apart.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Line:
    intercept: float
    coef: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept + np.asarray(X, dtype=float) @ self.coef


def standardise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Give every column average 0 and spread 1. Also return the averages and spreads used."""
    X = np.asarray(X, dtype=float)
    centre, spread = X.mean(axis=0), X.std(axis=0)
    return (X - centre) / spread, centre, spread


def least_squares(X: np.ndarray, y: np.ndarray, penalty: float = 0.0) -> Line:
    """The line with the smallest average squared error, found in one calculation.

    At the best line, no feature has anything left to explain: X' (y - X w) = 0. Solving that gives
    (X'X) w = X'y. With a penalty (ridge) the loss also counts penalty * (sum of coef squared). That
    adds `penalty` to the diagonal. Subtracting the averages first keeps the intercept free.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    x_mean, y_mean = X.mean(axis=0), y.mean()
    centred = X - x_mean
    n, k = X.shape
    left = centred.T @ centred / n + penalty * np.eye(k)
    coef = np.linalg.solve(left, centred.T @ (y - y_mean) / n)
    return Line(float(y_mean - x_mean @ coef), coef)


def gradient_descent(
    X: np.ndarray, y: np.ndarray, rate: float, steps: int
) -> tuple[Line, np.ndarray]:
    """Reach the same line by walking downhill. Also return the mean squared error at every step.

    The error of each prediction says which way to move: too high, go down; too low, go up. The
    learning rate says how far.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    intercept, coef = 0.0, np.zeros(X.shape[1])
    history = np.empty(steps)
    for i in range(steps):
        error = intercept + X @ coef - y
        history[i] = np.mean(error**2)
        intercept -= rate * 2 * error.mean()
        coef = coef - rate * 2 * (X.T @ error) / len(y)
    return Line(float(intercept), coef), history


def largest_safe_rate(X: np.ndarray) -> float:
    """Above this learning rate gradient descent jumps over the valley and climbs out of it."""
    design = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
    steepest = np.linalg.eigvalsh(design.T @ design / len(design))[-1]
    return float(1 / steepest)


def poisson_regression(X: np.ndarray, y: np.ndarray, steps: int = 50) -> Line:
    """For counts such as goals: ln(expected count) = intercept + X w, so it is never negative.

    There is no one-line answer, so improve the guess with Newton's method: use the slope and the
    curvature of the log-likelihood to jump to where the slope should be zero.
    """
    design = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
    y = np.asarray(y, dtype=float)
    weights = np.zeros(design.shape[1])
    weights[0] = np.log(y.mean())
    for _ in range(steps):
        expected = np.exp(design @ weights)
        slope = design.T @ (y - expected)
        curvature = design.T @ (design * expected[:, None])
        jump = np.linalg.solve(curvature, slope)
        weights += jump
        if np.abs(jump).max() < 1e-10:
            return Line(float(weights[0]), weights[1:])
    raise RuntimeError("Poisson regression did not settle.")
