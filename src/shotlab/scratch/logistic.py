"""Logistic regression from scratch: a straight line bent so that it stays between 0% and 100%.

The line predicts log-odds, ln(p / (1 - p)), which may be any number. The sigmoid turns log-odds
back into a probability. The best line has the smallest average log loss. No formula gives it, so we
walk.

`ridge` adds ridge * (sum of coef squared) to the average log loss, `lasso` adds
lasso * (sum of |coef|). The intercept is never punished.
"""

from dataclasses import dataclass

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """1 / (1 + e^-z), written so that very large or small z cannot overflow."""
    return np.exp(-np.logaddexp(0, -np.asarray(z, dtype=float)))


@dataclass(frozen=True)
class Curve:
    intercept: float
    coef: np.ndarray

    def log_odds(self, X: np.ndarray) -> np.ndarray:
        return self.intercept + np.asarray(X, dtype=float) @ self.coef

    def predict(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.log_odds(X))


def _design(X: np.ndarray) -> np.ndarray:
    """Put a column of ones in front, so that the intercept is simply the first weight."""
    X = np.asarray(X, dtype=float)
    return np.column_stack([np.ones(len(X)), X])


def objective(weights: np.ndarray, design: np.ndarray, y: np.ndarray, ridge: float = 0.0) -> float:
    """Average log loss plus the ridge cost. ln(1 + e^z) - y z is the log loss in terms of z."""
    z = design @ weights
    return float(np.mean(np.logaddexp(0, z) - y * z) + ridge * np.sum(weights[1:] ** 2))


def slope(weights: np.ndarray, design: np.ndarray, y: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    """Which way is up: the average of (predicted - real) times each feature."""
    error = sigmoid(design @ weights) - y
    return design.T @ error / len(y) + 2 * ridge * np.r_[0, weights[1:]]


def gradient_descent(
    X: np.ndarray, y: np.ndarray, rate: float, steps: int, ridge: float = 0.0
) -> tuple[Curve, np.ndarray]:
    """Walk downhill in small steps. Also return the objective before every step."""
    design, y = _design(X), np.asarray(y, dtype=float)
    weights = np.zeros(design.shape[1])
    history = np.empty(steps)
    for i in range(steps):
        history[i] = objective(weights, design, y, ridge)
        weights = weights - rate * slope(weights, design, y, ridge)
    return Curve(float(weights[0]), weights[1:]), history


def newton(
    X: np.ndarray, y: np.ndarray, ridge: float = 0.0, steps: int = 50
) -> tuple[Curve, np.ndarray]:
    """Use the curvature as well as the slope, and jump to where the slope should be zero.

    A shot the model is unsure about (p near 50%) bends the valley most: its weight is p (1 - p).
    """
    design, y = _design(X), np.asarray(y, dtype=float)
    n, k = design.shape
    weights = np.zeros(k)
    punished = np.diag(np.r_[0.0, np.ones(k - 1)])
    history = [objective(weights, design, y, ridge)]
    for _ in range(steps):
        p = sigmoid(design @ weights)
        curvature = design.T @ (design * (p * (1 - p))[:, None]) / n + 2 * ridge * punished
        try:
            jump = np.linalg.solve(curvature, slope(weights, design, y, ridge))
        except np.linalg.LinAlgError:
            break
        weights = weights - jump
        history.append(objective(weights, design, y, ridge))
        if np.abs(jump).max() < 1e-9:
            return Curve(float(weights[0]), weights[1:]), np.array(history)
    raise RuntimeError(
        "The weights did not settle. Do the features separate goals from misses perfectly, or "
        "repeat each other exactly? Add a ridge penalty."
    )


def shrink(values: np.ndarray, amount: float) -> np.ndarray:
    """Pull every value towards zero by a fixed amount, and stop at exactly zero."""
    return np.sign(values) * np.maximum(np.abs(values) - amount, 0)


def lasso_regression(
    X: np.ndarray, y: np.ndarray, lasso: float, steps: int = 20_000, tolerance: float = 1e-9
) -> Curve:
    """Walk downhill, then shrink, again and again. The shrinking is what creates exact zeros.

    Related features make a long flat valley, and plain steps crawl along it. So every step starts a
    little further along the last move, like a rolling ball. If that leads uphill, the ball stops.
    """
    design, y = _design(X), np.asarray(y, dtype=float)
    # The log loss never bends more than a quarter of X'X / n, so this rate is always safe.
    rate = 4 / np.linalg.eigvalsh(design.T @ design / len(design))[-1]
    weights = np.zeros(design.shape[1])
    weights[0] = np.log(y.mean() / (1 - y.mean()))
    ahead, speed = weights, 1.0
    for _ in range(steps):
        new = ahead - rate * slope(ahead, design, y)
        new[1:] = shrink(new[1:], rate * lasso)
        step_back = np.abs(new - ahead).max()
        if (ahead - new) @ (new - weights) > 0:
            speed = 1.0
        faster = (1 + np.sqrt(1 + 4 * speed**2)) / 2
        ahead = new + (speed - 1) / faster * (new - weights)
        weights, speed = new, faster
        if step_back < tolerance:
            return Curve(float(weights[0]), weights[1:])
    raise RuntimeError("The lasso did not settle.")
