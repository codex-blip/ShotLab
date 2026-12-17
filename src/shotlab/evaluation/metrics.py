"""Scores for predicted probabilities (lower is better), and for predicted amounts such as goals."""

import numpy as np


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Average squared gap between the probability and what happened (1 goal, 0 no goal)."""
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def losses(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """-ln(the probability given to what really happened), for every single shot.

    Probabilities are kept a hair away from 0 and 1, because ln(0) is minus infinity.
    """
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    y = np.asarray(y)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    """The average of those losses. Punishes confident mistakes."""
    return float(np.mean(losses(p, y)))


def mae(predicted: np.ndarray, y: np.ndarray) -> float:
    """Average size of the miss, in goals."""
    return float(np.mean(np.abs(np.asarray(predicted) - np.asarray(y))))


def rmse(predicted: np.ndarray, y: np.ndarray) -> float:
    """Root of the average squared miss. Big misses count for more than in MAE."""
    return float(np.sqrt(np.mean((np.asarray(predicted) - np.asarray(y)) ** 2)))


def r_squared(predicted: np.ndarray, y: np.ndarray) -> float:
    """Share of the ups and downs explained. 0 is no better than the average, 1 is perfect."""
    y = np.asarray(y, dtype=float)
    return float(1 - np.mean((np.asarray(predicted) - y) ** 2) / np.var(y))
