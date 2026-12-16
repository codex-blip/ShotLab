"""Scores for predicted probabilities. Lower is better for both."""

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
