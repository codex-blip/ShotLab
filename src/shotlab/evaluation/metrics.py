"""Scores for predicted probabilities. Lower is better for both."""

import numpy as np


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Average squared gap between the probability and what happened (1 goal, 0 no goal)."""
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    """Average of -ln(the probability given to what really happened). Punishes confident mistakes.

    Probabilities are kept a hair away from 0 and 1, because ln(0) is minus infinity.
    """
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
