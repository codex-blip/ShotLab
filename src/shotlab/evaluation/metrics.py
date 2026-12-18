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


def accuracy(p: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> float:
    """Share of shots where "goal if the chance is at least the threshold" is right."""
    return float(np.mean((np.asarray(p) >= threshold) == (np.asarray(y) == 1)))


def ranks(values: np.ndarray) -> np.ndarray:
    """1 for the smallest value, n for the largest. Tied values share their average rank."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1]
    ends = np.r_[starts[1:], len(values)]
    result = np.empty(len(values))
    result[order] = np.repeat((starts + ends + 1) / 2, ends - starts)
    return result


def roc_auc(p: np.ndarray, y: np.ndarray) -> float:
    """The chance that a random goal got a higher number than a random miss (ties count half).

    Count it with ranks: the goals' ranks add up to (pairs won) + (goals' ranks among themselves).
    """
    y = np.asarray(y) == 1
    goals, misses = y.sum(), (~y).sum()
    won = ranks(p)[y].sum() - goals * (goals + 1) / 2
    return float(won / (goals * misses))


def precision_recall(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every threshold, from high to low: share of chosen shots that were goals (precision),
    and share of all goals that were chosen (recall). Tied chances are chosen together."""
    order = np.argsort(-np.asarray(p, dtype=float), kind="stable")
    p, y = np.asarray(p, dtype=float)[order], np.asarray(y)[order] == 1
    last = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    hits = np.cumsum(y)[last]
    return hits / (last + 1), hits / y.sum()


def average_precision(p: np.ndarray, y: np.ndarray) -> float:
    """Area under the precision-recall steps. Guessing scores the goal rate, about 0.10."""
    precision, recall = precision_recall(p, y)
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    """Sort shots by their chance, cut them into groups of equal size, compare in each group."""
    order = np.argsort(np.asarray(p, dtype=float), kind="stable")
    return [
        {
            "shots": len(rows),
            "predicted": float(np.mean(np.asarray(p)[rows])),
            "scored": float(np.mean(np.asarray(y)[rows])),
        }
        for rows in np.array_split(order, bins)
    ]
