"""How much would a number change if we had seen other matches? A bootstrap from scratch.

We cannot replay football, so we use our own data as a stand-in. Draw as many matches as we have,
putting each one back after drawing it, so some appear twice and some not at all. Compute the number
again. Repeat 2,000 times. The middle 95% of those answers is the interval.

Everything we measure is made of sums (goals, shots, total error), so it is enough to add up each
match once and then add up the drawn matches.
"""

from collections.abc import Callable

import numpy as np

REPEATS = 2000


def totals(groups: np.ndarray | None, *columns: np.ndarray) -> np.ndarray:
    """One row per group (match) with the sum of every column. Without groups, one row per shot."""
    table = np.column_stack([np.asarray(c, dtype=float) for c in columns])
    if groups is None:
        return table
    names, which = np.unique(groups, return_inverse=True)
    return np.column_stack([np.bincount(which, c, minlength=len(names)) for c in table.T])


def bootstrap(
    table: np.ndarray,
    statistic: Callable[[np.ndarray], np.ndarray],
    repeats: int = REPEATS,
    seed: int = 0,
) -> np.ndarray:
    """The statistic on `repeats` redrawn versions of the table.

    `statistic` receives sums with one row per repeat and one column per column of the table.
    """
    rng, n = np.random.default_rng(seed), len(table)
    sums = np.empty((repeats, table.shape[1]))
    for i in range(repeats):
        times_drawn = np.bincount(rng.integers(0, n, n), minlength=n)
        sums[i] = times_drawn @ table
    return statistic(sums)


def interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """The middle `level` share of the samples."""
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(samples, [tail, 100 - tail])
    return float(low), float(high)


def ratio(sums: np.ndarray) -> np.ndarray:
    """First column divided by the second, for example goals / shots."""
    return sums[..., 0] / sums[..., 1]


def mean_interval(values: np.ndarray, groups: np.ndarray | None, seed: int = 0) -> dict:
    """An average per shot with its 95% interval, redrawing whole groups (or shots, if None)."""
    values = np.asarray(values, dtype=float)
    samples = bootstrap(totals(groups, values, np.ones(len(values))), ratio, seed=seed)
    low, high = interval(samples)
    return {"value": float(values.mean()), "low": low, "high": high}
