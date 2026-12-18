"""The promotion gate: a new version goes live only if it is clearly better on the same matches.

Rule (plan, section 1): the new version's log loss is lower, and the 95% interval of the paired
difference, redrawing whole matches, lies entirely below zero.

Paired means: both versions are scored on the very same shots, and we look at the difference shot
by shot. Hard matches hurt both versions, so that part cancels, and the interval gets much narrower
than the intervals of the two scores on their own.
"""

import numpy as np

from shotlab.evaluation.bootstrap import mean_interval
from shotlab.evaluation.metrics import losses


def paired_difference(
    new: np.ndarray, old: np.ndarray, goal: np.ndarray, matches: np.ndarray, seed: int = 0
) -> dict:
    """New log loss minus old, shot by shot, averaged, with a 95% interval by match."""
    return mean_interval(losses(new, goal) - losses(old, goal), matches, seed=seed)


def gate(new: np.ndarray, old: np.ndarray, goal: np.ndarray, matches: np.ndarray) -> dict:
    difference = paired_difference(new, old, goal, matches)
    passed = difference["value"] < 0 and difference["high"] < 0
    return {"difference": difference, "passed": bool(passed)}
