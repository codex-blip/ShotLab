"""Cross-validation folds that keep every match whole."""

import numpy as np


def match_folds(match_ids: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Give each shot a fold number. Shots from the same match always share one."""
    matches, which = np.unique(match_ids, return_inverse=True)
    fold_of_match = np.random.default_rng(seed).permutation(len(matches)) % folds
    return fold_of_match[which]
