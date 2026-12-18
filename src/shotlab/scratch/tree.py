"""Decision trees and random forests from scratch.

A tree asks yes/no questions ("closer than 11.5 metres?") and gives every group at the bottom, a
leaf, its own goal rate. It picks each question greedily: the one that makes the two groups purest
now, without looking ahead. A forest grows many trees on redrawn shots, each allowed to look at
only some of the features at every question, and averages them.
"""

from dataclasses import dataclass

import numpy as np


def gini(goals: np.ndarray, shots: np.ndarray) -> np.ndarray:
    """Chance that two shots drawn from the group disagree: 2 p (1 - p). 0 for a pure group."""
    p = goals / shots
    return 2 * p * (1 - p)


def entropy(goals: np.ndarray, shots: np.ndarray) -> np.ndarray:
    """Surprise in bits: -p log2 p - (1 - p) log2 (1 - p). 0 for a pure group, 1 at 50%."""
    p = np.clip(goals / shots, 1e-12, 1 - 1e-12)
    pure = (goals == 0) | (goals == shots)
    return np.where(pure, 0.0, -(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


CRITERIA = {"gini": gini, "entropy": entropy}


def best_split(x: np.ndarray, y: np.ndarray, criterion: str = "gini", min_leaf: int = 1):
    """The best question about one feature: (impurity removed, threshold), or None.

    Sort the shots by the feature. Every gap between two different values is a possible question.
    Running totals give the goals on the left of every gap at once.
    """
    impurity = CRITERIA[criterion]
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    n, total = len(y), y.sum()
    left = np.arange(1, n)  # shots on the left of each gap
    goals_left = np.cumsum(ys)[:-1]
    allowed = (xs[1:] > xs[:-1]) & (left >= min_leaf) & (n - left >= min_leaf)
    if not allowed.any():
        return None
    left, goals_left = left[allowed], goals_left[allowed]
    after = (
        left * impurity(goals_left, left) + (n - left) * impurity(total - goals_left, n - left)
    ) / n
    best = int(np.argmin(after))
    gap = np.flatnonzero(allowed)[best]
    before = float(impurity(np.array([total]), np.array([n]))[0])
    return before - float(after[best]), float((xs[gap] + xs[gap + 1]) / 2)


@dataclass
class Tree:
    """Nodes in arrays. A leaf has feature -1. Shots with value <= threshold go left."""

    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray  # goal rate of the training shots in the node
    shots: np.ndarray
    gain: np.ndarray  # impurity removed by the node's question, times its share of the shots

    def leaf_of(self, X: np.ndarray) -> np.ndarray:
        node = np.zeros(len(X), dtype=int)
        while True:
            inner = self.feature[node] >= 0
            if not inner.any():
                return node
            rows = np.flatnonzero(inner)
            here = node[rows]
            go_left = X[rows, self.feature[here]] <= self.threshold[here]
            node[rows] = np.where(go_left, self.left[here], self.right[here])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.value[self.leaf_of(np.asarray(X, dtype=float))]

    def importance(self, features: int) -> np.ndarray:
        """Impurity importance: impurity removed by each feature, as a share of all removed."""
        result = np.zeros(features)
        inner = self.feature >= 0
        np.add.at(result, self.feature[inner], self.gain[inner])
        return result / result.sum() if result.sum() > 0 else result


def grow(
    X: np.ndarray,
    y: np.ndarray,
    max_depth: int = 1000,
    min_leaf: int = 1,
    criterion: str = "gini",
    max_features: int | None = None,
    rng: np.random.Generator | None = None,
) -> Tree:
    """Split greedily until a node is pure, too small or too deep.

    With max_features, each question may only look at that many features, drawn at random.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    n, k = X.shape
    nodes = {key: [] for key in ("feature", "threshold", "left", "right", "value", "shots", "gain")}

    def add(rows) -> int:
        for key, value in [
            ("feature", -1),
            ("threshold", np.nan),
            ("left", -1),
            ("right", -1),
            ("value", y[rows].mean()),
            ("shots", len(rows)),
            ("gain", 0.0),
        ]:
            nodes[key].append(value)
        return len(nodes["value"]) - 1

    stack = [(add(np.arange(n)), np.arange(n), 0)]
    while stack:
        node, rows, depth = stack.pop()
        goals = y[rows].sum()
        if depth >= max_depth or goals in (0, len(rows)) or len(rows) < 2 * min_leaf:
            continue
        candidates = np.arange(k)
        if max_features is not None and max_features < k:
            candidates = np.sort(rng.choice(k, max_features, replace=False))
        best = None
        for j in candidates:
            found = best_split(X[rows, j], y[rows], criterion, min_leaf)
            if found is not None and (best is None or found[0] > best[0]):
                best = (found[0], j, found[1])
        if best is None or best[0] <= 0:
            continue
        gain, j, threshold = best
        go_left = X[rows, j] <= threshold
        left, right = add(rows[go_left]), add(rows[~go_left])
        nodes["feature"][node], nodes["threshold"][node] = j, threshold
        nodes["left"][node], nodes["right"][node] = left, right
        nodes["gain"][node] = gain * len(rows) / n
        stack += [(right, rows[~go_left], depth + 1), (left, rows[go_left], depth + 1)]
    return Tree(**{key: np.array(values) for key, values in nodes.items()})


def forest(
    X: np.ndarray,
    y: np.ndarray,
    trees: int,
    max_features: int | None,
    min_leaf: int,
    max_depth: int = 1000,
    criterion: str = "gini",
    seed: int = 0,
) -> tuple[list[Tree], np.ndarray]:
    """Grow trees on redrawn shots. Also return out-of-bag chances: for every shot, the average
    of the trees that did not draw it (nan if every tree drew it)."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    grown, total, count = [], np.zeros(len(y)), np.zeros(len(y))
    for _ in range(trees):
        drawn = rng.integers(0, len(y), len(y))
        tree = grow(X[drawn], y[drawn], max_depth, min_leaf, criterion, max_features, rng)
        grown.append(tree)
        unused = np.setdiff1d(np.arange(len(y)), drawn)
        total[unused] += tree.predict(X[unused])
        count[unused] += 1
    with np.errstate(invalid="ignore"):
        return grown, total / count


def predict_forest(trees: list[Tree], X: np.ndarray) -> np.ndarray:
    return np.mean([tree.predict(X) for tree in trees], axis=0)
