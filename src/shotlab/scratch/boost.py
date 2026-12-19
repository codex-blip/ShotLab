"""Gradient boosting from scratch, in the way XGBoost's exact method grows its trees.

Each new tree learns how to fix the mistakes of all the trees before it. "Mistake" is measured by
the slope of the loss for every shot (the gradient, g) and how fast that slope changes (the
Hessian, h). For log loss on the log-odds scale, g = p - y and h = p (1 - p).

A leaf holding shots with sums G and H moves their log-odds by -G / (H + lambda), times the
learning rate eta. A question is worth asking if it raises

    G_left^2 / (H_left + lambda) + G_right^2 / (H_right + lambda) - G^2 / (H + lambda)

by more than gamma. That is XGBoost's "loss change"; the paper writes it with a factor 1/2.

Choices that copy XGBoost, so that tests/test_boost.py can compare the two within 0.0001:
  * clues are float32, and a question is "clue < threshold", where the threshold is the float32
    midpoint between two neighbouring values;
  * when two questions are equally good, the smaller clue number wins, and inside one clue the
    larger threshold wins (XGBoost scans each clue from its largest value down);
  * a leaf whose H is below min_child_weight gets 0;
  * gamma is used after the tree is grown: from the bottom up, a question whose two answers are
    both leaves and whose loss change is below gamma is removed.
"""

from dataclasses import dataclass, field

import numpy as np

RT_EPS = 1e-6  # XGBoost does not split for a smaller loss change


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


class SquaredError:
    """For a number: g = prediction - y, h = 1. Leaves then hold the average leftover."""

    @staticmethod
    def start(base_score: float) -> float:
        return base_score

    @staticmethod
    def gradients(margin: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return margin - y, np.ones_like(margin)

    @staticmethod
    def predict(margin: np.ndarray) -> np.ndarray:
        return margin

    @staticmethod
    def loss(margin: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((margin - y) ** 2))


class LogLoss:
    """For a goal: trees add up log-odds, the sigmoid turns them into a chance."""

    @staticmethod
    def start(base_score: float) -> float:
        return float(np.log(base_score / (1 - base_score)))

    @staticmethod
    def gradients(margin: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = sigmoid(margin)
        return p - y, np.maximum(p * (1 - p), 1e-16)

    @staticmethod
    def predict(margin: np.ndarray) -> np.ndarray:
        return sigmoid(margin)

    @staticmethod
    def loss(margin: np.ndarray, y: np.ndarray) -> float:
        p = np.clip(sigmoid(margin), 1e-15, 1 - 1e-15)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


LOSSES = {"squared": SquaredError, "log_loss": LogLoss}


@dataclass
class BoostTree:
    """Nodes in arrays. A leaf has feature -1. The left child of node i is node i + 1."""

    feature: np.ndarray
    threshold: np.ndarray  # float32; go left if clue < threshold
    right: np.ndarray
    value: np.ndarray  # leaf output, already times eta
    gain: np.ndarray  # loss change of each question
    cover: np.ndarray  # H of each node

    def output(self, X32: np.ndarray) -> np.ndarray:
        rows = np.arange(len(X32))
        node = np.zeros(len(X32), dtype=int)
        while (inner := self.feature[node] >= 0).any():
            f = np.maximum(self.feature[node], 0)
            left = X32[rows, f] < self.threshold[node]
            node = np.where(inner, np.where(left, node + 1, self.right[node]), node)
        return self.value[node]


@dataclass
class Settings:
    rounds: int = 100
    eta: float = 0.3
    max_depth: int = 6
    reg_lambda: float = 1.0
    gamma: float = 0.0
    min_child_weight: float = 1.0
    subsample: float = 1.0  # share of shots each tree sees, drawn without replacement
    colsample_bytree: float = 1.0  # share of clues each tree may use
    base_score: float = 0.5
    loss: str = "log_loss"
    seed: int = 0


def weight(G: float, H: float, s: Settings) -> float:
    """Best move for a leaf, -G / (H + lambda); 0 if the leaf is too light (CalcWeight)."""
    if H < s.min_child_weight or H <= 0:
        return 0.0
    return -G / (H + s.reg_lambda)


def best_question(X32, g, h, rows, features, s: Settings):
    """(loss change, clue, threshold) of the best question for these shots, or None."""
    G, H = g[rows].sum(), h[rows].sum()
    parent = G * G / (H + s.reg_lambda)
    best = None
    for f in features:
        x = X32[rows, f]
        order = np.argsort(x, kind="stable")
        xs, gs, hs = x[order], g[rows][order], h[rows][order]
        GL, HL = np.cumsum(gs)[:-1], np.cumsum(hs)[:-1]
        GR, HR = G - GL, H - HL
        ok = (xs[1:] > xs[:-1]) & (HL >= s.min_child_weight) & (HR >= s.min_child_weight)
        if not ok.any():
            continue
        change = GL**2 / (HL + s.reg_lambda) + GR**2 / (HR + s.reg_lambda) - parent
        change = np.where(ok, change, -np.inf).astype(np.float32)  # XGBoost keeps it as a float
        top = change.max()
        i = np.flatnonzero(change == top)[-1]  # the largest threshold among ties
        if best is None or top > best[0]:  # a later clue must be strictly better
            threshold = (xs[i] + xs[i + 1]) * np.float32(0.5)
            best = (float(top), f, threshold)
    if best is None or best[0] <= RT_EPS:
        return None
    return best


def grow(X32, g, h, features, s: Settings, rows=None) -> BoostTree:
    """Grow one tree depth first. Node order puts each left child straight after its parent."""
    nodes = []  # [feature, threshold, right, value, gain, cover, depth]

    def build(rows, depth):
        index = len(nodes)
        G, H = float(g[rows].sum()), float(h[rows].sum())
        nodes.append([-1, np.float32(0), -1, weight(G, H, s) * s.eta, 0.0, H, depth])
        question = best_question(X32, g, h, rows, features, s) if depth < s.max_depth else None
        if question is None:
            return index
        change, f, threshold = question
        go_left = X32[rows, f] < threshold
        nodes[index][0:2] = [f, threshold]
        nodes[index][4] = change
        build(rows[go_left], depth + 1)
        nodes[index][2] = build(rows[~go_left], depth + 1)
        return index

    build(np.arange(len(g)) if rows is None else rows, 0)
    _prune(nodes, s.gamma)
    return _compact(nodes)


def _prune(nodes, gamma) -> None:
    """XGBoost's pruner: remove a question whose two answers are leaves and whose gain < gamma.

    Feature -1 marks a leaf, -2 a node that pruning removed. Repeat until nothing changes, so
    pruning can climb up the tree.
    """
    if gamma <= 0:
        return
    changed = True
    while changed:
        changed = False
        for i, node in enumerate(nodes):
            if node[0] < 0:
                continue
            left, right = i + 1, node[2]
            if nodes[left][0] == -1 and nodes[right][0] == -1 and node[4] < gamma:
                node[0], node[2], node[4] = -1, -1, 0.0
                nodes[left][0] = nodes[right][0] = -2
                changed = True


def _compact(nodes) -> BoostTree:
    """Renumber after pruning, keeping depth-first order (left child straight after its parent)."""
    order, new = [], {}

    def visit(i):
        new[i] = len(order)
        order.append(i)
        if nodes[i][0] >= 0:
            visit(i + 1)
            visit(nodes[i][2])

    visit(0)
    feature = np.array([nodes[i][0] for i in order])
    right = np.array([new[nodes[i][2]] if nodes[i][0] >= 0 else -1 for i in order])
    return BoostTree(
        feature=feature,
        threshold=np.array([nodes[i][1] for i in order], dtype=np.float32),
        right=right,
        value=np.array([nodes[i][3] if nodes[i][0] < 0 else 0.0 for i in order]),
        gain=np.array([nodes[i][4] for i in order]),
        cover=np.array([nodes[i][5] for i in order]),
    )


@dataclass
class Booster:
    settings: Settings
    start: float = 0.0
    trees: list[BoostTree] = field(default_factory=list)
    history: list[tuple[float, float | None]] = field(default_factory=list)
    best_rounds: int | None = None

    def margin(self, X, rounds: int | None = None) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        total = np.full(len(X32), self.start)
        for tree in self.trees[: rounds or len(self.trees)]:
            total += tree.output(X32)
        return total

    def predict(self, X, rounds: int | None = None) -> np.ndarray:
        return LOSSES[self.settings.loss].predict(self.margin(X, rounds))


def boost(X, y, s: Settings, watch=None, early_stopping: int | None = None) -> Booster:
    """Add s.rounds trees. With watch=(X, y) and early_stopping=k, stop after k rounds without a
    better score on the watched shots, and remember the best number of rounds."""
    loss = LOSSES[s.loss]
    X32 = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(s.seed)
    model = Booster(s, start=loss.start(s.base_score))
    margin = np.full(len(y), model.start)
    if watch is not None:
        W32, wy = np.asarray(watch[0], dtype=np.float32), np.asarray(watch[1], dtype=float)
        watched = np.full(len(wy), model.start)
    best, since = np.inf, 0
    for _ in range(s.rounds):
        g, h = loss.gradients(margin, y)
        rows = None
        if s.subsample < 1:
            rows = np.sort(rng.choice(len(y), int(round(s.subsample * len(y))), replace=False))
        features = np.arange(X32.shape[1])
        if s.colsample_bytree < 1:
            keep = max(1, int(s.colsample_bytree * len(features)))
            features = np.sort(rng.choice(features, keep, replace=False))
        tree = grow(X32, g, h, features, s, rows)
        model.trees.append(tree)
        margin += tree.output(X32)
        score = None
        if watch is not None:
            watched += tree.output(W32)
            score = loss.loss(watched, wy)
            if score < best - 1e-12:
                best, since, model.best_rounds = score, 0, len(model.trees)
            else:
                since += 1
        model.history.append((loss.loss(margin, y), score))
        if early_stopping is not None and since >= early_stopping:
            break
    return model
