"""The from-scratch booster against hand calculations and against XGBoost's exact method."""

import numpy as np
import pytest
import xgboost as xgb

from shotlab.scratch.boost import LogLoss, Settings, best_question, boost, grow


def test_one_split_by_hand():
    """4 invented shots at 5, 10, 20 and 30 m; the first two went in. Start at 50% (log-odds 0).

    g = p - y = -0.5, -0.5, +0.5, +0.5 and h = p (1 - p) = 0.25 each. With lambda 1:
    "closer than 15 m?" gives 1 / 1.5 + 1 / 1.5 - 0 / 2 = 1.333. Leaves move by -G / (H + 1):
    +1 / 1.5 = 0.667 for the close shots and -0.667 for the far ones, times eta.
    """
    X = np.array([[5], [10], [20], [30]], dtype=np.float32)
    y = np.array([1, 1, 0, 0])
    g, h = LogLoss.gradients(np.zeros(4), y)
    s = Settings(eta=0.3, max_depth=1, min_child_weight=0)
    change, feature, threshold = best_question(X, g, h, np.arange(4), [0], s)
    assert change == pytest.approx(4 / 3, rel=1e-6) and feature == 0 and threshold == 15
    tree = grow(X, g, h, [0], s)
    assert tree.output(X) == pytest.approx([0.2, 0.2, -0.2, -0.2])


def test_residuals_are_the_negative_gradient():
    """With squared error, g = prediction - y, so -g is the plain leftover. With lambda 0 and eta
    1, a leaf holds the average leftover of its shots, and a deep enough tree fits them exactly."""
    rng = np.random.default_rng(0)
    X = rng.permutation(np.arange(16, dtype=np.float32)).reshape(-1, 1)
    y = np.sin(X[:, 0] / 3)
    s = Settings(rounds=1, eta=1.0, max_depth=15, reg_lambda=0, min_child_weight=0, loss="squared")
    s.base_score = float(y.mean())
    model = boost(X, y, s)
    assert model.predict(X) == pytest.approx(y, abs=1e-6)


def invented(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack(
        [rng.uniform(0, 40, n), rng.uniform(0, 90, n), rng.integers(0, 2, n), rng.normal(size=n)]
    ).astype(np.float32)
    log_odds = 0.5 - 0.15 * X[:, 0] + 0.02 * X[:, 1] - 0.5 * X[:, 2]
    return X, (rng.random(n) < 1 / (1 + np.exp(-log_odds))).astype(float)


@pytest.mark.parametrize(
    "settings",
    [
        {"rounds": 20},
        {"rounds": 50, "max_depth": 3, "eta": 0.1, "reg_lambda": 5},
        {"rounds": 30, "max_depth": 5, "gamma": 2.0, "min_child_weight": 5},
    ],
)
def test_the_same_chances_as_xgboost_exact(settings):
    X, y = invented()
    s = Settings(**settings)
    ours = boost(X, y, s).predict(X)
    params = {
        "objective": "binary:logistic",
        "tree_method": "exact",
        "max_depth": s.max_depth,
        "eta": s.eta,
        "reg_lambda": s.reg_lambda,
        "gamma": s.gamma,
        "min_child_weight": s.min_child_weight,
        "base_score": s.base_score,
        "nthread": 1,
    }
    theirs = xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=s.rounds)
    assert ours == pytest.approx(theirs.predict(xgb.DMatrix(X)), abs=1e-4)


def test_gamma_removes_weak_questions():
    X, y = invented()
    plain = boost(X, y, Settings(rounds=5, max_depth=6))
    pruned = boost(X, y, Settings(rounds=5, max_depth=6, gamma=5.0))
    assert sum(len(t.feature) for t in pruned.trees) < sum(len(t.feature) for t in plain.trees)
    for tree in pruned.trees:
        for i in np.flatnonzero(tree.feature >= 0):
            if tree.feature[i + 1] < 0 and tree.feature[tree.right[i]] < 0:
                assert tree.gain[i] >= 5.0


def test_early_stopping_remembers_the_best_round():
    X, y = invented()
    model = boost(
        X[:2000],
        y[:2000],
        Settings(rounds=200, eta=1.0),
        watch=(X[2000:], y[2000:]),
        early_stopping=10,
    )
    scores = [watched for _, watched in model.history]
    assert len(model.trees) < 200
    assert model.best_rounds == int(np.argmin(scores)) + 1
    assert len(model.trees) == model.best_rounds + 10
