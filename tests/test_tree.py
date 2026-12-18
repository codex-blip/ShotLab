import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from shotlab.scratch.tree import best_split, entropy, forest, gini, grow, predict_forest

# Invented: 8 shots, distance in metres, and whether it went in.
METRES = np.array([4.0, 6, 8, 11, 13, 17, 22, 27])
GOAL = np.array([1.0, 1, 0, 1, 0, 0, 0, 0])


def test_gini_and_entropy_by_hand():
    assert gini(np.array([3.0]), np.array([8.0]))[0] == pytest.approx(2 * 3 / 8 * 5 / 8)
    assert entropy(np.array([4.0]), np.array([8.0]))[0] == pytest.approx(1)
    assert (
        gini(np.array([0.0]), np.array([5.0]))[0]
        == 0
        == entropy(np.array([0.0]), np.array([5.0]))[0]
    )


def test_the_best_split_of_eight_shots_by_hand():
    # Before: 3 goals in 8, Gini 0.46875. Best cut: closer than 12 m (3 goals in 4) against
    # further (0 in 4): 4/8 x 0.375 + 4/8 x 0 = 0.1875 left, so 0.28125 removed.
    gain, threshold = best_split(METRES, GOAL, "gini")
    assert threshold == 12
    assert gain == pytest.approx(0.46875 - 0.1875)
    # Entropy picks the same cut: 0.954 bits before, 0.406 after.
    gain, threshold = best_split(METRES, GOAL, "entropy")
    assert threshold == 12
    assert gain == pytest.approx(
        entropy(np.array([3.0]), np.array([8.0]))[0]
        - 0.5 * entropy(np.array([3.0]), np.array([4.0]))[0]
    )


def test_min_leaf_forbids_small_groups():
    assert best_split(METRES, GOAL, "gini", min_leaf=5) is None


def test_a_deep_tree_memorises_its_training_shots():
    tree = grow(METRES[:, None], GOAL)
    assert (tree.predict(METRES[:, None]) == GOAL).all()


@pytest.fixture
def shots():
    rng = np.random.default_rng(0)
    X = rng.random((3000, 4)).astype(np.float32).astype(float)  # scikit-learn works in float32
    p = 1 / (1 + np.exp(-(1 - 4 * X[:, 0] + 2 * X[:, 1] * X[:, 2])))
    return X, (rng.random(3000) < p).astype(float)


@pytest.mark.parametrize("criterion, depth", [("gini", 6), ("entropy", 4)])
def test_the_same_tree_as_scikit_learn(shots, criterion, depth):
    X, y = shots
    ours = grow(X, y, max_depth=depth, min_leaf=20, criterion=criterion)
    theirs = DecisionTreeClassifier(
        criterion=criterion, max_depth=depth, min_samples_leaf=20, random_state=0
    ).fit(X, y)
    assert ours.predict(X) == pytest.approx(theirs.predict_proba(X)[:, 1], abs=1e-12)
    assert len(ours.value) == theirs.tree_.node_count


def test_impurity_importance_matches_scikit_learn(shots):
    X, y = shots
    ours = grow(X, y, max_depth=5, min_leaf=30)
    theirs = DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, random_state=0).fit(X, y)
    assert ours.importance(4) == pytest.approx(theirs.feature_importances_, abs=1e-9)


def test_a_forest_averages_trees_and_scores_close_to_scikit_learn(shots):
    X, y = shots
    trees, out_of_bag = forest(X[:2000], y[:2000], trees=60, max_features=2, min_leaf=20, seed=1)
    ours = predict_forest(trees, X[2000:])
    theirs = RandomForestClassifier(
        n_estimators=60, max_features=2, min_samples_leaf=20, random_state=1
    ).fit(X[:2000], y[:2000])
    from shotlab.evaluation.metrics import log_loss

    gap = log_loss(ours, y[2000:]) - log_loss(theirs.predict_proba(X[2000:])[:, 1], y[2000:])
    assert abs(gap) < 0.01
    assert np.isnan(out_of_bag).mean() < 0.01


def test_a_tie_is_why_the_deeper_entropy_tree_differs(shots):
    # Somewhere at depth 5 two features remove exactly the same impurity. We take the first one;
    # scikit-learn tries the features in a random order and keeps the first best it meets.
    X, y = shots
    ours = grow(X, y, max_depth=6, min_leaf=20, criterion="entropy")
    node, visits = np.zeros(len(y), dtype=int), [np.zeros(len(y), dtype=int)]
    for _ in range(6):
        inner = ours.feature[node] >= 0
        here = node[inner]
        go_left = X[inner, ours.feature[here]] <= ours.threshold[here]
        node[inner] = np.where(go_left, ours.left[here], ours.right[here])
        visits.append(node.copy())
    ties = 0
    for i in np.flatnonzero(ours.feature >= 0):
        rows = np.flatnonzero(np.any(np.array(visits) == i, axis=0))
        gains = sorted(
            (
                found[0]
                for j in range(4)
                if (found := best_split(X[rows, j], y[rows], "entropy", 20))
            ),
            reverse=True,
        )
        ties += len(gains) > 1 and gains[0] == gains[1]
    assert ties >= 1
