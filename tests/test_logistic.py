import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from shotlab.scratch.linear import standardise
from shotlab.scratch.logistic import (
    gradient_descent,
    lasso_regression,
    newton,
    objective,
    shrink,
    sigmoid,
    slope,
)


@pytest.fixture
def data():
    """Three standardised features, two of them strongly related, and rare goals."""
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 2000))
    X, _, _ = standardise(np.column_stack([a, 0.9 * a + 0.3 * b, rng.normal(size=2000)]))
    return X, (rng.random(2000) < sigmoid(-2 + X @ [0.8, -0.3, 0.0])).astype(float)


def gap(ours, theirs):
    return max(
        np.abs(ours.coef - theirs.coef_[0]).max(), abs(ours.intercept - theirs.intercept_[0])
    )


def test_sigmoid_by_hand_and_at_the_extremes():
    assert sigmoid(0) == 0.5
    assert sigmoid(np.log(3)) == pytest.approx(0.75)  # odds of 3 to 1
    assert sigmoid(-2) == pytest.approx(1 - sigmoid(2))
    assert sigmoid(np.array([-1000, 1000])).tolist() == [0, 1]


def test_slope_matches_tiny_steps_in_every_direction(data):
    X, y = data
    design = np.column_stack([np.ones(len(X)), X])
    weights = np.array([-1.0, 0.4, -0.2, 0.1])
    for i, value in enumerate(slope(weights, design, y, ridge=0.1)):
        step = np.zeros(4)
        step[i] = 1e-6
        up, down = (objective(weights + s * step, design, y, 0.1) for s in (1, -1))
        assert (up - down) / 2e-6 == pytest.approx(value, abs=1e-7)


def test_with_only_an_intercept_the_answer_is_the_goal_rate():
    curve, _ = newton(np.empty((10, 0)), [1, 0, 0, 0, 0, 0, 0, 0, 1, 0])
    assert curve.predict(np.empty((1, 0)))[0] == pytest.approx(0.2)


@pytest.mark.parametrize("ridge", [0.001, 0.1])
def test_ridge_matches_scikit_learn(data, ridge):
    # scikit-learn minimises C * (sum of losses) + (sum of coef squared) / 2.
    # Ours is the average loss + ridge * (sum of coef squared), so C = 1 / (2 * n * ridge).
    # Since version 1.10 scikit-learn asks for alpha = 1 / C instead.
    X, y = data
    ours, _ = newton(X, y, ridge)
    theirs = LogisticRegression(alpha=2 * len(y) * ridge, tol=1e-10, max_iter=10_000).fit(X, y)
    assert gap(ours, theirs) < 1e-4


def test_gradient_descent_reaches_the_same_curve_as_newton(data):
    X, y = data
    slow, history = gradient_descent(X, y, rate=1.0, steps=5000, ridge=0.001)
    quick, jumps = newton(X, y, ridge=0.001)
    assert np.abs(slow.coef - quick.coef).max() < 1e-6
    assert (np.diff(history) <= 1e-12).all()
    assert len(jumps) < 12


def test_lasso_matches_scikit_learn_and_creates_exact_zeros(data):
    # Here scikit-learn minimises C * (sum of losses) + (sum of |coef|), so alpha = n * lasso.
    X, y = data
    ours = lasso_regression(X, y, 0.02)
    theirs = LogisticRegression(
        alpha=len(y) * 0.02, l1_ratio=1, solver="saga", tol=1e-10, max_iter=100_000
    ).fit(X, y)
    assert gap(ours, theirs) < 1e-4
    assert (ours.coef == 0).sum() >= 1
    assert (newton(X, y, 0.02)[0].coef != 0).all()


def test_shrink_stops_at_zero():
    assert shrink(np.array([3.0, -3.0, 0.5]), 1.0).tolist() == [2, -2, 0]


def test_perfect_separation_needs_a_penalty():
    X, y = np.array([[5.0], [8.0], [20.0], [25.0]]), np.array([1, 1, 0, 0])
    with pytest.raises(RuntimeError, match="ridge"):
        newton(X, y)
    curve, _ = newton(X, y, ridge=0.01)
    assert curve.coef[0] < 0
