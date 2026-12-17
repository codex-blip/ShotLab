import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, PoissonRegressor, Ridge

from shotlab.scratch.linear import (
    gradient_descent,
    largest_safe_rate,
    least_squares,
    poisson_regression,
    standardise,
)


@pytest.fixture
def data():
    """Three standardised features, two of them strongly related, and a noisy answer."""
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 500))
    X, _, _ = standardise(np.column_stack([a, 0.9 * a + 0.3 * b, rng.normal(size=500)]))
    return X, 2 + X @ [1.0, -0.5, 0.2] + rng.normal(size=500)


def test_a_line_that_can_be_checked_by_hand():
    # Shots 5, 10, 15 and goals 0, 2, 1: the slope is 5 / 50 and the line passes the averages.
    line = least_squares([[5], [10], [15]], [0, 2, 1])
    assert line.coef == pytest.approx([0.1])
    assert line.intercept == pytest.approx(0)


def test_closed_form_matches_scikit_learn(data):
    X, y = data
    ours, theirs = least_squares(X, y), LinearRegression().fit(X, y)
    assert np.abs(ours.coef - theirs.coef_).max() < 1e-6
    assert abs(ours.intercept - theirs.intercept_) < 1e-6


def test_gradient_descent_reaches_the_same_line(data):
    X, y = data
    ours, history = gradient_descent(X, y, rate=0.3, steps=3000)
    theirs = LinearRegression().fit(X, y)
    assert np.abs(ours.coef - theirs.coef_).max() < 1e-6
    assert abs(ours.intercept - theirs.intercept_) < 1e-6
    assert (np.diff(history) <= 1e-12).all()


def test_ridge_matches_scikit_learn(data):
    # scikit-learn adds up squared errors where we average them, so its alpha is n times ours.
    X, y = data
    ours, theirs = least_squares(X, y, penalty=0.1), Ridge(alpha=0.1 * len(y)).fit(X, y)
    assert np.abs(ours.coef - theirs.coef_).max() < 1e-6
    assert np.abs(ours.coef).sum() < np.abs(least_squares(X, y).coef).sum()


def test_errors_have_nothing_left_to_do_with_the_features(data):
    X, y = data
    residual = y - least_squares(X, y).predict(X)
    assert np.abs(X.T @ residual).max() < 1e-8
    assert abs(residual.sum()) < 1e-8


def test_too_large_a_learning_rate_explodes(data):
    X, y = data
    limit = largest_safe_rate(X)
    _, safe = gradient_descent(X, y, rate=0.95 * limit, steps=300)
    _, wild = gradient_descent(X, y, rate=1.05 * limit, steps=300)
    assert safe[-1] < safe[0]
    assert wild[-1] > 1000 * wild[0]


def test_poisson_regression_matches_scikit_learn(data):
    X, _ = data
    y = np.random.default_rng(1).poisson(np.exp(0.2 + X @ [0.3, 0.1, -0.2]))
    ours = poisson_regression(X, y)
    theirs = PoissonRegressor(alpha=0, tol=1e-10, max_iter=10_000).fit(X, y)
    assert np.abs(ours.coef - theirs.coef_).max() < 1e-4
    assert abs(ours.intercept - theirs.intercept_) < 1e-4
