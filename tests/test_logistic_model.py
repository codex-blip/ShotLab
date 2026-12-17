import numpy as np
import polars as pl
import pytest

from shotlab.features.shot import FEATURES, feature_matrix
from shotlab.models.logistic import fit_pipeline, plain_weights, predict
from shotlab.scratch.linear import standardise
from shotlab.scratch.logistic import newton, sigmoid

NAMES = ["distance", "angle", "header", "header_distance", "free_kick", "first_time", "counter"]


@pytest.fixture
def shots():
    """Invented shots in the shape of load_shots."""
    rng, n = np.random.default_rng(0), 3000
    head = rng.random(n) < 0.2
    x, y = rng.uniform(85, 119, n), rng.uniform(15, 65, n)
    return pl.DataFrame(
        {
            "x": x,
            "y": y,
            "body_part": np.where(head, "Head", "Right Foot"),
            "shot_type": np.where(~head & (rng.random(n) < 0.1), "Free Kick", "Open Play"),
            "first_time": ~head & (rng.random(n) < 0.3),
            "play_pattern": np.where(rng.random(n) < 0.1, "From Counter", "Regular Play"),
            "aerial_won": head & (rng.random(n) < 0.4),
            "follows_dribble": rng.random(n) < 0.05,
            "goal": (rng.random(n) < sigmoid(1 - 0.12 * (120 - x) - head)).astype(int),
        }
    )


def test_features_by_hand(shots):
    one = shots.head(1).with_columns(
        x=pl.lit(108.0), y=pl.lit(40.0), body_part=pl.lit("Head"), first_time=pl.lit(False)
    )
    row = dict(zip(FEATURES, feature_matrix(one, list(FEATURES))[0], strict=True))
    assert row["distance"] == pytest.approx(12 * 0.9144)
    assert row["angle"] == pytest.approx(2 * np.degrees(np.arctan(4 / 12)))
    assert row["header"] == 1 and row["first_time"] == 0
    assert row["header_distance"] == row["distance"]


def test_the_pipeline_matches_our_own_code(shots):
    ridge = 0.0005
    model = fit_pipeline(shots, NAMES, ridge)
    Z, _, _ = standardise(feature_matrix(shots, NAMES))
    ours, _ = newton(Z, shots["goal"].to_numpy(), ridge)
    assert np.abs(ours.coef - model["curve"].coef_[0]).max() < 1e-4
    assert np.abs(ours.predict(Z) - predict(model, shots)).max() < 1e-4


def test_plain_weights_give_the_same_chances(shots):
    model = fit_pipeline(shots, NAMES, 0.0005)
    intercept, coef = plain_weights(model)
    by_hand = sigmoid(intercept + feature_matrix(shots, NAMES) @ coef)
    assert by_hand == pytest.approx(predict(model, shots), abs=1e-9)


def test_the_pipeline_standardises_with_training_shots_only(shots):
    model = fit_pipeline(shots, NAMES, 0.0005)
    before = model["standardise"].mean_.copy()
    predict(model, shots.with_columns(x=pl.lit(119.0)))
    assert (model["standardise"].mean_ == before).all()
