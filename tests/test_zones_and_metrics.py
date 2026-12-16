import math

import numpy as np
import pytest

from shotlab.evaluation.folds import match_folds
from shotlab.evaluation.metrics import brier, log_loss
from shotlab.models.zones import ZoneModel, square_sizes


def test_brier_matches_the_hand_calculation_from_step_0():
    careful = [0.45, 0.20, 0.03, 0.35, 0.05]
    assert brier(careful, [1, 0, 0, 0, 0]) == pytest.approx(0.09368)


def test_log_loss_matches_a_hand_calculation():
    assert log_loss([0.5, 0.2], [1, 0]) == pytest.approx(-(math.log(0.5) + math.log(0.8)) / 2)
    assert math.isfinite(log_loss([0.0], [1]))


def test_rates_match_a_hand_calculation():
    # Two shots in one 40-unit square, one goal. The average of all shots is 0.5.
    model = ZoneModel(smallest=40, strength=2).fit([110, 100], [40, 50], [1, 0])
    assert model.predict([105], [45])[0] == pytest.approx((1 + 2 * 0.5) / (2 + 2))


def test_an_empty_square_repeats_its_parent():
    x, y, goal = np.array([119, 119, 119]), np.array([41, 41, 41]), np.array([1, 1, 0])
    coarse = ZoneModel(smallest=40, strength=1).fit(x, y, goal)
    fine = ZoneModel(smallest=10, strength=1).fit(x, y, goal)
    assert fine.predict([85], [75]) == pytest.approx(coarse.predict([85], [75]))


def test_left_and_right_are_mirror_images():
    model = ZoneModel(smallest=5, strength=3).fit([110, 112], [30, 41], [1, 0])
    assert model.predict([110], [30]) == model.predict([110], [50])


def test_every_rate_is_a_probability_and_the_whole_pitch_is_covered():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 120, 500), rng.uniform(0, 80, 500)
    model = ZoneModel(smallest=2.5, strength=1).fit(x, y, rng.integers(0, 2, 500))
    corners = model.predict([0, 0, 120, 120], [0, 80, 0, 80])
    assert ((model.rates > 0) & (model.rates < 1)).all()
    assert len(corners) == 4


def test_square_sizes_must_nest():
    assert square_sizes(10) == [40, 20, 10]
    with pytest.raises(ValueError):
        square_sizes(7)


def test_folds_never_split_a_match():
    match_ids = np.repeat(np.arange(50), 20)
    folds = match_folds(match_ids, folds=5, seed=1)
    assert all(len(set(folds[match_ids == m])) == 1 for m in range(50))
    assert set(np.bincount(folds)) == {200}
