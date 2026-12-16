import numpy as np
import pytest

from shotlab.evaluation.bootstrap import bootstrap, interval, mean_interval, ratio, totals


def test_totals_add_up_each_match():
    table = totals(np.array([7, 7, 9]), [1, 0, 1], [1, 1, 1])
    assert table.tolist() == [[1, 2], [1, 1]]


def test_interval_width_matches_the_textbook_formula():
    # For independent shots, theory says the standard error is sqrt(p (1 - p) / n).
    goals = np.zeros(4000)
    goals[:400] = 1
    result = mean_interval(goals, None)
    expected = 1.96 * np.sqrt(0.1 * 0.9 / 4000)
    assert result["value"] == 0.1
    assert (result["high"] - result["low"]) / 2 == pytest.approx(expected, rel=0.06)


def test_copied_shots_fool_the_shot_bootstrap_but_not_the_match_bootstrap():
    # 100 matches in which all 25 shots are the same shot: really 100 facts, not 2,500.
    outcome = np.random.default_rng(1).integers(0, 2, 100)
    shots, matches = np.repeat(outcome, 25), np.repeat(np.arange(100), 25)

    def width(groups):
        result = mean_interval(shots, groups)
        return result["high"] - result["low"]

    assert width(matches) / width(None) == pytest.approx(5, rel=0.12)  # sqrt(25)


def test_the_interval_contains_the_truth_about_95_percent_of_the_time():
    rng = np.random.default_rng(2)
    hits = 0
    for _ in range(300):
        table = totals(None, rng.random(400) < 0.2, np.ones(400))
        low, high = interval(bootstrap(table, ratio, repeats=400, seed=int(rng.integers(1e9))))
        hits += low <= 0.2 <= high
    assert 0.90 <= hits / 300 <= 0.985


def test_the_same_seed_gives_the_same_interval():
    values, groups = np.arange(50.0), np.repeat(np.arange(10), 5)
    assert mean_interval(values, groups) == mean_interval(values, groups)
