import numpy as np
import polars as pl
import pytest

from shotlab import explore


def test_random_noise_is_rarely_significant_and_a_real_pattern_always_is():
    rng = np.random.default_rng(0)
    goal = (rng.random(5000) < 0.1).astype(int)
    noise = [explore.p_value(rng.normal(size=5000), goal) for _ in range(400)]
    assert 0.02 < np.mean(np.array(noise) < 0.05) < 0.08
    assert explore.p_value(goal + rng.normal(size=5000), goal) < 1e-10


def test_same_place_comparison_finds_a_gap_that_the_overall_rates_hide():
    # Invented: from 8 units feet score 40% and headers 20%, from 25 units feet score 4%.
    # Headers come only from close, so overall the two look alike.
    rng = np.random.default_rng(1)
    rows = []
    for back, kind, n, rate in [(8, "foot", 2000, 0.4), (8, "head", 4000, 0.2)]:
        rows.append((back, kind, n, rate))
    rows.append((25, "foot", 2500, 0.04))
    parts = [
        pl.DataFrame(
            {
                "x": np.full(n, 120.0 - back),
                "y": np.full(n, 41.0),
                "kind": [kind] * n,
                "goal": (np.arange(n) < n * rate).astype(int),
                "match_id": rng.integers(0, 200, n),
                "metres": np.full(n, back * 0.9144),
                "shot_type": ["Open Play"] * n,
            }
        )
        for back, kind, n, rate in rows
    ]
    result = explore.headers_or_feet(pl.concat(parts))
    assert abs(result["overall_headers_minus_feet"]["value"]) < 0.01
    same = result["same_place"]
    assert same["headers"]["value"] == pytest.approx(0.2)
    assert same["feet from the same squares"]["value"] == pytest.approx(0.4)
    assert same["difference"]["low"] > 0.15


@pytest.mark.filterwarnings("ignore:invalid value")  # two players give some empty redraws
def test_first_and_next_uses_the_right_shots():
    # Player 1 scores all of the first 50 and none of the next 50. Shots after 100 are ignored.
    ids = [1] * 120 + [2] * 100 + [3] * 99
    value = np.array([1] * 50 + [0] * 50 + [1] * 20 + [0] * 50 + [1] * 50 + [1] * 99, dtype=float)
    result = explore.first_and_next(pl.DataFrame({"player_id": ids}), value)
    assert result["players"] == 2
    assert result["pairs_without_names"] == [[1, 0], [0, 1]]
    assert result["correlation"]["value"] == pytest.approx(-1)


def test_luck_alone_agrees_with_theory():
    row = next(r for r in explore.luck_alone() if r["shots"] == 1000)
    assert row["low"] == pytest.approx(0.10 - 1.96 * np.sqrt(0.09 / 1000), abs=0.002)
    assert row["better_striker_ahead"] > 0.97
