import json
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from shotlab import teams
from shotlab.data.splits import ROOT
from shotlab.evaluation.bootstrap import totals
from shotlab.evaluation.metrics import mae, r_squared, rmse


def made_up_season(seed: int = 0) -> pl.DataFrame:
    """20 teams, 200 matches. Goals are drawn from the chances, so the chances are exactly right."""
    rng = np.random.default_rng(seed)
    strength = rng.uniform(0.6, 2.0, 20)
    rows = []
    for match in range(200):
        for team in rng.choice(20, 2, replace=False):
            shots = int(rng.poisson(12))
            chance = np.clip(rng.exponential(0.08 * strength[team], shots), 0, 0.9)
            rows.append(
                {
                    "match_id": match,
                    "match_date": date(2015, 8, 1) + timedelta(days=match),
                    "competition": "Made up",
                    "team": f"Team {team}",
                    "shots": shots,
                    "goals": int((rng.random(shots) < chance).sum()),
                    "v0": float(chance.sum()) + float(rng.normal(0, 0.3)),
                    "statsbomb": float(chance.sum()),
                    "noise": float((chance * (1 - chance)).sum()),
                }
            )
    return pl.DataFrame(rows)


def test_goal_scores_match_a_hand_calculation():
    predicted, goals = [1, 1, 2], [0, 1, 5]
    assert mae(predicted, goals) == pytest.approx(4 / 3)
    assert rmse(predicted, goals) == pytest.approx((10 / 3) ** 0.5)
    assert r_squared([2, 2, 2], goals) == pytest.approx(0)
    assert r_squared(goals, goals) == 1


def test_explained_from_sums_agrees_with_the_direct_formula():
    predicted, y = np.array([1.0, 1.5, 2, 0]), np.array([0, 2, 3, 0])
    sums = totals(None, (predicted - y) ** 2, y, y**2, np.ones(4)).sum(axis=0)
    assert teams.explained(sums)[0] == pytest.approx(r_squared(predicted, y))


def test_each_match_is_in_one_half_only():
    season = made_up_season()
    halves = teams.halves(season)
    assert halves["matches"].sum() + halves["matches_next"].sum() <= len(season)
    middle = season["match_date"].median()
    first = season.filter((pl.col("match_date") <= middle) & (pl.col("team") == "Team 3"))
    row = halves.filter(pl.col("team") == "Team 3")
    assert row["goals"][0] == pytest.approx(first["goals"].mean())


def test_the_noise_estimate_is_right_when_the_chances_are_right():
    season = pl.concat(made_up_season(seed) for seed in range(8))
    result = teams.how_noisy(season)
    actual = result["statsbomb_chances_as_they_are"]
    assert result["best_possible_rmse"] == pytest.approx(actual["rmse"], rel=0.04)
    assert result["best_possible_r_squared"] == pytest.approx(actual["r_squared"], abs=0.04)


def test_the_teams_page_gets_season_totals_of_our_own_chances_only():
    content = json.loads((ROOT / "app" / "data" / "teams.json").read_text(encoding="utf-8"))
    assert len(content["teams"]) == 80
    columns = {"league", "team", "matches", "shots", "goals", "chances"}
    assert all(set(team) == columns for team in content["teams"])
    assert all(36 <= team["matches"] <= 38 for team in content["teams"])
