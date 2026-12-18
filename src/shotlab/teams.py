"""Step 3: do better chances really lead to more goals? Run: uv run python -m shotlab.teams

Everything here is about teams in the four full leagues of 2015/16, all training matches. Goals are
goals from shots: penalties and own goals are left out, because our chances leave them out too.
StatsBomb's xG is used to describe teams (D-023). It never reaches our own shot model.

EXPECTED was written before the first run. "poisson_around_line" in E020 was added after a first
look: plain Poisson regression curved upwards too fast for teams with many chances.
"""

import json
from math import erf, exp

import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestClassifier

from shotlab.data.download import MATCHES_PATH
from shotlab.data.load import load_benchmark, load_shots
from shotlab.data.splits import ROOT
from shotlab.evaluation.bootstrap import REPEATS, bootstrap, interval, totals
from shotlab.evaluation.folds import match_folds
from shotlab.evaluation.metrics import mae, r_squared, rmse
from shotlab.evaluation.tracking import record
from shotlab.explore import rounded
from shotlab.features.shot import feature_matrix
from shotlab.models.v0 import out_of_fold
from shotlab.scratch.linear import (
    gradient_descent,
    largest_safe_rate,
    least_squares,
    poisson_regression,
    standardise,
)
from shotlab.scratch.logistic import newton

# The Teams page shows the live version (D-024). Its kind, clues and settings are read from the
# published model.
LIVE = "v3"
LIVE_MODEL = json.loads((ROOT / "app" / "data" / f"{LIVE}.json").read_text(encoding="utf-8"))
LIVE_FEATURES = LIVE_MODEL.get("features") or list(LIVE_MODEL["weights"])

LEAGUES = ["Premier League", "La Liga", "Serie A", "Ligue 1"]
SEASON = "2015/2016"
FOLDS, SEED = 5, 0
# Two clubs are spelled differently in some event files than in the match list.
SAME_CLUB = {"Caen": "Stade Malherbe Caen", "Marseille": "Olympique de Marseille"}
# What each line may look at. v0 and statsbomb are expected goals, added up per team and match.
INPUTS = {
    "shots": ["shots"],
    "v0 chances": ["v0"],
    "StatsBomb chances": ["statsbomb"],
    "shots and StatsBomb chances": ["shots", "statsbomb"],
}

EXPECTED = {
    "E015": "About 0.1 goals per extra shot. On unseen matches shots explain about 10% of the "
    "ups and downs in goals, v0's chances about 15%, StatsBomb's about 30%.",
    "E016": "Even perfect probabilities would explain less than 40%, and miss by about 1 goal.",
    "E017": "StatsBomb's chances predict the second half of the season best, shots worst. With "
    "80 teams the differences are not certain.",
    "E020": "Poisson and the straight line miss by the same amount on average, but Poisson is much "
    "closer on how often a team scores 0, 1, 2 or 3 goals.",
}


def live_chances(train: pl.DataFrame, folds: np.ndarray) -> np.ndarray:
    """The live version's chances for every training shot, from fits that never saw its match."""
    X, goal = feature_matrix(train, LIVE_FEATURES), train["goal"].to_numpy()
    p = np.empty(len(goal))
    if LIVE_MODEL.get("kind") == "forest":
        settings = dict(LIVE_MODEL["settings"])
        trees, seed = settings.pop("trees"), settings.pop("seed")
        for k in range(FOLDS):
            forest = RandomForestClassifier(trees, random_state=seed, n_jobs=-1, **settings)
            forest.fit(X[folds != k], goal[folds != k])
            p[folds == k] = forest.predict_proba(X[folds == k])[:, 1]
        return p
    for k in range(FOLDS):
        Z, centre, spread = standardise(X[folds != k])
        curve, _ = newton(Z, goal[folds != k], 1e-4)
        p[folds == k] = curve.predict((X[folds == k] - centre) / spread)
    return p


def team_matches() -> pl.DataFrame:
    """One row per team and match: shots, goals and expected goals. Teams without a shot get 0.

    v0's and the live version's expected goals come from fits that never saw the match.
    """
    train = load_shots("train")
    x, y, goal = (train[c].to_numpy() for c in ("x", "y", "goal"))
    folds = match_folds(train["match_id"].to_numpy(), FOLDS, SEED)
    benchmark = load_benchmark("train")
    assert benchmark["shot_id"].equals(train["shot_id"])
    sums = (
        train.with_columns(
            pl.Series("v0", out_of_fold(x, y, goal, folds, 2.5, 100)),
            pl.Series("live", live_chances(train, folds)),
            benchmark["statsbomb_xg"],
        )
        .with_columns((pl.col("statsbomb_xg") * (1 - pl.col("statsbomb_xg"))).alias("noise"))
        .with_columns((pl.col("v0") * (1 - pl.col("v0"))).alias("v0_noise"))
        .with_columns((pl.col("live") * (1 - pl.col("live"))).alias("live_noise"))
        .with_columns(pl.col("team").replace(SAME_CLUB))
        .group_by("match_id", "team")
        .agg(
            pl.len().alias("shots"),
            pl.col("goal").sum().alias("goals"),
            pl.col("v0", "live").sum(),
            pl.col("statsbomb_xg").sum().alias("statsbomb"),
            pl.col("noise", "v0_noise", "live_noise").sum(),
        )
    )
    matches = pl.read_parquet(MATCHES_PATH).filter(
        (pl.col("split") == "train")
        & (pl.col("season") == SEASON)
        & pl.col("competition").is_in(LEAGUES)
    )
    sides = pl.concat(
        matches.select("match_id", "match_date", "competition", pl.col(side).alias("team"))
        for side in ("home_team", "away_team")
    )
    table = sides.join(sums, on=["match_id", "team"], how="left", coalesce=True)
    inside = sums.filter(pl.col("match_id").is_in(matches["match_id"].to_list()))
    if table["shots"].count() != len(inside):
        raise ValueError("Some shots belong to a team that is not in the match list.")
    return table.with_columns(
        pl.col(
            "shots", "goals", "v0", "live", "statsbomb", "noise", "v0_noise", "live_noise"
        ).fill_null(0)
    ).sort("match_date", "match_id", "team")


def unseen(table: pl.DataFrame, columns: list[str], fit=least_squares) -> np.ndarray:
    """Predict every team-match with a line fitted on other matches."""
    X, y = table.select(columns).to_numpy().astype(float), table["goals"].to_numpy()
    folds = match_folds(table["match_id"].to_numpy(), FOLDS, SEED)
    predicted = np.empty(len(y))
    for k in range(FOLDS):
        predicted[folds == k] = fit(X[folds != k], y[folds != k]).predict(X[folds == k])
    return predicted


def explained(sums: np.ndarray) -> np.ndarray:
    """R squared from the sums of: squared miss, goals, goals squared, rows."""
    miss, y, yy, n = np.atleast_2d(sums).T
    return 1 - miss / (yy - y**2 / n)


def one_match(table: pl.DataFrame) -> dict:
    """E015: goals in a match from shots or from chances."""
    y, matches = table["goals"].to_numpy(), table["match_id"].to_numpy()
    results, misses = {}, {}
    for name, columns in INPUTS.items():
        X = table.select(columns).to_numpy().astype(float)
        line, predicted = least_squares(X, y), unseen(table, columns)
        misses[name] = (predicted - y) ** 2
        sums = totals(matches, misses[name], y, y**2, np.ones(len(y)))
        low, high = interval(bootstrap(sums, explained, seed=SEED))
        results[name] = {
            "intercept": line.intercept,
            "goals_per_unit": dict(zip(columns, line.coef.tolist(), strict=True)),
            "mae": mae(predicted, y),
            "rmse": rmse(predicted, y),
            "r_squared": {"value": r_squared(predicted, y), "low": low, "high": high},
        }
    gains = {}
    for better, than in [
        ("v0 chances", "shots"),
        ("StatsBomb chances", "v0 chances"),
        ("shots and StatsBomb chances", "StatsBomb chances"),
    ]:
        sums = totals(matches, misses[better], misses[than], y, y**2, np.ones(len(y)))

        def gain(s: np.ndarray) -> np.ndarray:
            s = np.atleast_2d(s)
            return (s[:, 1] - s[:, 0]) / (s[:, 3] - s[:, 2] ** 2 / s[:, 4])

        low, high = interval(bootstrap(sums, gain, seed=SEED))
        value = float(gain(sums.sum(axis=0))[0])
        gains[f"{better} over {than}"] = {"value": value, "low": low, "high": high}
    return {
        "team_matches": len(y),
        "average_goals": y.mean(),
        "average_shots": table["shots"].mean(),
        "rmse_of_always_the_average": float(y.std()),
        "lines": results,
        "gain_in_r_squared": gains,
        "walking_downhill": walking_downhill(table),
    }


def walking_downhill(table: pl.DataFrame) -> dict:
    """The line for shots again, found step by step with different learning rates."""
    y, raw = table["goals"].to_numpy(), table.select("shots").to_numpy().astype(float)
    answer = {}
    for name, X in [("raw shots", raw), ("standardised shots", standardise(raw)[0])]:
        limit, best = largest_safe_rate(X), least_squares(X, y)
        lowest = np.mean((best.predict(X) - y) ** 2)
        tries = []
        for share in [0.01, 0.1, 0.5, 0.95, 1.05]:
            with np.errstate(over="ignore", invalid="ignore"):  # 1.05 is meant to explode
                line, history = gradient_descent(X, y, rate=share * limit, steps=5000)
            close = np.flatnonzero(history < lowest * 1.000001)
            settled = bool(len(close)) and np.isfinite(history[-1])
            tries.append(
                {
                    "share_of_limit": share,
                    "rate": share * limit,
                    "steps_needed": int(close[0]) if settled else None,
                    "slope_after_5000": float(line.coef[0]) if np.isfinite(line.coef[0]) else None,
                }
            )
        answer[name] = {"largest_safe_rate": limit, "exact_slope": best.coef[0], "tries": tries}
    return answer


def how_noisy(table: pl.DataFrame) -> dict:
    """E016: how well could anyone do? Pretend that StatsBomb's chances are exactly right.

    Then goals still vary: a shot with chance p has variance p (1 - p). Add that up over the shots.
    """
    y, chance = table["goals"].to_numpy(), table["statsbomb"].to_numpy()
    unavoidable = float(table["noise"].mean())
    spread_of_chances = float(chance.var())
    perfect = spread_of_chances / (spread_of_chances + unavoidable)
    return {
        "variance_of_goals": float(y.var()),
        "variance_of_chances": spread_of_chances,
        "unavoidable_variance": unavoidable,
        "best_possible_rmse": unavoidable**0.5,
        "best_possible_r_squared": perfect,
        "statsbomb_chances_as_they_are": {
            "rmse": rmse(chance, y),
            "r_squared": r_squared(chance, y),
        },
    }


def halves(table: pl.DataFrame) -> pl.DataFrame:
    """Per team: averages per match in the first and second half of its league's season.

    The league is cut at a date, so that both teams of a match are always in the same half.
    """
    middle = pl.col("match_date").median().over("competition")
    parts = table.with_columns((pl.col("match_date") <= middle).alias("first"))
    columns = ["goals", "shots", "v0", "statsbomb"]
    averages = parts.group_by("competition", "team", "first").agg(
        pl.len().alias("matches"), *(pl.col(c).mean() for c in columns)
    )
    return (
        averages.filter(pl.col("first"))
        .join(averages.filter(~pl.col("first")), on=["competition", "team"], suffix="_next")
        .sort("competition", "team")
    )


def next_half(table: pl.DataFrame) -> dict:
    """E017: which first-half number says most about second-half goals?"""
    teams = halves(table)
    y = teams["goals_next"].to_numpy()
    names = {
        "goals": "goals",
        "shots": "shots",
        "v0 chances": "v0",
        "StatsBomb chances": "statsbomb",
    }

    def compare(rows: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Correlation of every column with the target, for one drawn set of teams."""
        a, b = rows - rows.mean(axis=0), target - target.mean()
        return (a * b[:, None]).sum(axis=0) / np.sqrt((a**2).sum(axis=0) * (b**2).sum())

    def study(keep: np.ndarray) -> dict:
        X, target = teams.select(names.values()).to_numpy()[keep], y[keep]
        rng, n = np.random.default_rng(SEED), len(target)
        draws = np.empty((REPEATS, X.shape[1]))
        for i in range(REPEATS):
            rows = rng.integers(0, n, n)
            draws[i] = compare(X[rows], target[rows])
        point = compare(X, target)
        result = {"teams": n}
        for j, name in enumerate(names):
            low, high = interval(draws[:, j])
            result[name] = {"correlation": {"value": point[j], "low": low, "high": high}}
            if name == "goals":
                continue
            low, high = interval(draws[:, j] - draws[:, 0])
            lead = {"value": point[j] - point[0], "low": low, "high": high}
            result[name]["lead_over_goals"] = lead
        return result

    giants = teams["team"].is_in(GIANTS).to_numpy()
    if giants.sum() != len(GIANTS):
        raise ValueError("A team in GIANTS was not found.")
    everyone = np.ones(len(y), dtype=bool)
    lines = {}
    for name, column in names.items():
        X = teams.select(column).to_numpy()
        left_out = np.empty(len(y))
        for i in range(len(y)):
            rest = np.arange(len(y)) != i
            left_out[i] = least_squares(X[rest], y[rest]).predict(X[i : i + 1])[0]
        lines[name] = {"mae": mae(left_out, y), "rmse": rmse(left_out, y)}
    return {
        "matches_per_half": [int(teams["matches"].min()), int(teams["matches"].max())],
        "all_teams": study(everyone),
        "without_giants": {"left_out": GIANTS, **study(~giants)},
        "miss_on_a_team_left_out": lines,
        "miss_of_always_the_average": {"rmse": float(y.std())},
    }


# The three clubs far ahead of their leagues in goals. Chosen before looking at any result.
GIANTS = ["Barcelona", "Real Madrid", "Paris Saint-Germain"]


def counts(table: pl.DataFrame) -> dict:
    """E020: how often does a team score 0, 1, 2, 3, or 4 and more goals?"""
    y, columns = table["goals"].to_numpy(), ["statsbomb"]
    straight, curved = unseen(table, columns), unseen(table, columns, fit=poisson_regression)
    expected = np.exp(curved)
    spread = rmse(straight, y)

    def bell(limit: float) -> np.ndarray:
        """Share of a bell curve around the straight line that lies below `limit`."""
        z = (limit - straight) / (spread * 2**0.5)
        return 0.5 * (1 + np.vectorize(erf)(z))

    rows, factorial = [], 1.0
    for goals in range(4):
        factorial *= max(goals, 1)

        def poisson(average: np.ndarray, goals=goals, factorial=factorial) -> float:
            return float((np.exp(-average) * average**goals / factorial).mean())

        rows.append(
            {
                "goals": str(goals),
                "really": float((y == goals).mean()),
                "line_with_bell": float((bell(goals + 0.5) - bell(goals - 0.5)).mean()),
                "poisson": poisson(expected),
                "poisson_around_line": poisson(straight),
            }
        )
    last = {"goals": "4 or more", "really": float((y >= 4).mean())}
    last["line_with_bell"] = float((1 - bell(3.5)).mean())
    for name in ["poisson", "poisson_around_line"]:
        last[name] = 1 - sum(row[name] for row in rows)
    model = poisson_regression(table.select(columns).to_numpy(), y)
    return {
        "rmse": {"straight_line": rmse(straight, y), "poisson": rmse(expected, y)},
        "goals_multiply_by_per_extra_chance": exp(model.coef[0]),
        "how_often": [*rows, last],
        "bell_below_zero_goals": float(bell(-0.5).mean()),
        "lowest_straight_line": float(straight.min()),
    }


def export(table: pl.DataFrame) -> None:
    """Season totals per team for the Teams page: the live version's chances, never StatsBomb's.

    If the chances were right, luck alone would give a team with C chances a variance of about
    noise_per_chance * C goals. The page draws its band from that.
    """
    share = round(table["live_noise"].sum() / table["live"].sum(), 3)
    season = (
        table.group_by("competition", "team")
        .agg(pl.len().alias("matches"), *(pl.col(c).sum() for c in ("shots", "goals", "live")))
        .sort("competition", "team")
    )
    rows = [
        {**row, "chances": round(row["chances"], 1)}
        for row in season.rename({"competition": "league", "live": "chances"}).to_dicts()
    ]
    content = {
        "season": "2015/16",
        "version": LIVE,
        "leagues": LEAGUES,
        "noise_per_chance": share,
        "goals": int(table["goals"].sum()),
        "expected": round(float(table["live"].sum()), 1),
        "teams": rows,
    }
    path = ROOT / "app" / "data" / "teams.json"
    path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8", newline="\n")


def shown(result: dict, digits: int = 2) -> str:
    return " ".join(
        [
            f"{result['value']:.{digits}f}",
            f"({result['low']:.{digits}f} to {result['high']:.{digits}f})",
        ]
    )


def main() -> None:
    table = team_matches()
    common = {"seed": str(SEED)}

    one = one_match(table)
    lines = one["lines"]
    record(
        "E015",
        rounded(one, 5),
        **common,
        expected_result=EXPECTED["E015"],
        features="shots or expected goals per team and match",
        model="least squares",
        parameters="5 folds of whole matches",
        metrics="R squared on unseen matches: "
        + ", ".join(f"{name} {shown(r['r_squared'])}" for name, r in lines.items()),
        conclusion="See D-023 and D-024.",
    )
    noise = how_noisy(table)
    record(
        "E016",
        rounded(noise, 5),
        **common,
        expected_result=EXPECTED["E016"],
        features="StatsBomb xG",
        model="none",
        parameters="pretend that StatsBomb xG is exactly right",
        metrics=f"best possible R squared {noise['best_possible_r_squared']:.2f}, "
        f"best possible RMSE {noise['best_possible_rmse']:.2f}",
        conclusion="Most of what is left is luck, not a missing feature.",
    )
    half = next_half(table)
    leads = {n: r for n, r in half["all_teams"].items() if isinstance(r, dict)}
    record(
        "E017",
        rounded(half, 5),
        **common,
        expected_result=EXPECTED["E017"],
        features="first-half averages per team",
        model="least squares",
        parameters="80 teams, 2000 redraws of teams",
        metrics="correlation with second-half goals: "
        + ", ".join(f"{name} {shown(r['correlation'])}" for name, r in leads.items()),
        conclusion="See D-025.",
    )
    poisson = counts(table)
    record(
        "E020",
        rounded(poisson, 5),
        **common,
        expected_result=EXPECTED["E020"],
        features="StatsBomb xG per team and match",
        model="Poisson regression against least squares",
        parameters="5 folds of whole matches",
        metrics=f"RMSE {poisson['rmse']['straight_line']:.4f} straight line, "
        f"{poisson['rmse']['poisson']:.4f} Poisson",
        conclusion="The line gives the better average, Poisson the better chances of 0 to 4 goals.",
    )
    export(table)


if __name__ == "__main__":
    main()
