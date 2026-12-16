"""Step 2: which patterns in the shots are real? Run: uv run python -m shotlab.explore

EXPECTED was written before the first run. E013 and the overall difference in E009 were added after
a first look, and say so. Validation shots are used twice here: to put an interval
on v0's score (E008) and to check whether shots changed over the years (E010). Nothing is chosen
or tuned on them.
"""

import json
from math import erfc, sqrt

import numpy as np
import polars as pl

from shotlab.data.download import DATA_DIR, MATCHES_PATH
from shotlab.data.load import load_benchmark, load_shots
from shotlab.data.splits import ROOT
from shotlab.evaluation.bootstrap import bootstrap, interval, mean_interval, totals
from shotlab.evaluation.metrics import losses
from shotlab.evaluation.tracking import record
from shotlab.features.geometry import ZONES, goal_angle, metres, zone_index
from shotlab.models.zones import ZoneModel, square_index

SEED = 0
DISTANCE_BANDS = [0, 5, 8, 11, 14, 17, 20, 25, 30, np.inf]
ANGLE_BANDS = [0, 10, 15, 20, 25, 30, 40, 60, 180.1]
SQUARE, ENOUGH = 5.0, 20  # for comparing headers and feet from the same place
HALF = 50  # shots in each half of a striker's record

EXPECTED = {
    "E007": "Goal rate falls steadily with distance: above 30% inside 5 m, below 5% beyond 25 m. "
    "A wider view of the goal is better, also at the same distance. Headers look as good as feet.",
    "E008": "Match intervals are 10-20% wider than shot intervals for the goal rate. No interval "
    "includes zero for v0 against the average, or for StatsBomb against v0.",
    "E009": "Headers and feet look similar overall. From the same place, headers go in about half "
    "as often.",
    "E010": "Later shots are taken about 1 m closer. From the same place the goal rate is "
    "unchanged; E004 already showed that v0's total is within 2%.",
    "E011": "Hundreds of shots. The first 50 shots say little about the next 50: correlation "
    "below 0.3.",
    "E012": "About 5 of 100 random features look significant, and none after Bonferroni.",
    "E013": "Written after E011: part of that correlation is where players shoot from, so it "
    "drops once v0's expected goals are taken away.",
    "E014": "Written before this run: squares with few shots get a narrow interval, because they "
    "copy the area around them. So the interval cannot replace the 30-shot rule (D-015).",
}


def prepare(split: str) -> pl.DataFrame:
    shots = load_shots(split)
    x, y = shots["x"].to_numpy(), shots["y"].to_numpy()
    kind = (
        pl.when(pl.col("body_part") == "Head")
        .then(pl.lit("head"))
        .when(pl.col("body_part").str.ends_with("Foot"))
        .then(pl.lit("foot"))
        .otherwise(pl.lit("other"))
    )
    matches = pl.read_parquet(MATCHES_PATH).select(
        "match_id", "competition", "season", "home_team", "away_team"
    )
    return shots.with_columns(
        kind.alias("kind"),
        pl.Series("metres", metres(x, y)),
        pl.Series("angle", goal_angle(x, y)),
        pl.Series("zone", zone_index(x, y)),
        pl.col("freeze_frame").list.len().alias("visible"),
    ).join(matches, on="match_id", how="left", maintain_order="left")


def rounded(value, digits: int = 4):
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [rounded(v, digits) for v in value]
    return round(float(value), digits) if isinstance(value, float | np.floating) else value


def goal_rate(shots: pl.DataFrame) -> dict:
    """Shots, goals and goal rate, with an interval from redrawing whole matches."""
    result = mean_interval(shots["goal"].to_numpy(), shots["match_id"].to_numpy(), seed=SEED)
    return {"shots": len(shots), "goals": int(shots["goal"].sum()), **result}


def in_bands(shots: pl.DataFrame, column: str, edges: list[float], fewest: int = 30) -> list[dict]:
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        group = shots.filter((pl.col(column) >= low) & (pl.col(column) < high))
        if len(group) >= fewest:
            band = {"from": low, "to": None if high == np.inf else high}
            rows.append({**band, "middle": float(group[column].median()), **goal_rate(group)})
    return rows


def patterns(train: pl.DataFrame) -> dict:
    """E007: goal rate by distance, angle and body part."""
    same_distance = train.filter(pl.col("metres").is_between(10, 14) & (pl.col("kind") == "foot"))
    return {
        "all": goal_rate(train),
        "by_kind": {k: goal_rate(train.filter(pl.col("kind") == k)) for k in KINDS},
        "by_distance": in_bands(train, "metres", DISTANCE_BANDS),
        "by_angle": in_bands(train, "angle", ANGLE_BANDS),
        "feet_10_to_14_m_by_angle": in_bands(same_distance, "angle", [0, 15, 20, 25, 30, 40]),
    }


KINDS = ["foot", "head", "other"]


def both_intervals(values: np.ndarray, matches: np.ndarray) -> dict:
    by_shot = mean_interval(values, None, seed=SEED)
    by_match = mean_interval(values, matches, seed=SEED)
    wider = (by_match["high"] - by_match["low"]) / (by_shot["high"] - by_shot["low"])
    return {"by_shot": by_shot, "by_match": by_match, "match_interval_times_wider": wider}


def shots_or_matches(train: pl.DataFrame, validation: pl.DataFrame) -> dict:
    """E008: the same numbers with shots redrawn and with matches redrawn."""
    matches = train["match_id"].to_numpy()
    goal, seen = validation["goal"].to_numpy(), validation["match_id"].to_numpy()
    v0 = losses(v0_model(train).predict(validation["x"], validation["y"]), goal)
    average = losses(np.full(len(goal), train["goal"].mean()), goal)
    benchmark = load_benchmark("validation")
    assert benchmark["shot_id"].equals(validation["shot_id"])
    statsbomb = losses(benchmark["statsbomb_xg"].to_numpy(), goal)
    return {
        "train": {
            "goal rate": both_intervals(train["goal"].to_numpy(), matches),
            "share of headers": both_intervals((train["kind"] == "head").to_numpy(), matches),
            "average distance in metres": both_intervals(train["metres"].to_numpy(), matches),
            "share taken by Barcelona": both_intervals(
                (train["team"] == "Barcelona").to_numpy(), matches
            ),
        },
        "validation log loss": {
            "average rate": both_intervals(average, seen),
            "v0": both_intervals(v0, seen),
            "statsbomb": both_intervals(statsbomb, seen),
            "lead of v0 over the average": both_intervals(average - v0, seen),
            "lead of statsbomb over v0": both_intervals(v0 - statsbomb, seen),
        },
    }


def v0_model(train: pl.DataFrame) -> ZoneModel:
    return ZoneModel(2.5, 100).fit(train["x"], train["y"], train["goal"])


def headers_or_feet(train: pl.DataFrame) -> dict:
    """E009: compare headers with feet, first overall and then from the same squares.

    Open play only, because nobody heads a direct free kick. "Same place" asks: if feet had shot
    from the squares where the headers were taken, how often would they have scored?
    """
    play = train.filter((pl.col("shot_type") == "Open Play") & (pl.col("kind") != "other"))
    row, column = square_index(play["x"].to_numpy(), play["y"].to_numpy(), SQUARE)
    _, square = np.unique(row * 100 + column, return_inverse=True)
    head, goal = (play["kind"] == "head").to_numpy(), play["goal"].to_numpy()
    usable = (np.bincount(square, head) >= ENOUGH) & (np.bincount(square, ~head) >= ENOUGH)
    k = int(usable.sum())
    position = np.where(usable, np.cumsum(usable) - 1, -1)[square]

    one_hot = np.zeros((len(play), k))
    inside = position >= 0
    one_hot[np.flatnonzero(inside), position[inside]] = 1
    h, g = head[:, None], goal[:, None]
    columns = np.hstack([one_hot * h, one_hot * h * g, one_hot * ~h, one_hot * ~h * g])

    def compare(sums: np.ndarray) -> np.ndarray:
        head_shots, head_goals, foot_shots, foot_goals = np.split(np.atleast_2d(sums), 4, axis=1)
        all_heads = head_shots.sum(axis=1)
        heads = head_goals.sum(axis=1) / all_heads
        feet = (head_shots * foot_goals / foot_shots).sum(axis=1) / all_heads
        return np.column_stack([heads, feet, feet - heads, heads / feet])

    table = totals(play["match_id"].to_numpy(), *columns.T)
    point, samples = compare(table.sum(axis=0))[0], bootstrap(table, compare, seed=SEED)
    names = ["headers", "feet from the same squares", "difference", "headers divided by feet"]
    same_place = {}
    for i, name in enumerate(names):
        low, high = interval(samples[:, i])
        same_place[name] = {"value": point[i], "low": low, "high": high}
    feet, heads = play.filter(pl.col("kind") == "foot"), play.filter(pl.col("kind") == "head")
    everywhere = totals(play["match_id"].to_numpy(), head, head * goal, ~head, ~head * goal)
    gaps = bootstrap(everywhere, lambda s: s[:, 1] / s[:, 0] - s[:, 3] / s[:, 2], seed=SEED)
    low, high = interval(gaps)
    gap = {"value": heads["goal"].mean() - feet["goal"].mean(), "low": low, "high": high}
    return {
        "overall": {"feet": goal_rate(feet), "headers": goal_rate(heads)},
        "overall_headers_minus_feet": gap,
        "average_metres": {"feet": feet["metres"].mean(), "headers": heads["metres"].mean()},
        "by_distance": {
            "feet": in_bands(feet, "metres", DISTANCE_BANDS),
            "headers": in_bands(heads, "metres", DISTANCE_BANDS),
        },
        "same_place": same_place,
        "squares_compared": k,
        "share_of_headers_compared": float((inside & head).sum() / head.sum()),
    }


def then_and_now(train: pl.DataFrame, validation: pl.DataFrame) -> dict:
    """E010: do shots look the same in the validation matches?"""
    model = v0_model(train)

    def describe(shots: pl.DataFrame) -> dict:
        matches = shots["match_id"].to_numpy()
        surplus = shots["goal"].to_numpy() - model.predict(shots["x"], shots["y"])
        return {
            "matches": shots["match_id"].n_unique(),
            "shots": len(shots),
            "goal rate": mean_interval(shots["goal"].to_numpy(), matches, seed=SEED),
            "metres": mean_interval(shots["metres"].to_numpy(), matches, seed=SEED),
            "share of headers": mean_interval((shots["kind"] == "head").to_numpy(), matches),
            "visible players": mean_interval(shots["visible"].to_numpy(), matches, seed=SEED),
            "goals per shot above v0": mean_interval(surplus, matches, seed=SEED),
        }

    def effect(column: str) -> float:
        """Difference of the averages, measured in standard deviations (Cohen's d)."""
        a, b = train[column].to_numpy(), validation[column].to_numpy()
        return (b.mean() - a.mean()) / sqrt((a.var() + b.var()) / 2)

    barcelona = (pl.col("home_team") == "Barcelona") | (pl.col("away_team") == "Barcelona")
    spain = pl.col("competition") == "La Liga"
    cups = ~spain & (pl.col("competition") != "1. Bundesliga")
    both = pl.concat([train, validation]).filter(spain & barcelona)
    seasons = [
        {"season": name[0], "shots": len(group), "matches": group["match_id"].n_unique()}
        | {"metres": mean_interval(group["metres"].to_numpy(), group["match_id"].to_numpy())}
        for name, group in both.group_by("season", maintain_order=True)
    ]
    return {
        "train": describe(train),
        "validation": describe(validation),
        "effect_size": {c: effect(c) for c in ["metres", "angle", "visible", "goal"]},
        "validation_groups": {
            "World Cups and Euros": describe(validation.filter(cups)),
            "Bundesliga (Leverkusen)": describe(validation.filter(~cups & ~spain)),
            "La Liga (Barcelona)": describe(validation.filter(spain)),
        },
        "like_for_like": {
            "train, La Liga with Barcelona": describe(train.filter(spain & barcelona)),
            "validation, La Liga with Barcelona": describe(validation.filter(spain & barcelona)),
        },
        "barcelona_by_season": sorted(seasons, key=lambda row: row["season"]),
    }


def luck_alone() -> list[dict]:
    """Simulated strikers: how far off is a 10% striker's record, and does a 13% one lead him?"""
    rng = np.random.default_rng(SEED)
    rows = []
    for n in [10, 25, 50, 100, 200, 500, 1000]:
        rates = rng.binomial(n, 0.10, 100_000) / n
        good, average = rng.binomial(n, 0.13, 100_000), rng.binomial(n, 0.10, 100_000)
        low, high = np.percentile(rates, [2.5, 97.5])
        ahead = float(np.mean(good > average) + 0.5 * np.mean(good == average))
        rows.append({"shots": n, "low": low, "high": high, "better_striker_ahead": ahead})
    return rows


def first_and_next(train: pl.DataFrame, value: np.ndarray) -> dict:
    """E011 and E013: each player's first 50 shots against the next 50, in date order.

    `equal_weight_shots`: how many shots until a player's own record deserves as much trust as the
    average player's. If two sets of 50 shots agree with correlation r, it is 50 (1 - r) / r.
    """
    number = pl.col("number")
    players = (
        train.select("player_id", pl.Series("value", value, dtype=pl.Float64))
        .filter(pl.len().over("player_id") >= 2 * HALF)
        .with_columns(pl.int_range(pl.len()).over("player_id").alias("number"))
        .group_by("player_id", maintain_order=True)
        .agg(
            pl.col("value").filter(number < HALF).mean().alias("first"),
            pl.col("value").filter(number.is_between(HALF, 2 * HALF - 1)).mean().alias("next"),
        )
        .sort("first", descending=True, maintain_order=True)
    )
    a, b = players["first"].to_numpy(), players["next"].to_numpy()
    n, quarter = len(players), max(1, len(players) // 4)
    samples = bootstrap(totals(None, np.ones(n), a, b, a**2, b**2, a * b), correlation, seed=SEED)
    low, high = interval(samples)
    r = float(np.corrcoef(a, b)[0, 1])

    def shots_needed(r: float) -> float | None:
        return round(HALF * (1 - r) / r) if r > 0 else None

    return {
        "players": n,
        "correlation": {"value": r, "low": low, "high": high},
        "equal_weight_shots": {
            "value": shots_needed(r),
            "low": shots_needed(high),
            "high": shots_needed(low),
        },
        "all_players": {"first": a.mean(), "next": b.mean()},
        "best_quarter": {"first": a[:quarter].mean(), "next": b[:quarter].mean()},
        "worst_quarter": {"first": a[-quarter:].mean(), "next": b[-quarter:].mean()},
        "pairs_without_names": [[float(i), float(j)] for i, j in zip(a, b, strict=True)],
    }


def how_sure_is_v0(train: pl.DataFrame, repeats: int = 500) -> dict:
    """E014: refit v0 on redrawn matches and see how far each square's number moves."""
    x, y, goal = (train[c].to_numpy() for c in ("x", "y", "goal"))
    _, which = np.unique(train["match_id"].to_numpy(), return_inverse=True)
    order = np.argsort(which, kind="stable")
    ends = np.cumsum(np.bincount(which))
    rows_of = np.split(order, ends[:-1])
    rng, fits = np.random.default_rng(SEED), []
    for _ in range(repeats):
        rows = np.concatenate([rows_of[m] for m in rng.integers(0, len(rows_of), len(rows_of))])
        fits.append(ZoneModel(2.5, 100).fit(x[rows], y[rows], goal[rows]).rates)
    low, high = np.percentile(fits, [2.5, 97.5], axis=0)
    model = v0_model(train)
    half = np.s_[: int(60 / model.smallest)]  # the attacking half only
    groups = []
    for least, most in [(0, 30), (30, 100), (100, 300), (300, np.inf)]:
        here = (model.shots[half] >= least) & (model.shots[half] < most)
        width = ((high - low) / model.rates)[half][here]
        groups.append(
            {
                "shots_from": least,
                "shots_below": None if most == np.inf else most,
                "squares": int(here.sum()),
                "median_interval_width_as_share_of_rate": float(np.median(width)),
            }
        )
    picks = pl.read_parquet(DATA_DIR / "three-chances.parquet")
    row, column = square_index(picks["x"].to_numpy(), picks["y"].to_numpy(), model.smallest)
    chances = [
        {"chance": n, "value": model.rates[i, j], "low": low[i, j], "high": high[i, j]}
        for n, i, j in zip(["close", "middle", "far"], row, column, strict=True)
    ]
    return {"by_shots_in_square": groups, "three_chances": chances}


def correlation(sums: np.ndarray) -> np.ndarray:
    n, a, b, aa, bb, ab = sums.T
    return (n * ab - a * b) / np.sqrt((n * aa - a**2) * (n * bb - b**2))


def p_value(feature: np.ndarray, goal: np.ndarray) -> float:
    """Two-sided test of "this feature has nothing to do with goals", using the correlation."""
    z = np.corrcoef(feature, goal)[0, 1] * sqrt(len(goal))
    return erfc(abs(z) / sqrt(2))


def random_features(train: pl.DataFrame, validation: pl.DataFrame) -> dict:
    """E012: test 100 columns of pure noise, then give the winners a second chance."""
    rng = np.random.default_rng(SEED)
    goal, later = train["goal"].to_numpy(), validation["goal"].to_numpy()
    values = [p_value(rng.normal(size=len(goal)), goal) for _ in range(100)]
    again = [p_value(rng.normal(size=len(later)), later) for _ in range(100)]
    winners = [i for i, p in enumerate(values) if p < 0.05]
    return {
        "p_values": values,
        "below_0.05": len(winners),
        "smallest": min(values),
        "below_0.0005_bonferroni": sum(p < 0.05 / 100 for p in values),
        "winners_that_win_again_on_validation": sum(again[i] < 0.05 for i in winners),
        "real_distance_p_value": p_value(train["metres"].to_numpy(), goal),
    }


def percent(result: dict, digits: int = 1) -> str:
    low, high = result["low"] * 100, result["high"] * 100
    return f"{result['value'] * 100:.{digits}f}% ({low:.{digits}f} to {high:.{digits}f})"


def plain(result: dict) -> str:
    return f"{result['value']:.4f} ({result['low']:.4f} to {result['high']:.4f})"


def export(train: pl.DataFrame, headers: dict) -> None:
    """Counts and rates for the Explore page. Nothing about any single shot."""
    groups = {
        "all": train,
        "foot": train.filter(pl.col("kind") == "foot"),
        "head": train.filter(pl.col("kind") == "head"),
    }
    zones = []
    for i, zone in enumerate(ZONES):
        rates = {}
        for name, shots in groups.items():
            here = shots.filter(pl.col("zone") == i)
            rates[name] = goal_rate(here) if len(here) else {"shots": 0, "goals": 0}
        zones.append({"name": zone.name, "back": zone.back, "side": zone.side, **rates})
    content = {
        "matches": train["match_id"].n_unique(),
        "total": {name: goal_rate(shots) for name, shots in groups.items()},
        "zones": zones,
        "by_distance": headers["by_distance"],
        "open_play": {
            **headers["overall"],
            "metres": headers["average_metres"],
            "same_place": headers["same_place"]["feet from the same squares"],
        },
    }
    path = ROOT / "app" / "data" / "explore.json"
    text = json.dumps(rounded(content), indent=1)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    train, validation = prepare("train"), prepare("validation")

    def save(run_id: str, details: dict, metrics: str, conclusion: str, **more: str) -> None:
        fields = {"features": "-", "model": "none", "parameters": "2000 redraws", "seed": str(SEED)}
        record(
            run_id,
            rounded(details, 5),
            **{**fields, **more},
            expected_result=EXPECTED[run_id],
            metrics=metrics,
            conclusion=conclusion,
        )

    found = patterns(train)
    near, far = found["by_distance"][0], found["by_distance"][-1]
    kinds = found["by_kind"]
    save(
        "E007",
        found,
        f"goal rate {percent(found['all'])}; closest band {percent(near)}; "
        f"farthest {percent(far)}; feet {percent(kinds['foot'])}; headers {percent(kinds['head'])}",
        "Distance and angle both matter. Body part needs a fair comparison, see E009.",
        features="distance, angle, body part",
    )

    scores = shots_or_matches(train, validation)
    lead = scores["validation log loss"]["lead of v0 over the average"]["by_match"]
    behind = scores["validation log loss"]["lead of statsbomb over v0"]["by_match"]
    save(
        "E008",
        scores,
        f"v0 leads the average by {plain(lead)}; StatsBomb leads v0 by {plain(behind)}",
        "See D-017.",
        model="zones and StatsBomb",
    )

    headers = headers_or_feet(train)
    same = headers["same_place"]
    save(
        "E009",
        headers,
        f"open play: feet {percent(headers['overall']['feet'])}, headers "
        f"{percent(headers['overall']['headers'])}; same squares: feet "
        f"{percent(same['feet from the same squares'])}, headers {percent(same['headers'])}",
        "See D-018.",
        features="body part, position",
        parameters=f"squares of {SQUARE:g} with {ENOUGH}+ of each kind, 2000 redraws",
    )

    drift = then_and_now(train, validation)
    save(
        "E010",
        drift,
        f"average distance {drift['train']['metres']['value']:.2f} m then, "
        f"{drift['validation']['metres']['value']:.2f} m later; goals per shot above v0 "
        f"{percent(drift['validation']['goals per shot above v0'], 2)}",
        "See D-019.",
    )

    def agreement(result: dict) -> str:
        r, needed = result["correlation"], result["equal_weight_shots"]["value"]
        return (
            f"{result['players']} players, first {HALF} shots against next {HALF}: correlation "
            f"{r['value']:.2f} ({r['low']:.2f} to {r['high']:.2f}), equal weight at {needed} shots"
        )

    goal = train["goal"].to_numpy()
    records = first_and_next(train, goal)
    save(
        "E011",
        {"luck_for_a_10_percent_striker": luck_alone(), **records},
        agreement(records),
        "Less noisy than expected, but not yet a measure of finishing. See E013 and D-020.",
        parameters=f"players with {2 * HALF}+ shots; 100,000 simulated strikers",
    )
    above = first_and_next(train, goal - v0_model(train).predict(train["x"], train["y"]))
    save(
        "E013",
        above,
        agreement(above),
        "Once position is taken away, 100 shots cannot show that finishing lasts. See D-020.",
        features="goals minus v0's expected goals",
        model="zones",
        parameters=f"players with {2 * HALF}+ shots",
    )

    noise = random_features(train, validation)
    save(
        "E012",
        noise,
        f"{noise['below_0.05']} of 100 below 0.05, {noise['below_0.0005_bonferroni']} after "
        f"Bonferroni, {noise['winners_that_win_again_on_validation']} win again on validation",
        "Dropped: the features are noise by construction.",
        features="100 random columns",
        parameters="correlation test, limit 0.05",
    )
    sure = how_sure_is_v0(train)
    widths = {
        g["shots_from"]: round(g["median_interval_width_as_share_of_rate"], 2)
        for g in sure["by_shots_in_square"]
    }
    save(
        "E014",
        sure,
        f"median interval width as a share of the rate, by shots in the square: {widths}",
        "See D-021.",
        features="x, y (mirrored)",
        model="zones",
        parameters="size=2.5, strength=100, refitted on 500 redraws of the matches",
    )
    export(train, headers)


if __name__ == "__main__":
    main()
