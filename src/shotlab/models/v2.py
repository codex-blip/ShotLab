"""Step 4: fit, choose, score and export v1 and v2. Run: uv run python -m shotlab.models.v2

Run shotlab.models.v0 first: this adds v1 and v2 to the files it writes.

EXPECTED and the rules below were written before the first run. Everything is chosen on training
matches. The validation matches are used once, in E026, to score the finished versions.

Rule for features: go through CANDIDATES in order and keep one only if it lowers the cross-validated
log loss and the 95% interval of that gain, redrawing whole matches, stays clear of zero.
Rule for the penalty: the largest one that costs less than 0.00001 of log loss.
"""

import csv
import json

import numpy as np
import polars as pl

from shotlab.data.download import DATA_DIR, MATCHES_PATH
from shotlab.data.load import load_benchmark, load_shots
from shotlab.data.splits import ROOT
from shotlab.evaluation.bootstrap import bootstrap, interval, mean_interval, totals
from shotlab.evaluation.folds import match_folds
from shotlab.evaluation.metrics import brier, log_loss, losses
from shotlab.evaluation.tracking import record
from shotlab.explore import rounded
from shotlab.features.shot import FEATURES, feature_matrix
from shotlab.models.logistic import fit_pipeline, plain_weights, predict
from shotlab.models.v0 import FOLDS, SEED, out_of_fold, save_json, score_interval
from shotlab.models.zones import ZoneModel
from shotlab.scratch.linear import standardise
from shotlab.scratch.logistic import gradient_descent, lasso_regression, newton

V0_SETTINGS = (2.5, 100)  # chosen in E001
CANDIDATES = [
    ["angle"],
    ["header"],
    ["header_distance"],
    ["free_kick"],
    ["first_time"],
    ["counter"],
    ["aerial_won"],
    ["dribble"],
]
RIDGES = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
LASSOS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
SMALL_SAMPLES, MATCHES_PER_SAMPLE, REFITS = 200, 20, 500

EXPECTED = {
    "E021": "Newton needs fewer than 10 jumps. Gradient descent needs thousands of steps on raw "
    "metres and fewer than 100 when standardised. All agree with scikit-learn within 1e-4.",
    "E022": "v1 loses to v0 by about 0.003: it does not know about the angle.",
    "E023": "Angle and header help most. First time, free kick and counter help a little. Winning "
    "the duel and dribbling first add nothing (dribbling has only 35 shots).",
    "E024": "With 48,000 shots no penalty below 0.001 matters. L1 drops the dribble and the random "
    "column first. On 20 matches a penalty helps clearly.",
    "E025": "A metre further away cuts the odds by about 10%. A header has about half the odds of "
    "a foot. A counter and a first-time shot raise the odds.",
    "E026": "v2 closes 30 to 40% of the gap and clearly beats v0. v1 is worse than v0.",
    "E027": "Written after E026, where v2 scored better than StatsBomb on direct free kicks: our "
    "data is full of Barcelona matches. Without Barcelona's shots the free-kick odds fall from 2.6 "
    "to about 2, and the lead over StatsBomb is within the noise.",
}


def cross_validated(X: np.ndarray, goal: np.ndarray, folds: np.ndarray, fit=newton) -> np.ndarray:
    """Chances for every shot from a curve that never saw its match."""
    p = np.empty(len(goal))
    for k in range(FOLDS):
        seen, held = folds != k, folds == k
        Z, centre, spread = standardise(X[seen])
        curve = fit(Z, goal[seen])
        curve = curve[0] if isinstance(curve, tuple) else curve
        p[held] = curve.predict((X[held] - centre) / spread)
    return p


def gain(new: np.ndarray, old: np.ndarray, goal: np.ndarray, matches: np.ndarray) -> dict:
    """Change in log loss on the same shots. Below zero means the new one is better."""
    return mean_interval(losses(new, goal) - losses(old, goal), matches)


def solvers(distance: np.ndarray, goal: np.ndarray) -> dict:
    """E021: three ways to the same curve, on distance alone."""
    raw = distance[:, None]
    Z, centre, spread = standardise(raw)
    best, jumps = newton(raw, goal)
    result = {
        "newton_jumps": len(jumps) - 1,
        "log_loss": float(jumps[-1]),
        "log_odds": {"start": best.intercept, "per_metre": float(best.coef[0])},
    }
    for name, X in [("raw metres", raw), ("standardised", Z)]:
        design = np.column_stack([np.ones(len(X)), X])
        # Log loss bends at most a quarter of X'X / n, so this rate cannot explode.
        safe = 4 / np.linalg.eigvalsh(design.T @ design / len(X))[-1]
        _, history = gradient_descent(X, goal, rate=safe, steps=5000)
        arrived = np.flatnonzero(history - jumps[-1] < 1e-6)
        result[name] = {
            "safe_rate": float(safe),
            "steps_to_the_bottom": int(arrived[0]) if len(arrived) else None,
            "left_after_5000_steps": float(history[-1] - jumps[-1]),
        }
    return result


def add_one_by_one(shots: pl.DataFrame, goal, folds, matches, p_v0) -> tuple[dict, list[str]]:
    """E022 and E023: apply the rule for features. Returns the results and the kept names."""
    kept = ["distance"]
    current = cross_validated(feature_matrix(shots, kept), goal, folds)
    start = {
        "v1": {"log_loss": log_loss(current, goal), "brier": brier(current, goal)},
        "v0": {"log_loss": log_loss(p_v0, goal), "brier": brier(p_v0, goal)},
        "v1_minus_v0": gain(current, p_v0, goal, matches),
    }
    steps = []
    for names in CANDIDATES:
        p = cross_validated(feature_matrix(shots, [*kept, *names]), goal, folds)
        change = gain(p, current, goal, matches)
        keep = change["high"] < 0
        steps.append(
            {"added": names, "log_loss": log_loss(p, goal), "change": change, "kept": keep}
        )
        if keep:
            kept, current = [*kept, *names], p
    without = {}
    for name in kept:
        if name == "header_distance":
            continue
        fewer = [n for n in kept if n != name and not (name == "header" and "header" in n)]
        p = cross_validated(feature_matrix(shots, fewer), goal, folds)
        without[name] = gain(p, current, goal, matches)
    return {
        "start": start,
        "steps": steps,
        "kept": kept,
        "final": {"log_loss": log_loss(current, goal), "brier": brier(current, goal)},
        "final_minus_v0": gain(current, p_v0, goal, matches),
        "cost_of_leaving_out": without,
    }, kept


def penalties(shots: pl.DataFrame, kept: list[str], goal, folds, matches) -> tuple[dict, float]:
    """E024: how much L2 (ridge) or L1 (lasso), with all matches and with only 20."""
    X = feature_matrix(shots, kept)
    ridge_loss = {
        r: log_loss(cross_validated(X, goal, folds, lambda Z, y, r=r: newton(Z, y, r)), goal)
        for r in RIDGES
    }
    chosen = max(r for r in RIDGES if ridge_loss[r] < min(ridge_loss.values()) + 1e-5)

    names = [*FEATURES, "random"]
    noise = np.random.default_rng(SEED).normal(size=len(goal))
    everything = np.column_stack([feature_matrix(shots, list(FEATURES)), noise])
    Z, _, _ = standardise(everything)
    paths = {"ridge": [], "lasso": []}
    for strength in LASSOS:
        for kind, fit in [
            ("ridge", lambda Z, y, s=strength: newton(Z, y, s)[0]),
            ("lasso", lambda Z, y, s=strength: lasso_regression(Z, y, s)),
        ]:
            coef = fit(Z, goal).coef
            paths[kind].append(
                {
                    "penalty": strength,
                    "log_loss": log_loss(cross_validated(everything, goal, folds, fit), goal),
                    "zeros": [n for n, c in zip(names, coef, strict=True) if c == 0],
                    "coefficients": dict(zip(names, coef.tolist(), strict=True)),
                }
            )

    _, which = np.unique(matches, return_inverse=True)
    rng = np.random.default_rng(SEED)
    small = np.full((SMALL_SAMPLES, len(RIDGES)), np.nan)
    for i in range(SMALL_SAMPLES):
        drawn = rng.choice(which.max() + 1, MATCHES_PER_SAMPLE, replace=False)
        rows = np.isin(which, drawn)
        with_spread = X[rows].std(axis=0) > 0
        Z, centre, spread = standardise(X[rows][:, with_spread])
        others = (X[~rows][:, with_spread] - centre) / spread
        for j, r in enumerate(RIDGES):
            try:
                curve, _ = newton(Z, goal[rows], r)
            except RuntimeError:
                continue  # no answer: a feature separated goals from misses perfectly
            small[i, j] = log_loss(curve.predict(others), goal[~rows])
    answered = ~np.isnan(small).any(axis=1)
    return {
        "all_matches": {str(r): v for r, v in ridge_loss.items()},
        "chosen": chosen,
        "paths": paths,
        "twenty_matches": {
            "samples": SMALL_SAMPLES,
            "shots_per_sample": len(goal) / (which.max() + 1) * MATCHES_PER_SAMPLE,
            "samples_without_an_answer_at_penalty_0": int(np.isnan(small[:, 0]).sum()),
            "log_loss_where_all_answered": {
                str(r): float(small[answered, j].mean()) for j, r in enumerate(RIDGES)
            },
        },
    }, chosen


def as_odds(intercept: float, coef: np.ndarray, kept: list[str]) -> dict:
    """What each feature multiplies the odds by, with everything else the same."""
    w = dict(zip(kept, coef, strict=True))
    result = {"one metre further away": w["distance"]}
    if "angle" in w:
        result["10 degrees more goal to aim at"] = 10 * w["angle"]
    if "header" in w:
        for d in (6, 12):
            result[f"header instead of foot, {d} metres"] = w["header"] + d * w.get(
                "header_distance", 0
            )
    for name, label in [
        ("free_kick", "direct free kick"),
        ("first_time", "first-time shot"),
        ("counter", "counter-attack"),
        ("aerial_won", "won the duel in the air"),
        ("dribble", "after a dribble"),
    ]:
        if name in w:
            result[label] = w[name]
    return {k: float(np.exp(v)) for k, v in result.items()}


def odds_with_intervals(X: np.ndarray, kept: list[str], goal, matches, ridge: float) -> dict:
    """E025: refit on 500 redraws of the matches."""

    def plain(rows):
        Z, centre, spread = standardise(X[rows])
        curve, _ = newton(Z, goal[rows], ridge)
        coef = curve.coef / spread
        return as_odds(curve.intercept - centre @ coef, coef, kept)

    _, which = np.unique(matches, return_inverse=True)
    rows_of = np.split(np.argsort(which, kind="stable"), np.cumsum(np.bincount(which))[:-1])
    rng = np.random.default_rng(SEED)
    redraws = [
        plain(np.concatenate([rows_of[m] for m in rng.integers(0, len(rows_of), len(rows_of))]))
        for _ in range(REFITS)
    ]
    result = {}
    for name, value in plain(np.arange(len(goal))).items():
        low, high = interval(np.array([r[name] for r in redraws]))
        result[name] = {"odds_times": value, "low": low, "high": high}
    return result


def gap_closed(p, v1, statsbomb, goal, matches) -> dict:
    """0% is v1, 100% is StatsBomb, in log loss."""
    ours = losses(v1, goal) - losses(p, goal)
    theirs = losses(v1, goal) - losses(statsbomb, goal)
    samples = bootstrap(totals(matches, ours, theirs), lambda sums: sums[:, 0] / sums[:, 1])
    low, high = interval(samples)
    return {"value": float(ours.sum() / theirs.sum()), "low": low, "high": high}


def final_scores(shots: pl.DataFrame, chances: dict[str, np.ndarray]) -> dict:
    """E026: every version on the same validation matches."""
    goal, matches = shots["goal"].to_numpy(), shots["match_id"].to_numpy()
    competition = shots.join(
        pl.read_parquet(MATCHES_PATH).select("match_id", "competition"),
        on="match_id",
        how="left",
        maintain_order="left",
    )["competition"].to_numpy()
    la_liga, leverkusen = competition == "La Liga", competition == "1. Bundesliga"
    groups = {
        "World Cups and Euros": ~la_liga & ~leverkusen,
        "Bundesliga (Leverkusen)": leverkusen,
        "La Liga (Barcelona)": la_liga,
        "headers": (shots["body_part"] == "Head").to_numpy(),
        "direct free kicks": (shots["shot_type"] == "Free Kick").to_numpy(),
    }
    versions = {}
    for name, p in chances.items():
        versions[name] = {
            "log_loss": log_loss(p, goal),
            "brier": brier(p, goal),
            "interval": score_interval(p, goal, matches),
            "goals_expected": float(p.sum()),
        }
        if name != "statsbomb":
            versions[name]["gap_closed"] = gap_closed(
                p, chances["v1"], chances["statsbomb"], goal, matches
            )
    return {
        "shots": len(goal),
        "goals": int(goal.sum()),
        "versions": versions,
        "differences": {
            f"{a} minus {b}": gain(chances[a], chances[b], goal, matches)
            for a, b in [("v1", "v0"), ("v2", "v1"), ("v2", "v0"), ("statsbomb", "v2")]
        },
        "groups": {
            name: {
                "shots": int(rows.sum()),
                "goals": int(goal[rows].sum()),
                **{
                    v: {
                        "log_loss": log_loss(p[rows], goal[rows]),
                        "goals_expected": float(p[rows].sum()),
                        "too_many_per_100": mean_interval(100 * (p - goal)[rows], matches[rows]),
                    }
                    for v, p in chances.items()
                },
            }
            for name, rows in groups.items()
        },
    }


def free_kicks(train, validation, kept, ridge, v2, statsbomb) -> dict:
    """E027: is v2 really better than StatsBomb on direct free kicks, or is it Barcelona?"""
    odds = {}
    for name, shots in {
        "all shots": train,
        "without Barcelona's shots": train.filter(pl.col("team") != "Barcelona"),
    }.items():
        found = odds_with_intervals(
            feature_matrix(shots, kept),
            kept,
            shots["goal"].to_numpy(),
            shots["match_id"].to_numpy(),
            ridge,
        )
        kicks = shots.filter(pl.col("shot_type") == "Free Kick")
        odds[name] = {
            "free_kicks": len(kicks),
            "goals": int(kicks["goal"].sum()),
            "odds": found["direct free kick"],
        }
    goal, matches = validation["goal"].to_numpy(), validation["match_id"].to_numpy()
    kick = (validation["shot_type"] == "Free Kick").to_numpy()
    barcelona = (validation["team"] == "Barcelona").to_numpy()
    on_validation = {}
    for name, rows in {
        "all": kick,
        "Barcelona": kick & barcelona,
        "everyone else": kick & ~barcelona,
    }.items():
        on_validation[name] = {
            "free_kicks": int(rows.sum()),
            "goals": int(goal[rows].sum()),
            "expected_by_v2": float(v2[rows].sum()),
            "expected_by_statsbomb": float(statsbomb[rows].sum()),
            "v2_minus_statsbomb": gain(v2[rows], statsbomb[rows], goal[rows], matches[rows]),
        }
    return {"training": odds, "validation": on_validation}


def add_column(path, name: str, values) -> None:
    """Put one version's chances in a small CSV, replacing them if they are already there."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row, value in zip(rows, values, strict=True):
        row[name] = f"{value:.3f}"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def invented_chances() -> pl.DataFrame:
    """The ten guess chances in the shape of load_shots.

    Their descriptions imply a first-time shot in three: the cutback, the volley and the rebound.
    """
    with (ROOT / "learn" / "my-guesses.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return pl.DataFrame(
        {
            "x": [float(r["shooter_x"]) for r in rows],
            "y": [float(r["shooter_y"]) for r in rows],
            "body_part": [r["body_part"] for r in rows],
            "shot_type": [
                "Free Kick" if r["situation"] == "Free Kick" else "Open Play" for r in rows
            ],
            "play_pattern": ["Regular Play" for _ in rows],
            "first_time": [r["id"] in {"1", "8", "10"} for r in rows],
            "aerial_won": [False for _ in rows],
            "follows_dribble": [False for _ in rows],
        }
    )


def export(models: dict, scores: dict, shots: pl.DataFrame) -> None:
    """Write the weights for the app, and the new rows and columns of the score tables.

    headers_within is the distance that 99% of the training headers stayed inside. Beyond it the app
    says that the number is a guess.
    """
    heads = feature_matrix(shots.filter(pl.col("body_part") == "Head"), ["distance"])
    board_path = ROOT / "scoreboard" / "versions.json"
    board = json.loads(board_path.read_text(encoding="utf-8"))
    board["versions"] = [v for v in board["versions"] if v["id"] == "v0"]
    about = {
        "v1": ("Distance only", "reference"),
        "v2": ("Distance, angle and how the shot is struck", "provisional"),
    }
    for version, (name, status) in about.items():
        model, names = models[version]
        intercept, coef = plain_weights(model)
        save_json(
            ROOT / "app" / "data" / f"{version}.json",
            {
                "version": version,
                "shots": len(shots),
                "headers_within": round(float(np.percentile(heads, 99)), 1),
                "start": round(intercept, 6),
                "weights": {n: round(float(c), 6) for n, c in zip(names, coef, strict=True)},
            },
        )
        result = scores["versions"][version]
        board["versions"].append(
            {
                "id": version,
                "name": name,
                "step": 4,
                "status": status,
                "run": "E026",
                **{k: result[k] for k in ("log_loss", "brier", "interval")},
            }
        )
    for entry in board["versions"]:
        share = scores["versions"][entry["id"]]["gap_closed"]
        entry["gap_closed"] = share["value"]
        entry["gap_interval"] = None if entry["id"] == "v1" else [share["low"], share["high"]]
    save_json(board_path, rounded(board, 5))

    chances, real = invented_chances(), pl.read_parquet(DATA_DIR / "three-chances.parquet")
    for version, (model, _) in models.items():
        add_column(ROOT / "learn" / "guesses-vs-models.csv", version, predict(model, chances))
        add_column(ROOT / "reports" / "three-chances.csv", version, predict(model, real))


def shown(r: dict, digits: int = 4) -> str:
    return f"{r['value']:.{digits}f} ({r['low']:.{digits}f} to {r['high']:.{digits}f})"


def main() -> None:
    shots = load_shots("train")
    goal, matches = shots["goal"].to_numpy(), shots["match_id"].to_numpy()
    x, y = shots["x"].to_numpy(), shots["y"].to_numpy()
    folds = match_folds(matches, FOLDS, SEED)
    common = {"seed": str(SEED)}

    found = solvers(feature_matrix(shots, ["distance"])[:, 0], goal)
    record(
        "E021",
        rounded(found, 7),
        **common,
        expected_result=EXPECTED["E021"],
        features="distance",
        model="logistic regression",
        parameters="Newton and gradient descent, up to 5000 steps",
        metrics=f"Newton {found['newton_jumps']} jumps; gradient descent "
        f"{found['raw metres']['steps_to_the_bottom']} steps on raw metres, "
        f"{found['standardised']['steps_to_the_bottom']} standardised",
        conclusion="Use Newton for our own fits.",
    )
    ladder, kept = add_one_by_one(
        shots, goal, folds, matches, out_of_fold(x, y, goal, folds, *V0_SETTINGS)
    )
    start = ladder["start"]
    record(
        "E022",
        rounded(start, 6),
        **common,
        expected_result=EXPECTED["E022"],
        features="distance",
        model="logistic regression (v1) against zones (v0)",
        parameters="no penalty, 5 folds of whole matches",
        metrics=f"cv log loss v1 {start['v1']['log_loss']:.4f}, v0 {start['v0']['log_loss']:.4f}, "
        f"difference {shown(start['v1_minus_v0'])}",
        conclusion="v1 is the 0% mark, not a candidate for the live page.",
    )
    record(
        "E023",
        rounded({k: v for k, v in ladder.items() if k != "start"}, 6),
        **common,
        expected_result=EXPECTED["E023"],
        features=", ".join(FEATURES),
        model="logistic regression",
        parameters="no penalty, 5 folds of whole matches, added one at a time",
        metrics="change in cv log loss: "
        + ", ".join(f"{s['added'][0]} {shown(s['change'], 5)}" for s in ladder["steps"]),
        conclusion="Kept: " + ", ".join(kept),
    )
    strength, ridge = penalties(shots, kept, goal, folds, matches)
    record(
        "E024",
        rounded(strength, 6),
        **common,
        expected_result=EXPECTED["E024"],
        features=", ".join(kept) + "; for the paths all candidates and a random column",
        model="logistic regression with L2 or L1",
        parameters=f"ridge in {RIDGES}, lasso in {LASSOS}",
        metrics="cv log loss by ridge: "
        + ", ".join(f"{r}: {v:.5f}" for r, v in strength["all_matches"].items()),
        conclusion=f"Ridge {ridge} for v1 and v2.",
    )
    odds = odds_with_intervals(feature_matrix(shots, kept), kept, goal, matches, ridge)
    record(
        "E025",
        rounded(odds, 5),
        **common,
        expected_result=EXPECTED["E025"],
        features=", ".join(kept),
        model="logistic regression (v2)",
        parameters=f"ridge {ridge}, refitted on {REFITS} redraws of the matches",
        metrics="odds multiplied by: "
        + ", ".join(
            f"{k} {v['odds_times']:.2f} ({v['low']:.2f} to {v['high']:.2f})"
            for k, v in odds.items()
        ),
        conclusion="Read as links, not causes.",
    )

    models = {"v1": (fit_pipeline(shots, ["distance"], ridge), ["distance"])}
    models["v2"] = (fit_pipeline(shots, kept, ridge), kept)
    validation = load_shots("validation")
    benchmark = load_benchmark("validation")
    assert benchmark["shot_id"].equals(validation["shot_id"])
    v0 = ZoneModel(*V0_SETTINGS).fit(x, y, goal)
    chances = {"v0": v0.predict(validation["x"].to_numpy(), validation["y"].to_numpy())}
    chances |= {name: predict(model, validation) for name, (model, _) in models.items()}
    chances["statsbomb"] = benchmark["statsbomb_xg"].to_numpy()
    scores = final_scores(validation, chances)
    record(
        "E026",
        rounded(scores, 5),
        **common,
        expected_result=EXPECTED["E026"],
        features=", ".join(kept),
        model="v0, v1, v2 and StatsBomb",
        parameters=f"ridge {ridge}, trained on all training matches",
        metrics="validation log loss "
        + ", ".join(f"{n} {v['log_loss']:.4f}" for n, v in scores["versions"].items())
        + f"; v2 closes {scores['versions']['v2']['gap_closed']['value']:.1%} of the gap",
        conclusion="Provisional until the gate of Step 5.",
    )
    kicks = free_kicks(shots, validation, kept, ridge, chances["v2"], chances["statsbomb"])
    record(
        "E027",
        rounded(kicks, 5),
        **common,
        expected_result=EXPECTED["E027"],
        features=", ".join(kept),
        model="logistic regression (v2) and StatsBomb",
        parameters=f"ridge {ridge}, with and without Barcelona's shots",
        metrics="free-kick odds: "
        + ", ".join(
            f"{k} {v['odds']['odds_times']:.2f} ({v['odds']['low']:.2f} to {v['odds']['high']:.2f})"
            for k, v in kicks["training"].items()
        )
        + "; v2 minus StatsBomb on free kicks: "
        + ", ".join(
            f"{k} {shown(v['v2_minus_statsbomb'])}" for k, v in kicks["validation"].items()
        ),
        conclusion="See D-033.",
    )
    export(models, scores, shots)
    for part in (found, ladder, strength, odds, scores, kicks):
        print(json.dumps(rounded(part, 5), indent=1))


if __name__ == "__main__":
    main()
