"""Step 1: choose, score and export v0, and show what leakage looks like.

Run: uv run python -m shotlab.models.v0

EXPECTED was written before the first run, so we can see where our intuition was wrong. E005 and
E006 were added afterwards, and say so.
"""

import csv
import json

import numpy as np
import polars as pl

from shotlab.data.download import DATA_DIR, DATA_VERSION, MATCHES_PATH
from shotlab.data.load import load_benchmark, load_forbidden, load_shots
from shotlab.data.splits import ROOT
from shotlab.evaluation.bootstrap import mean_interval
from shotlab.evaluation.folds import match_folds
from shotlab.evaluation.metrics import brier, log_loss, losses
from shotlab.evaluation.tracking import record
from shotlab.models.zones import ZoneModel
from shotlab.pitch import GOAL_CENTRE, METRES_PER_UNIT

SIZES = [40, 20, 10, 5, 2.5, 1.25]
STRENGTHS = [1, 3, 10, 30, 100]
WIDER_STRENGTHS = [100, 200, 300, 500, 1000]
FOLDS, SEED = 5, 0

EXPECTED = {
    "E001": "Squares of 5 with a medium strength win. Cross-validated log loss near 0.28.",
    "E002": "Cross-validated log loss under 0.15, far better than any honest model.",
    "E003": "No visible change: old matches are about 2% of the training shots.",
    "E004": "Log loss near 0.28: clearly better than the average rate, clearly behind StatsBomb.",
    "E005": "Written after a first look: values above 100 tie or get worse.",
    "E006": "Written after seeing StatsBomb's part: La Liga is the hardest group for both models.",
}


def out_of_fold(x, y, goal, folds, size, strength, use=None) -> np.ndarray:
    """Predict every shot with a model that never saw its match. `use` limits the training shots."""
    use = np.ones(len(goal), dtype=bool) if use is None else use
    predictions = np.empty(len(goal))
    for k in range(FOLDS):
        fit, hold = (folds != k) & use, folds == k
        model = ZoneModel(size, strength).fit(x[fit], y[fit], goal[fit])
        predictions[hold] = model.predict(x[hold], y[hold])
    return predictions


def search(x, y, goal, folds) -> tuple[dict, np.ndarray]:
    """Try every setting and return the one with the lowest cross-validated log loss."""
    table, best, best_predictions = [], None, None
    for size in SIZES:
        for strength in STRENGTHS:
            p = out_of_fold(x, y, goal, folds, size, strength)
            table.append({"size": size, "strength": strength, **scores(p, goal)})
            if best is None or table[-1]["log_loss"] < best["log_loss"]:
                best, best_predictions = table[-1], p
    return {"best": best, "table": table}, best_predictions


def scores(p, goal) -> dict:
    return {"log_loss": round(log_loss(p, goal), 5), "brier": round(brier(p, goal), 5)}


def by_fold(p, goal, folds) -> list[float]:
    return [round(log_loss(p[folds == k], goal[folds == k]), 5) for k in range(FOLDS)]


def save_json(path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    train, validation = load_shots("train"), load_shots("validation")
    x, y, goal = (train[c].to_numpy() for c in ("x", "y", "goal"))
    folds = match_folds(train["match_id"].to_numpy(), FOLDS, SEED)

    # E001: choose the square size and the strength, using training matches only.
    honest, p_honest = search(x, y, goal, folds)
    best = honest["best"]
    average = np.array([goal[folds != k].mean() for k in folds])
    record(
        "E001",
        {
            **honest,
            "by_fold": by_fold(p_honest, goal, folds),
            "average_rate": scores(average, goal),
        },
        features="x, y (mirrored)",
        model="zones",
        parameters=f"size={best['size']}, strength={best['strength']} (best of 30)",
        seed=str(SEED),
        expected_result=EXPECTED["E001"],
        metrics=f"cv log loss {best['log_loss']}, cv Brier {best['brier']}",
        conclusion="Chosen as v0.",
    )

    # E005: the best strength was the largest we tried, so look beyond it.
    wider = {
        str(s): scores(out_of_fold(x, y, goal, folds, best["size"], s), goal)["log_loss"]
        for s in WIDER_STRENGTHS
    }
    record(
        "E005",
        {"log_loss_by_strength": wider},
        features="x, y (mirrored)",
        model="zones",
        parameters=f"size={best['size']}, strength in {WIDER_STRENGTHS}",
        seed=str(SEED),
        expected_result=EXPECTED["E005"],
        metrics=f"cv log loss by strength: {wider}",
        conclusion="100 stays: nothing beyond it is better.",
    )

    # E002: the same recipe, looking at where the ball ended up. This is cheating on purpose.
    after = load_forbidden("train")
    assert after["shot_id"].equals(train["shot_id"])
    cheat, p_cheat = search(after["end_x"].to_numpy(), after["end_y"].to_numpy(), goal, folds)
    record(
        "E002",
        {**cheat, "by_fold": by_fold(p_cheat, goal, folds)},
        features="end_x, end_y (LEAK)",
        model="zones",
        parameters="size={size}, strength={strength} (best of 30)".format(**cheat["best"]),
        seed=str(SEED),
        expected_result=EXPECTED["E002"],
        metrics=f"cv log loss {cheat['best']['log_loss']}, cv Brier {cheat['best']['brier']}",
        conclusion="Dropped: end_location is only known after the strike.",
    )

    # E003: does leaving out matches from before 2000 help on modern shots?
    modern = train.select(pl.col("match_date") >= pl.date(2000, 1, 1)).to_series().to_numpy()
    p_modern = out_of_fold(x, y, goal, folds, best["size"], best["strength"], use=modern)
    with_old = by_fold(p_honest[modern], goal[modern], folds[modern])
    without_old = by_fold(p_modern[modern], goal[modern], folds[modern])
    change = [round(b - a, 5) for a, b in zip(with_old, without_old, strict=True)]
    record(
        "E003",
        {
            "old_shots": int((~modern).sum()),
            "with_old": scores(p_honest[modern], goal[modern]),
            "without_old": scores(p_modern[modern], goal[modern]),
            "change_by_fold": change,
        },
        features="x, y (mirrored)",
        model="zones",
        parameters="as E001, trained without matches before 2000",
        seed=str(SEED),
        expected_result=EXPECTED["E003"],
        metrics=f"change in cv log loss on modern shots, by fold: {change}",
        conclusion="See D-011.",
    )

    # E004: v0 itself, trained on all of train and scored once on the validation matches.
    model = ZoneModel(best["size"], best["strength"]).fit(x, y, goal)
    vx, vy, vgoal = (validation[c].to_numpy() for c in ("x", "y", "goal"))
    benchmark = load_benchmark("validation")
    assert benchmark["shot_id"].equals(validation["shot_id"])
    result = {
        "v0": scores(model.predict(vx, vy), vgoal),
        "average_rate": scores(np.full(len(vgoal), goal.mean()), vgoal),
        "statsbomb": scores(benchmark["statsbomb_xg"].to_numpy(), vgoal),
        "validation": {
            "matches": validation["match_id"].n_unique(),
            "shots": len(validation),
            "goals": int(vgoal.sum()),
            "goals_predicted_by_v0": round(float(model.predict(vx, vy).sum()), 1),
        },
        "train": {
            "matches": train["match_id"].n_unique(),
            "shots": len(train),
            "goals": int(goal.sum()),
        },
    }
    record(
        "E004",
        result,
        features="x, y (mirrored)",
        model="zones",
        parameters=f"size={best['size']}, strength={best['strength']}",
        seed="none",
        expected_result=EXPECTED["E004"],
        metrics=f"validation log loss {result['v0']['log_loss']}, Brier {result['v0']['brier']}",
        conclusion="v0 is the first live version. Interval not measured yet.",
    )
    groups = breakdown(validation, model.predict(vx, vy), benchmark["statsbomb_xg"].to_numpy())
    record(
        "E006",
        groups,
        features="x, y (mirrored)",
        model="zones and StatsBomb",
        parameters="as E004, split by kind of match",
        seed="none",
        expected_result=EXPECTED["E006"],
        metrics="; ".join(
            f"{k}: v0 {g['v0']['log_loss']}, StatsBomb {g['statsbomb']['log_loss']}"
            for k, g in groups.items()
        ),
        conclusion="Without La Liga, StatsBomb scores 0.2511 on 6,514 shots, as in the plan.",
    )
    seen = validation["match_id"].to_numpy()
    intervals = {
        "v0": score_interval(model.predict(vx, vy), vgoal, seen),
        "statsbomb": score_interval(benchmark["statsbomb_xg"].to_numpy(), vgoal, seen),
    }
    export(model, result, intervals)
    three_chances(validation, model)
    print(json.dumps({"honest": best, "cheat": cheat["best"], "old": change, **result}, indent=1))


def breakdown(validation: pl.DataFrame, ours: np.ndarray, theirs: np.ndarray) -> dict:
    """Score both models on different kinds of validation matches."""
    matches = pl.read_parquet(MATCHES_PATH).select("match_id", "competition")
    competition = validation.join(matches, on="match_id", how="left")["competition"].to_numpy()
    goal = validation["goal"].to_numpy()
    la_liga, bundesliga = competition == "La Liga", competition == "1. Bundesliga"
    return {
        name: {
            "shots": int(rows.sum()),
            "goal_rate": round(float(goal[rows].mean()), 4),
            "v0": scores(ours[rows], goal[rows]),
            "statsbomb": scores(theirs[rows], goal[rows]),
        }
        for name, rows in {
            "World Cups and Euros": ~la_liga & ~bundesliga,
            "Bundesliga (Leverkusen)": bundesliga,
            "La Liga (Barcelona)": la_liga,
            "All except La Liga": ~la_liga,
        }.items()
    }


def three_chances(validation: pl.DataFrame, model: ZoneModel) -> None:
    """The three real chances every version scores, picked by a rule set in Step 0.

    Only a rounded distance is saved. The record itself stays in data/ (D-007).
    """
    x, y = validation["x"].to_numpy(), validation["y"].to_numpy()
    metres = np.hypot(GOAL_CENTRE[0] - x, GOAL_CENTRE[1] - y) * METRES_PER_UNIT
    rng = np.random.default_rng(SEED)
    picks = [
        rng.choice(np.flatnonzero((metres >= low) & (metres < high)))
        for low, high in [(0, 10), (10, 20), (20, np.inf)]
    ]
    validation[picks].write_parquet(DATA_DIR / "three-chances.parquet")
    with (ROOT / "reports" / "three-chances.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["chance", "metres", "v0"])
        for name, i in zip(["close", "middle", "far"], picks, strict=True):
            writer.writerow(
                [name, round(metres[i]), f"{model.predict(x[i : i + 1], y[i : i + 1])[0]:.3f}"]
            )


def score_interval(p: np.ndarray, goal: np.ndarray, matches: np.ndarray) -> list[float]:
    """95% interval of the log loss, redrawing whole matches. The same numbers as run E008."""
    result = mean_interval(losses(p, goal), matches)
    return [round(result["low"], 5), round(result["high"], 5)]


def export(model: ZoneModel, result: dict, intervals: dict) -> None:
    save_json(
        ROOT / "app" / "data" / "v0.json",
        {
            "version": "v0",
            "square": model.smallest,
            "rates": model.rates.round(4).tolist(),
            "shots": model.shots.astype(int).tolist(),
        },
    )
    save_json(
        ROOT / "scoreboard" / "versions.json",
        {
            "data_version": DATA_VERSION[:7],
            "validation": {k: result["validation"][k] for k in ("matches", "shots")},
            "statsbomb": {**result["statsbomb"], "interval": intervals["statsbomb"]},
            "versions": [
                {
                    "id": "v0",
                    "name": "Average goal rate by position",
                    "step": 1,
                    "status": "reference",
                    "run": "E004",
                    **result["v0"],
                    "interval": intervals["v0"],
                    "gap_closed": None,
                }
            ],
        },
    )
    path = ROOT / "learn" / "my-guesses.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        chances = list(csv.DictReader(handle))
    with (ROOT / "learn" / "guesses-vs-models.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["id", "guess", "guessed_by", "v0"])
        for c in chances:
            p = model.predict([float(c["shooter_x"])], [float(c["shooter_y"])])[0]
            writer.writerow([c["id"], c["my_guess"], c["guessed_by"], f"{p:.3f}"])


if __name__ == "__main__":
    main()
