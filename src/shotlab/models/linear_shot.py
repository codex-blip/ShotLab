"""Step 3: what happens when a straight line has to judge single shots?

Run: uv run python -m shotlab.models.linear_shot

Training matches only. EXPECTED was written before the first run.
"""

import numpy as np

from shotlab.data.load import load_shots
from shotlab.evaluation.folds import match_folds
from shotlab.evaluation.metrics import brier
from shotlab.evaluation.tracking import record
from shotlab.explore import rounded
from shotlab.features.geometry import back_and_side, goal_angle, metres
from shotlab.models.v0 import out_of_fold
from shotlab.scratch.linear import least_squares, standardise

FOLDS, SEED = 5, 0
NAMES = ["distance", "angle", "back", "side"]
PENALTIES = [0.0, 0.01, 0.1, 1.0, 10.0]
SAMPLES, MATCHES_PER_SAMPLE = 500, 20

EXPECTED = {
    "E018": "Distance, angle and the two position numbers are strongly related. Fitted on 20 "
    "matches, plain coefficients jump around and some change sign. Ridge calms them, and the "
    "Brier score on other matches hardly changes.",
    "E019": "More than 5% of the predicted chances are below zero, all from far out. The Brier "
    "score is a little worse than v0's 0.0821.",
}


def features(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Four ways to say where the shot was taken. They repeat each other on purpose."""
    return np.column_stack([metres(x, y), goal_angle(x, y), *back_and_side(x, y)])


def related_features(X: np.ndarray, goal: np.ndarray, matches: np.ndarray) -> dict:
    """E018: fit on many small sets of matches, with and without ridge, and compare."""
    Z, _, _ = standardise(X)
    relation = np.corrcoef(Z.T)
    sizes = np.linalg.eigvalsh(relation)
    _, which = np.unique(matches, return_inverse=True)
    rows_of = np.split(np.argsort(which, kind="stable"), np.cumsum(np.bincount(which))[:-1])
    rng = np.random.default_rng(SEED)
    coefs = np.empty((SAMPLES, len(PENALTIES), len(NAMES)))
    scores = np.empty((SAMPLES, len(PENALTIES)))
    for i in range(SAMPLES):
        drawn = rng.choice(len(rows_of), MATCHES_PER_SAMPLE, replace=False)
        rows = np.concatenate([rows_of[m] for m in drawn])
        others = np.ones(len(goal), dtype=bool)
        others[rows] = False
        for j, penalty in enumerate(PENALTIES):
            line = least_squares(Z[rows], goal[rows], penalty)
            coefs[i, j] = line.coef
            scores[i, j] = brier(line.predict(Z[others]), goal[others])
    all_shots = [least_squares(Z, goal, penalty).coef for penalty in PENALTIES]
    return {
        "correlations": {
            f"{NAMES[i]} and {NAMES[j]}": relation[i, j] for i in range(4) for j in range(i + 1, 4)
        },
        "condition_number": float(sizes[-1] / sizes[0]),
        "shots_per_small_sample": len(goal) / len(rows_of) * MATCHES_PER_SAMPLE,
        "by_penalty": [
            {
                "penalty": penalty,
                "brier_on_other_matches": float(scores[:, j].mean()),
                "coefficients": {
                    name: {
                        "all_matches": float(all_shots[j][k]),
                        "low": float(np.percentile(coefs[:, j, k], 2.5)),
                        "high": float(np.percentile(coefs[:, j, k], 97.5)),
                        "share_above_zero": float((coefs[:, j, k] > 0).mean()),
                    }
                    for k, name in enumerate(NAMES)
                },
            }
            for j, penalty in enumerate(PENALTIES)
        ],
    }


def impossible_chances(X: np.ndarray, goal: np.ndarray, folds: np.ndarray, v0: np.ndarray) -> dict:
    """E019: predict single shots with a straight line, scored on matches it has not seen."""
    result = {"brier_v0": brier(v0, goal), "brier_average": brier(goal.mean(), goal)}
    for name, columns in [("distance only", [0]), ("all four", [0, 1, 2, 3])]:
        predicted = np.empty(len(goal))
        for k in range(FOLDS):
            line = least_squares(X[folds != k][:, columns], goal[folds != k])
            predicted[folds == k] = line.predict(X[folds == k][:, columns])
        below = predicted < 0
        line = least_squares(X[:, columns], goal)
        result[name] = {
            "intercept": line.intercept,
            "coefficients": line.coef.tolist(),
            "brier": brier(predicted, goal),
            "share_below_zero": float(below.mean()),
            "goals_called_impossible": int(goal[below].sum()),
            "share_above_one": float((predicted > 1).mean()),
            "lowest": float(predicted.min()),
            "highest": float(predicted.max()),
        }
    line = result["distance only"]
    line["zero_at_metres"] = -line["intercept"] / line["coefficients"][0]
    return result


def main() -> None:
    train = load_shots("train")
    x, y, goal, matches = (train[c].to_numpy() for c in ("x", "y", "goal", "match_id"))
    X = features(x, y)

    related = related_features(X, goal, matches)
    record(
        "E018",
        rounded(related, 5),
        features=", ".join(NAMES),
        model="least squares and ridge",
        parameters=f"{SAMPLES} fits on {MATCHES_PER_SAMPLE} random matches, penalty in {PENALTIES}",
        seed=str(SEED),
        expected_result=EXPECTED["E018"],
        metrics="Brier on other matches by penalty: "
        + ", ".join(
            f"{r['penalty']:g}: {r['brier_on_other_matches']:.5f}" for r in related["by_penalty"]
        ),
        conclusion="See D-026.",
    )
    folds = match_folds(matches, FOLDS, SEED)
    single = impossible_chances(X, goal, folds, out_of_fold(x, y, goal, folds, 2.5, 100))
    record(
        "E019",
        rounded(single, 5),
        features="distance, or all four",
        model="least squares",
        parameters="5 folds of whole matches",
        seed=str(SEED),
        expected_result=EXPECTED["E019"],
        metrics=f"below zero: {single['distance only']['share_below_zero']:.1%} with distance, "
        f"{single['all four']['share_below_zero']:.1%} with all four; Brier "
        f"{single['distance only']['brier']:.5f} and {single['all four']['brier']:.5f}",
        conclusion="Dropped for single shots, see D-027.",
    )


if __name__ == "__main__":
    main()
