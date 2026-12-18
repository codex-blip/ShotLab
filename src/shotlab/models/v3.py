"""v3: the random forest that passed the gate in E036, published so the browser can run it.

Run after shotlab.models.forest: uv run python -m shotlab.models.v3

The app has no server, so every tree goes into app/data/v3.json and app/model.js walks them, as
src/shotlab/models/logistic.py repeats v2's sum (D-042). This file fits the forest again with the
same settings and seed, writes it, scores the published copy (run E037) and updates the Scoreboard.
"""

import json

import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestClassifier

from shotlab.data.download import DATA_DIR, MATCHES_PATH
from shotlab.data.load import load_benchmark, load_shots
from shotlab.data.splits import ROOT
from shotlab.evaluation.bootstrap import mean_interval
from shotlab.evaluation.gate import gate
from shotlab.evaluation.metrics import brier, log_loss, losses, roc_auc
from shotlab.evaluation.tracking import record
from shotlab.explore import rounded
from shotlab.features.shot import feature_matrix
from shotlab.judge import version_chances
from shotlab.models.forest import FEATURES, SEED, TREES
from shotlab.models.v0 import save_json, score_interval
from shotlab.models.v2 import add_column, gap_closed, invented_chances

DATA = ROOT / "app" / "data"
CHOSEN = json.loads((ROOT / "reports" / "runs" / "E036.json").read_text(encoding="utf-8"))
SETTINGS = CHOSEN["details"]["forest_settings"]

EXPECTED = (
    "The published forest gives the same chance as scikit-learn to within 0.000001 for every "
    "validation shot, and passes the gate against v2 with the same numbers as E036."
)

EXPECTED_GROUPS = (
    "v3 is no worse than v2 in any kind of match; most intervals include zero, because each group "
    "is a slice of an already small gain."
)


def fit(shots: pl.DataFrame) -> RandomForestClassifier:
    model = RandomForestClassifier(n_estimators=TREES, random_state=SEED, n_jobs=-1, **SETTINGS)
    return model.fit(feature_matrix(shots, FEATURES), shots["goal"].to_numpy())


def at_or_below(threshold: np.ndarray) -> np.ndarray:
    """The largest float32 not above each threshold.

    scikit-learn turns the clues into float32 and asks "clue <= threshold" with a float64
    threshold. For a float32 clue that answer is the same with this float32 threshold, which needs
    only 9 digits in the file.
    """
    near = threshold.astype(np.float32)
    return np.where(near > threshold, np.nextafter(near, np.float32(-np.inf)), near)


def short(value: np.float32) -> float:
    """The shortest decimal that turns back into this exact float32."""
    return float(np.format_float_positional(value, unique=True, trim="-"))


def published_tree(tree) -> dict:
    """One tree as four lists. A node's left child always comes straight after it."""
    t = tree.tree_
    leaf = t.children_left == -1
    inner = np.flatnonzero(~leaf)
    if not np.array_equal(t.children_left[inner], inner + 1):
        raise ValueError("Expected each left child straight after its parent.")
    counts = t.value[:, 0, :]
    goal_share = counts[:, 1] / counts.sum(axis=1)
    thresholds = at_or_below(t.threshold)
    return {
        "feature": [int(f) if not end else -1 for f, end in zip(t.feature, leaf, strict=True)],
        "threshold": [0 if end else short(v) for v, end in zip(thresholds, leaf, strict=True)],
        "right": [int(r) for r in t.children_right],
        "value": [
            round(float(p), 6) if end else 0 for p, end in zip(goal_share, leaf, strict=True)
        ],
    }


def forest_chances(model: dict, shots: pl.DataFrame) -> np.ndarray:
    """Walk every published tree, as app/model.js does, and average the leaves reached."""
    X = feature_matrix(shots, model["features"]).astype(np.float32)
    rows = np.arange(len(X))
    total = np.zeros(len(X))
    for tree in model["trees"]:
        feature, right = np.array(tree["feature"]), np.array(tree["right"])
        threshold = np.array(tree["threshold"], dtype=np.float32)
        node = np.zeros(len(X), dtype=int)
        while (inner := feature[node] >= 0).any():
            f = np.maximum(feature[node], 0)
            left = X[rows, f] <= threshold[node]
            node = np.where(inner, np.where(left, node + 1, right[node]), node)
        total += np.array(tree["value"])[node]
    return total / len(model["trees"])


def export(model: RandomForestClassifier, shots: int) -> dict:
    v2 = json.loads((DATA / "v2.json").read_text(encoding="utf-8"))
    content = {
        "kind": "forest",
        "features": FEATURES,
        "settings": {**SETTINGS, "trees": TREES, "seed": SEED},
        "shots": shots,
        "headers_within": v2["headers_within"],
        "trees": [published_tree(tree) for tree in model.estimators_],
    }
    path = DATA / "v3.json"
    path.write_text(json.dumps(content, separators=(",", ":")) + "\n", encoding="utf-8")
    return content


def by_group(shots: pl.DataFrame, p: np.ndarray, v2: np.ndarray) -> dict:
    """D-038: the gate's difference, v3 minus v2, inside each kind of match and shot."""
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
    difference = losses(p, goal) - losses(v2, goal)
    return {
        name: {
            "shots": int(rows.sum()),
            "v3_minus_v2": mean_interval(difference[rows], matches[rows]),
            "goals_expected_v3": float(p[rows].sum()),
            "goals_expected_v2": float(v2[rows].sum()),
            "goals_scored": int(goal[rows].sum()),
        }
        for name, rows in groups.items()
    }


def update_board(scores: dict, verdict: dict, groups: dict) -> None:
    path = ROOT / "scoreboard" / "versions.json"
    board = json.loads(path.read_text(encoding="utf-8"))
    board["versions"] = [v for v in board["versions"] if v["id"] != "v3"]
    share = scores["gap_closed"]
    board["versions"].append(
        rounded(
            {
                "id": "v3",
                "name": "A random forest of 200 trees, same clues as v2",
                "step": 6,
                "status": "promoted" if verdict["passed"] else "rejected",
                "run": "E037",
                "log_loss": scores["log_loss"],
                "brier": scores["brier"],
                "interval": scores["interval"],
                "gap_closed": share["value"],
                "gap_interval": [share["low"], share["high"]],
                "gate": {"against": "v2", "run": "E037", **verdict},
                # Kinds of shot where v3 is clearly worse than v2 (E038), shown in the Lab.
                "worse_than_v2": [
                    {
                        "group": name,
                        "run": "E038",
                        "shots": g["shots"],
                        "scored": g["goals_scored"],
                        "expected": g["goals_expected_v3"],
                        "expected_by_v2": g["goals_expected_v2"],
                    }
                    for name, g in groups.items()
                    if g["v3_minus_v2"]["low"] > 0
                ],
            },
            5,
        )
    )
    save_json(path, board)


def main() -> None:
    train, validation = load_shots("train"), load_shots("validation")
    model = fit(train)
    published = export(model, len(train))

    goal, matches = validation["goal"].to_numpy(), validation["match_id"].to_numpy()
    p = forest_chances(published, validation)
    direct = model.predict_proba(feature_matrix(validation, FEATURES))[:, 1]
    chances = version_chances(validation)
    statsbomb = load_benchmark("validation")["statsbomb_xg"].to_numpy()
    verdict = gate(p, chances["v2"], goal, matches)
    scores = {
        "largest_gap_to_scikit_learn": float(np.max(np.abs(p - direct))),
        "log_loss": log_loss(p, goal),
        "brier": brier(p, goal),
        "auc": roc_auc(p, goal),
        "interval": score_interval(p, goal, matches),
        "gap_closed": gap_closed(p, chances["v1"], statsbomb, goal, matches),
        "goals_expected": float(p.sum()),
        "goals_scored": int(goal.sum()),
        "file_bytes": (DATA / "v3.json").stat().st_size,
        "nodes": sum(len(t["feature"]) for t in published["trees"]),
    }
    d = verdict["difference"]
    record(
        "E037",
        rounded({**scores, "gate_against_v2": verdict}, 6),
        seed=str(SEED),
        features=", ".join(FEATURES),
        expected_result=EXPECTED,
        model="random forest (scikit-learn), as published in app/data/v3.json",
        parameters=f"{SETTINGS}, {TREES} trees; fit on all training matches",
        metrics=f"largest gap to scikit-learn {scores['largest_gap_to_scikit_learn']:.1e}; "
        f"validation log loss {scores['log_loss']:.4f}; minus v2 {d['value']:.4f} "
        f"({d['low']:.4f} to {d['high']:.4f}), passed {verdict['passed']}",
        conclusion="See D-041 and D-042.",
    )
    groups = by_group(validation, p, chances["v2"])
    record(
        "E038",
        rounded(groups, 6),
        seed=str(SEED),
        features=", ".join(FEATURES),
        expected_result=EXPECTED_GROUPS,
        model="v3 against v2, as published",
        parameters="validation matches, split by competition and kind of shot; intervals by match",
        metrics="v3 minus v2: "
        + ", ".join(
            f"{n} {g['v3_minus_v2']['value']:.4f} "
            f"({g['v3_minus_v2']['low']:.4f} to {g['v3_minus_v2']['high']:.4f})"
            for n, g in groups.items()
        ),
        conclusion="See D-041.",
    )
    update_board(scores, verdict, groups)
    real = pl.read_parquet(DATA_DIR / "three-chances.parquet")
    add_column(ROOT / "reports" / "three-chances.csv", "v3", forest_chances(published, real))
    guesses = forest_chances(published, invented_chances())
    add_column(ROOT / "learn" / "guesses-vs-models.csv", "v3", guesses)
    print(json.dumps(rounded(scores, 6), indent=1), verdict)


if __name__ == "__main__":
    main()
