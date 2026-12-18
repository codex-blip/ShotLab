"""Step 5: how do we prove that one version is better? Run: uv run python -m shotlab.judge

Run shotlab.models.v2 first. The versions judged here are the published ones, read from app/data/,
so we judge exactly what visitors see.

EXPECTED was written before the first run. E028 to E029 use the validation matches, as the
Scoreboard does. E030 is a simulation. E031 uses training matches only.
"""

import json

import numpy as np
import polars as pl

from shotlab.data.load import load_benchmark, load_shots
from shotlab.data.splits import ROOT
from shotlab.evaluation.bootstrap import interval
from shotlab.evaluation.folds import match_folds
from shotlab.evaluation.gate import gate
from shotlab.evaluation.metrics import (
    accuracy,
    average_precision,
    brier,
    log_loss,
    reliability,
    roc_auc,
)
from shotlab.evaluation.tracking import record
from shotlab.explore import rounded
from shotlab.features.shot import feature_matrix
from shotlab.models.logistic import published_chances
from shotlab.models.v0 import save_json
from shotlab.models.zones import square_index
from shotlab.scratch.linear import standardise
from shotlab.scratch.logistic import newton, sigmoid

SEED, FOLDS = 0, 5
AUC_REPEATS = 1000
V2_FEATURES = json.loads((ROOT / "app" / "data" / "v2.json").read_text(encoding="utf-8"))["weights"]
RIDGE = 1e-4  # D-032
# E030: an invented "true" curve with a bend, so that a straight line in log-odds is too simple.
TRUE_LOG_ODDS = (1.2, -0.35, 0.0045)  # start, per metre, per metre squared
SIM_SHOTS, SIM_REPEATS, DEGREES = 600, 200, [1, 2, 3, 5, 8]
SHARES = [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
LEARNING_REPEATS = 3
CURVE_DEGREES = [1, 2, 3, 4, 6]

EXPECTED = {
    "E028": "Never saying goal is right about 89% of the time, the same as v2 at a 50% threshold. "
    "AUC: v1 0.73, v2 0.77, StatsBomb 0.80. Stretching v2's log-odds by 2 keeps its AUC exactly "
    "and makes its log loss clearly worse.",
    "E029": "v2 passes the gate against v0: the interval is entirely below zero.",
    "E030": "With 600 shots, the straight line (degree 1) has the most bias and degree 8 the most "
    "variance. Degree 2 has the smallest total error.",
    "E031": "Log loss still falls between 70% and 100% of the training matches, but by less than "
    "0.001. Extra bends in distance do not help v2: degree 1 or 2 is best.",
}


def version_chances(shots: pl.DataFrame) -> dict[str, np.ndarray]:
    """Every version on these shots, plus the two silly baselines and StatsBomb."""
    data = ROOT / "app" / "data"
    v0 = json.loads((data / "v0.json").read_text(encoding="utf-8"))
    rows = square_index(shots["x"].to_numpy(), shots["y"].to_numpy(), v0["square"])
    chances = {"never a goal": np.zeros(len(shots))}
    chances["v0"] = np.array(v0["rates"])[rows]
    for version in ("v1", "v2"):
        model = json.loads((data / f"{version}.json").read_text(encoding="utf-8"))
        chances[version] = published_chances(model, shots)
    return chances


def auc_interval(p: np.ndarray, goal: np.ndarray, matches: np.ndarray) -> tuple[float, float]:
    """AUC is not a sum over matches, so redraw the matches and compute it again each time."""
    _, which = np.unique(matches, return_inverse=True)
    rows_of = np.split(np.argsort(which, kind="stable"), np.cumsum(np.bincount(which))[:-1])
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(AUC_REPEATS):
        rows = np.concatenate([rows_of[m] for m in rng.integers(0, len(rows_of), len(rows_of))])
        samples.append(roc_auc(p[rows], goal[rows]))
    return interval(np.array(samples))


def scores(validation: pl.DataFrame, chances: dict[str, np.ndarray]) -> dict:
    """E028: every score for every version, and why accuracy and AUC are not enough."""
    goal, matches = validation["goal"].to_numpy(), validation["match_id"].to_numpy()
    z = np.log(chances["v2"] / (1 - chances["v2"]))
    tricks = {"v2 stretched": sigmoid(2 * z), "v2 squashed": sigmoid(0.5 * z)}
    result = {}
    for name, p in {**chances, **tricks}.items():
        row = {
            "accuracy": accuracy(p, goal),
            "log_loss": log_loss(p, goal),
            "brier": brier(p, goal),
            "auc": roc_auc(p, goal),
            "average_precision": average_precision(p, goal),
            "share_said_goal": float(np.mean(p >= 0.5)),
        }
        if name in ("v1", "v2", "statsbomb"):
            row["auc_interval"] = auc_interval(p, goal, matches)
        if name not in ("never a goal",):
            row["reliability"] = reliability(p, goal)
        result[name] = row
    return {"goal_rate": float(goal.mean()), "shots": len(goal), "versions": result}


def bias_and_variance(distances: np.ndarray) -> dict:
    """E030: invent a true curve, draw many small training sets from it, fit every degree."""
    rng = np.random.default_rng(SEED)
    start, per_metre, bend = TRUE_LOG_ODDS
    grid = np.linspace(np.percentile(distances, 2), np.percentile(distances, 98), 60)
    truth = sigmoid(start + per_metre * grid + bend * grid**2)
    predictions = {d: np.empty((SIM_REPEATS, len(grid))) for d in DEGREES}
    for i in range(SIM_REPEATS):
        d = rng.choice(distances, SIM_SHOTS)
        goal = (rng.random(SIM_SHOTS) < sigmoid(start + per_metre * d + bend * d**2)).astype(float)
        for degree in DEGREES:
            X = np.column_stack([d**k for k in range(1, degree + 1)])
            Z, centre, spread = standardise(X)
            curve, _ = newton(Z, goal, 1e-4)
            G = np.column_stack([grid**k for k in range(1, degree + 1)])
            predictions[degree][i] = curve.predict((G - centre) / spread)
    rows = []
    for degree in DEGREES:
        p = predictions[degree]
        bias = float(np.mean((p.mean(axis=0) - truth) ** 2))
        variance = float(np.mean(p.var(axis=0)))
        rows.append(
            {"degree": degree, "bias_squared": bias, "variance": variance, "total": bias + variance}
        )
    return {
        "shots_per_training_set": SIM_SHOTS,
        "training_sets": SIM_REPEATS,
        "grid_metres": [float(grid[0]), float(grid[-1])],
        "degrees": rows,
    }


def held_out_loss(X, goal, folds, keep=None) -> float:
    """Cross-validated log loss; `keep` limits which training shots each fit may use."""
    p = np.empty(len(goal))
    for k in range(FOLDS):
        seen = (folds != k) & (True if keep is None else keep)
        Z, centre, spread = standardise(X[seen])
        p[folds == k] = newton(Z, goal[seen], RIDGE)[0].predict((X[folds == k] - centre) / spread)
    return log_loss(p, goal)


def curves(train: pl.DataFrame) -> dict:
    """E031: does more data help (learning curve), and do extra bends help (validation curve)?"""
    goal, matches = train["goal"].to_numpy(), train["match_id"].to_numpy()
    folds = match_folds(matches, FOLDS, SEED)
    X = feature_matrix(train, list(V2_FEATURES))
    names, which = np.unique(matches, return_inverse=True)
    rng = np.random.default_rng(SEED)
    learning = []
    for share in SHARES:
        losses = []
        for _ in range(LEARNING_REPEATS if share < 1 else 1):
            chosen = rng.random(len(names)) < share
            losses.append(held_out_loss(X, goal, folds, chosen[which]))
        learning.append(
            {
                "share": share,
                "training_matches": int(round(share * len(names) * (FOLDS - 1) / FOLDS)),
                "log_loss": float(np.mean(losses)),
                "spread": float(np.std(losses)),
            }
        )
    distance = X[:, list(V2_FEATURES).index("distance")]
    validation_curve = []
    for degree in CURVE_DEGREES:
        extra = np.column_stack([distance**k for k in range(2, degree + 1)]) if degree > 1 else None
        Xd = X if extra is None else np.column_stack([X, extra])
        validation_curve.append({"degree": degree, "log_loss": held_out_loss(Xd, goal, folds)})
    return {"learning_curve": learning, "validation_curve": validation_curve}


def update_board(gate_result: dict) -> None:
    """Write the gate's verdict into the Scoreboard. v2 goes live only if it passed."""
    path = ROOT / "scoreboard" / "versions.json"
    board = json.loads(path.read_text(encoding="utf-8"))
    for entry in board["versions"]:
        if entry["id"] == "v2":
            entry["status"] = "promoted" if gate_result["passed"] else "rejected"
            entry["gate"] = {"against": "v0", "run": "E029", **rounded(gate_result, 5)}
    save_json(path, board)


def main() -> None:
    validation = load_shots("validation")
    benchmark = load_benchmark("validation")
    assert benchmark["shot_id"].equals(validation["shot_id"])
    chances = version_chances(validation)
    chances["statsbomb"] = benchmark["statsbomb_xg"].to_numpy()
    goal, matches = validation["goal"].to_numpy(), validation["match_id"].to_numpy()
    common = {"seed": str(SEED)}

    found = scores(validation, chances)
    v = found["versions"]
    record(
        "E028",
        rounded(found, 5),
        **common,
        expected_result=EXPECTED["E028"],
        features="published versions",
        model="never a goal, v0, v1, v2, v2 stretched and squashed, StatsBomb",
        parameters=f"validation matches; AUC intervals from {AUC_REPEATS} redraws of matches",
        metrics="accuracy / AUC / log loss: "
        + ", ".join(
            f"{n} {r['accuracy']:.3f} / {r['auc']:.3f} / {r['log_loss']:.4f}" for n, r in v.items()
        ),
        conclusion="Accuracy cannot tell the versions apart, and AUC ignores calibration. "
        "Log loss stays the main score.",
    )
    verdict = gate(chances["v2"], chances["v0"], goal, matches)
    d = verdict["difference"]
    record(
        "E029",
        rounded(verdict, 6),
        **common,
        expected_result=EXPECTED["E029"],
        features="published versions",
        model="v2 against v0",
        parameters="paired log loss, 2000 redraws of whole validation matches",
        metrics=f"v2 minus v0 {d['value']:.4f} ({d['low']:.4f} to {d['high']:.4f}), "
        f"passed {verdict['passed']}",
        conclusion="v2 is promoted." if verdict["passed"] else "v2 is rejected.",
    )
    update_board(verdict)

    train = load_shots("train")
    simulated = bias_and_variance(feature_matrix(train, ["distance"])[:, 0])
    record(
        "E030",
        rounded(simulated, 7),
        **common,
        expected_result=EXPECTED["E030"],
        features="distance and its powers",
        model="logistic regression on simulated shots",
        parameters=f"invented true curve {TRUE_LOG_ODDS}, {SIM_REPEATS} sets of {SIM_SHOTS} shots",
        metrics="bias squared + variance: "
        + ", ".join(
            f"degree {r['degree']} {r['bias_squared']:.5f} + {r['variance']:.5f}"
            for r in simulated["degrees"]
        ),
        conclusion="Simulated data: shows the trade-off, says nothing about real shots.",
    )
    shape = curves(train)
    record(
        "E031",
        rounded(shape, 6),
        **common,
        expected_result=EXPECTED["E031"],
        features="v2's features; for the validation curve also distance to the power 2 to 6",
        model="logistic regression",
        parameters=f"ridge {RIDGE}, 5 folds of whole matches, shares {SHARES}",
        metrics="cv log loss by share of matches: "
        + ", ".join(f"{r['share']}: {r['log_loss']:.4f}" for r in shape["learning_curve"])
        + "; by degree: "
        + ", ".join(f"{r['degree']}: {r['log_loss']:.5f}" for r in shape["validation_curve"]),
        conclusion="See D-037.",
    )
    for part in (found, verdict, simulated, shape):
        print(json.dumps(rounded({k: v for k, v in part.items()}, 5), indent=1)[:4000])


if __name__ == "__main__":
    main()
