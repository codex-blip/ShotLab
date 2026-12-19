"""Step 7: what if each tree fixes the last one's mistakes?

Run: uv run python -m shotlab.models.boosted

Same seven clues as v2 and v3, so that only the kind of model changes. E039 shows that our own
booster (src/shotlab/scratch/boost.py) gives the same chances as XGBoost's exact method. After that
the library does all the work: the setting searches and the candidate that faces the gate. The
owner asked on 2026-12-19 to stop building models from scratch (D-044).

Settings are chosen on training matches with grouped cross-validation. Validation is used once,
in E042, with the group check of D-043.

EXPECTED was written before the first run. E042's text was changed before E042 ever ran, when the
candidate became XGBoost instead of our booster.
"""

import json
import time

import numpy as np
import xgboost as xgb

from shotlab.data.load import load_benchmark, load_shots
from shotlab.data.splits import ROOT
from shotlab.evaluation.folds import match_folds
from shotlab.evaluation.gate import gate, kinds_of_shot
from shotlab.evaluation.metrics import brier, log_loss, roc_auc
from shotlab.evaluation.tracking import record
from shotlab.explore import rounded
from shotlab.features.shot import feature_matrix
from shotlab.judge import version_chances
from shotlab.models.v0 import save_json, score_interval
from shotlab.models.v2 import gap_closed
from shotlab.models.v3 import forest_chances
from shotlab.scratch.boost import Settings, boost  # only for the check, E039

SEED, FOLDS = 0, 5
FEATURES = list(
    json.loads((ROOT / "app" / "data" / "v2.json").read_text(encoding="utf-8"))["weights"]
)
BASE = {"eta": 0.1, "max_depth": 3, "reg_lambda": 1.0, "gamma": 0.0, "min_child_weight": 1.0}
ROUNDS = {0.3: 150, 0.1: 500, 0.03: 1500}
SWEEPS = {
    "eta": [0.3, 0.1, 0.03],
    "max_depth": [1, 2, 3, 4, 6, 8],
    "reg_lambda": [0.0, 1.0, 10.0, 100.0],
    "gamma": [0.0, 0.5, 2.0, 5.0],
    "min_child_weight": [1.0, 5.0, 20.0, 50.0],
    "subsample": [1.0, 0.8, 0.5],
    "colsample_bytree": [1.0, 0.6],
    "monotone": ["none", "distance down, angle up"],
}
KNOBS = tuple(SWEEPS)

EXPECTED = {
    "E039": "Our booster and XGBoost's exact method give the same chance to within 0.000001 on "
    "real training shots (float32 clues, 30 rounds, depth 4).",
    "E040": "With eta 1 and depth 10, the held-out log loss is best after 1 or 2 rounds and climbs "
    "above 0.35 within 50 rounds, while the training loss falls below 0.15. With eta 0.1 and depth "
    "3 the held-out loss keeps falling for hundreds of rounds.",
    "E041": "Best around eta 0.1 or 0.03 and depth 3 or 4, with 300 to 800 rounds. Lambda, gamma "
    "and min_child_weight each move the score by less than 0.0005. Subsampling helps by about "
    "0.0002. Monotone constraints cost less than 0.0002. Best cross-validated log loss about "
    "0.2735, level with v2 and the forest.",
    "E042": "XGBoost beats v3 by less than 0.001 and the interval includes zero, so it is "
    "rejected. It is no longer clearly worse than v2 on free kicks.",
}


def xgb_params(settings: dict) -> dict:
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "exact",
        "base_score": 0.5,
        "seed": SEED,
        "nthread": 4,
    }
    for name, value in settings.items():
        if name == "monotone":
            if value != "none":
                signs = {"distance": -1, "angle": 1}
                params["monotone_constraints"] = (
                    "(" + ",".join(str(signs.get(f, 0)) for f in FEATURES) + ")"
                )
        else:
            params[name] = value
    return params


def fit(X, goal, chosen: dict) -> xgb.Booster:
    """The candidate: chosen settings and rounds, all training matches."""
    return xgb.train(xgb_params(chosen["settings"]), xgb.DMatrix(X, label=goal), chosen["rounds"])


def cv_curve(X, goal, folds, settings: dict, rounds: int) -> np.ndarray:
    """Held-out log loss after every round, per shot, over the 5 folds of training matches."""
    total = np.zeros(rounds)
    for k in range(FOLDS):
        train = xgb.DMatrix(X[folds != k], label=goal[folds != k])
        held = xgb.DMatrix(X[folds == k], label=goal[folds == k])
        history = {}
        xgb.train(
            xgb_params(settings),
            train,
            num_boost_round=rounds,
            evals=[(held, "held")],
            evals_result=history,
            verbose_eval=False,
        )
        total += np.array(history["held"]["logloss"]) * np.sum(folds == k)
    return total / len(goal)


def check(X, goal) -> dict:
    """E039: our booster against XGBoost exact, on real shots."""
    s = Settings(rounds=30, max_depth=4, eta=0.3)
    start = time.perf_counter()
    ours = boost(X, goal, s).predict(X)
    our_seconds = time.perf_counter() - start
    start = time.perf_counter()
    model = xgb.train(
        xgb_params({"max_depth": 4, "eta": 0.3}), xgb.DMatrix(X, label=goal), num_boost_round=30
    )
    their_seconds = time.perf_counter() - start
    theirs = model.predict(xgb.DMatrix(X))
    return {
        "settings": "30 rounds, max_depth 4, eta 0.3, lambda 1, base_score 0.5",
        "shots": len(goal),
        "largest_gap": float(np.max(np.abs(ours - theirs))),
        "seconds": {"ours": our_seconds, "xgboost": their_seconds},
    }


def break_it(X, goal, folds) -> dict:
    """E040: learning rate 1 with deep trees, against eta 0.1 with shallow trees, on fold 0."""
    train = xgb.DMatrix(X[folds != 0], label=goal[folds != 0])
    held = xgb.DMatrix(X[folds == 0], label=goal[folds == 0])
    out = {}
    for name, settings, rounds in [
        ("eta 1, depth 10", {"eta": 1.0, "max_depth": 10}, 50),
        ("eta 0.1, depth 3", {"eta": 0.1, "max_depth": 3}, 500),
    ]:
        history = {}
        xgb.train(
            xgb_params(settings),
            train,
            num_boost_round=rounds,
            evals=[(train, "train"), (held, "held")],
            evals_result=history,
            verbose_eval=False,
        )
        out[name] = {"train": history["train"]["logloss"], "held": history["held"]["logloss"]}
    return out


def sweeps(X, goal, folds) -> dict:
    """E041: change one knob at a time from BASE; the number of rounds is the best on the curve."""
    results = {}
    for knob, values in SWEEPS.items():
        results[knob] = []
        for value in values:
            settings = {**BASE, knob: value}
            curve = cv_curve(X, goal, folds, settings, ROUNDS[settings["eta"]])
            best = int(np.argmin(curve))
            results[knob].append(
                {"value": value, "rounds": best + 1, "log_loss": float(curve[best])}
            )
    base = next(r for r in results["eta"] if r["value"] == BASE["eta"])
    combined = dict(BASE)
    for knob in KNOBS:
        best = min(results[knob], key=lambda r: r["log_loss"])
        if best["log_loss"] < base["log_loss"] - 0.0001:
            combined[knob] = best["value"]
    curve = cv_curve(X, goal, folds, combined, ROUNDS[combined["eta"]])
    together = {"settings": combined, "rounds": int(np.argmin(curve)) + 1}
    together["log_loss"] = float(curve.min())
    chosen = together if together["log_loss"] < base["log_loss"] else {"settings": BASE, **base}
    return {"base": base, "sweeps": results, "combined": together, "chosen": chosen}


def main() -> None:
    train, validation = load_shots("train"), load_shots("validation")
    X, goal = feature_matrix(train, FEATURES).astype(np.float32), train["goal"].to_numpy()
    VX, vgoal = (
        feature_matrix(validation, FEATURES).astype(np.float32),
        validation["goal"].to_numpy(),
    )
    folds = match_folds(train["match_id"].to_numpy(), FOLDS, SEED)
    common = {"seed": str(SEED), "features": ", ".join(FEATURES)}

    same = check(X, goal)
    record(
        "E039",
        rounded(same, 9),
        **common,
        expected_result=EXPECTED["E039"],
        model="our booster and xgboost (tree_method exact)",
        parameters=same["settings"],
        metrics=f"largest gap {same['largest_gap']:.1e} over {same['shots']} training shots",
        conclusion="Our booster is the same algorithm as XGBoost's exact method.",
    )
    broken = break_it(X, goal, folds)
    wild, calm = broken["eta 1, depth 10"], broken["eta 0.1, depth 3"]
    record(
        "E040",
        rounded(broken, 5),
        **common,
        expected_result=EXPECTED["E040"],
        model="xgboost (exact)",
        parameters="eta 1 with max_depth 10 for 50 rounds; eta 0.1 with max_depth 3 for 500; "
        "trained on folds 1-4 of training matches, scored on fold 0",
        metrics=f"eta 1: best held-out {min(wild['held']):.4f} after "
        f"{int(np.argmin(wild['held'])) + 1} rounds, {wild['held'][-1]:.4f} after 50, training "
        f"{wild['train'][-1]:.4f}; eta 0.1: best {min(calm['held']):.4f} after "
        f"{int(np.argmin(calm['held'])) + 1} rounds",
        conclusion="See D-044.",
    )
    searched = sweeps(X, goal, folds)
    chosen = searched["chosen"]
    record(
        "E041",
        rounded(searched, 6),
        **common,
        expected_result=EXPECTED["E041"],
        model="xgboost (exact)",
        parameters=f"one knob at a time from {BASE}: {SWEEPS}",
        metrics="best per knob: "
        + ", ".join(
            f"{knob} {best['value']} ({best['log_loss']:.5f})"
            for knob, best in (
                (k, min(v, key=lambda r: r["log_loss"])) for k, v in searched["sweeps"].items()
            )
        )
        + f"; base {searched['base']['log_loss']:.5f}; chosen {chosen['settings']} with "
        f"{chosen['rounds']} rounds, {chosen['log_loss']:.5f}",
        conclusion="See D-044.",
    )

    model = fit(X, goal, chosen)
    p = model.predict(xgb.DMatrix(VX))
    chances = version_chances(validation)
    v3 = json.loads((ROOT / "app" / "data" / "v3.json").read_text(encoding="utf-8"))
    chances["v3"] = forest_chances(v3, validation)
    statsbomb = load_benchmark("validation")["statsbomb_xg"].to_numpy()
    matches = validation["match_id"].to_numpy()
    verdict = gate(p, chances["v3"], vgoal, matches, kinds_of_shot(validation))
    against_v2 = gate(p, chances["v2"], vgoal, matches, kinds_of_shot(validation))
    result = {
        "settings": {**chosen["settings"], "rounds": chosen["rounds"]},
        "log_loss": {
            "v2": log_loss(chances["v2"], vgoal),
            "v3": log_loss(chances["v3"], vgoal),
            "boosted": log_loss(p, vgoal),
            "statsbomb": log_loss(statsbomb, vgoal),
        },
        "auc": {"v3": roc_auc(chances["v3"], vgoal), "boosted": roc_auc(p, vgoal)},
        "brier": brier(p, vgoal),
        "gap_closed": gap_closed(p, chances["v1"], statsbomb, vgoal, matches),
        "goals_expected": float(p.sum()),
        "goals_scored": int(vgoal.sum()),
        "gate_against_v3": verdict,
        "against_v2": against_v2,
        "nodes": int(sum(tree.count("\n") for tree in model.get_dump())),
    }
    d = verdict["difference"]
    record(
        "E042",
        rounded(result, 6),
        **common,
        expected_result=EXPECTED["E042"],
        model="xgboost (exact) against v3, with the group check (D-043)",
        parameters=f"{result['settings']}; fit on all training matches",
        metrics=f"validation log loss {result['log_loss']['boosted']:.4f} against v3 "
        f"{result['log_loss']['v3']:.4f}; minus v3 {d['value']:.4f} ({d['low']:.4f} to "
        f"{d['high']:.4f}); clearly worse in {verdict['clearly_worse_in'] or 'none'}; passed "
        f"{verdict['passed']}",
        conclusion="See D-045.",
    )
    print(json.dumps(rounded({"check": same, "search": searched, "result": result}, 5))[:5000])


def board() -> None:
    """Put the Step 7 candidate on the Scoreboard with its verdict (E042), passed or not.

    Run: uv run python -m shotlab.models.boosted board
    """
    run = json.loads((ROOT / "reports" / "runs" / "E042.json").read_text(encoding="utf-8"))
    found = run["details"]
    settings = dict(found["settings"])
    rounds = settings.pop("rounds")
    train, validation = load_shots("train"), load_shots("validation")
    X, goal = feature_matrix(train, FEATURES).astype(np.float32), train["goal"].to_numpy()
    VX = feature_matrix(validation, FEATURES).astype(np.float32)
    vgoal, matches = validation["goal"].to_numpy(), validation["match_id"].to_numpy()
    p = fit(X, goal, {"settings": settings, "rounds": rounds}).predict(xgb.DMatrix(VX))
    if abs(log_loss(p, vgoal) - found["log_loss"]["boosted"]) > 1e-6:
        raise ValueError("The refitted candidate does not repeat E042.")
    verdict = found["gate_against_v3"]
    path = ROOT / "scoreboard" / "versions.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content["versions"] = [v for v in content["versions"] if v["id"] != "boosted"]
    content["versions"].append(
        rounded(
            {
                "id": "boosted",
                "name": "Boosted trees (XGBoost), same clues as v2",
                "step": 7,
                "status": "promoted" if verdict["passed"] else "rejected",
                "run": "E042",
                "log_loss": found["log_loss"]["boosted"],
                "brier": found["brier"],
                "interval": score_interval(p, vgoal, matches),
                "gap_closed": found["gap_closed"]["value"],
                "gap_interval": [found["gap_closed"]["low"], found["gap_closed"]["high"]],
                "gate": {"against": "v3", "run": "E042", **verdict},
            },
            5,
        )
    )
    save_json(path, content)


if __name__ == "__main__":
    import sys

    board() if sys.argv[1:] == ["board"] else main()
