"""Step 6: what can a straight line not see? Run: uv run python -m shotlab.models.forest

Same seven features as v2, so that only the kind of model changes. scikit-learn grows the trees for
the searches, because it is fast; our own tree from scratch is checked against it (E032).
Everything is chosen on training matches. The validation matches are used in E032 and E036.

EXPECTED was written before the first run.
"""

import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from shotlab.data.load import load_benchmark, load_shots
from shotlab.data.splits import ROOT
from shotlab.evaluation.bootstrap import mean_interval
from shotlab.evaluation.folds import match_folds
from shotlab.evaluation.gate import gate
from shotlab.evaluation.metrics import log_loss, losses, roc_auc
from shotlab.evaluation.tracking import record
from shotlab.explore import rounded
from shotlab.features.shot import feature_matrix
from shotlab.judge import version_chances
from shotlab.models.v0 import save_json
from shotlab.models.v2 import gap_closed
from shotlab.scratch.tree import grow

SEED, FOLDS = 0, 5
FEATURES = list(
    json.loads((ROOT / "app" / "data" / "v2.json").read_text(encoding="utf-8"))["weights"]
)
DEPTHS = [1, 2, 4, 6, 8, 10, 14, 20, None]
TREE_GRID = {"max_depth": [4, 6, 8, 10], "min_samples_leaf": [50, 100, 200, 400]}
FOREST_GRID = {"max_features": [1, 2, 3, len(FEATURES)], "min_samples_leaf": [25, 50, 100, 200]}
TREES = 200
TREE_COUNTS = [1, 5, 10, 25, 50, 100, 200]

EXPECTED = {
    "E032": "Our tree and scikit-learn's give the same chance to more than 99% of validation "
    "shots, and their AUCs differ by less than 0.005. Any difference comes from tied splits.",
    "E033": "A tree grown until every leaf is pure scores almost 0 on its own shots and worse than "
    "0.4 on other matches. The best single tree is still worse than v2 (0.2736).",
    "E034": "The best forest looks at 2 or 3 features per question with leaves of 50 to 100 shots, "
    "and beats v2 by about 0.001 in cross-validation. Out-of-bag log loss is within 0.001 of "
    "cross-validation. Fewer features per question make the trees less alike.",
    "E035": "Impurity importance gives a random number column a clear share (more than 5%). "
    "Permutation importance gives it about nothing. Distance is first in both.",
    "E036": "On validation the forest is better than v2 by about 0.001, but the interval includes "
    "zero, so it is rejected.",
}


def cross_validated(make, X, goal, folds) -> np.ndarray:
    p = np.empty(len(goal))
    for k in range(FOLDS):
        model = make().fit(X[folds != k], goal[folds != k])
        p[folds == k] = model.predict_proba(X[folds == k])[:, 1]
    return p


def make_forest(trees: int = TREES, **settings) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=trees, random_state=SEED, n_jobs=-1, **settings)


def our_tree_check(X, goal, VX, vgoal) -> dict:
    """E032: same settings, our tree and scikit-learn's, scored on validation."""
    X32, VX32 = X.astype(np.float32).astype(float), VX.astype(np.float32).astype(float)
    ours = grow(X32, goal, max_depth=8, min_leaf=100).predict(VX32)
    theirs = (
        DecisionTreeClassifier(max_depth=8, min_samples_leaf=100, random_state=SEED)
        .fit(X32, goal)
        .predict_proba(VX32)[:, 1]
    )
    return {
        "settings": "gini, max_depth 8, min_samples_leaf 100",
        "same_chance": float(np.mean(np.abs(ours - theirs) < 1e-12)),
        "auc": {"ours": roc_auc(ours, vgoal), "scikit_learn": roc_auc(theirs, vgoal)},
        "log_loss": {"ours": log_loss(ours, vgoal), "scikit_learn": log_loss(theirs, vgoal)},
    }


def single_trees(X, goal, folds) -> tuple[dict, dict]:
    """E033: grow deeper and deeper, then search for the best single tree."""
    overfit = []
    for depth in DEPTHS:
        model = DecisionTreeClassifier(max_depth=depth, random_state=SEED).fit(X, goal)
        held = cross_validated(
            lambda d=depth: DecisionTreeClassifier(max_depth=d, random_state=SEED), X, goal, folds
        )
        overfit.append(
            {
                "max_depth": depth,
                "leaves": int(model.get_n_leaves()),
                "own_shots": log_loss(model.predict_proba(X)[:, 1], goal),
                "other_matches": log_loss(held, goal),
                "chances_of_exactly_0_or_1": float(np.mean((held == 0) | (held == 1))),
            }
        )
    search = []
    for depth in TREE_GRID["max_depth"]:
        for leaf in TREE_GRID["min_samples_leaf"]:
            held = cross_validated(
                lambda d=depth, m=leaf: DecisionTreeClassifier(
                    max_depth=d, min_samples_leaf=m, random_state=SEED
                ),
                X,
                goal,
                folds,
            )
            search.append(
                {"max_depth": depth, "min_samples_leaf": leaf, "log_loss": log_loss(held, goal)}
            )
    best = min(search, key=lambda r: r["log_loss"])
    return {"growing": overfit, "search": search, "best": best}, best


def forests(X, goal, folds) -> tuple[dict, dict]:
    """E034: how many features per question, how big the leaves, and how many trees."""
    search = []
    for features in FOREST_GRID["max_features"]:
        for leaf in FOREST_GRID["min_samples_leaf"]:
            held = cross_validated(
                lambda f=features, m=leaf: make_forest(max_features=f, min_samples_leaf=m),
                X,
                goal,
                folds,
            )
            search.append(
                {
                    "max_features": features,
                    "min_samples_leaf": leaf,
                    "log_loss": log_loss(held, goal),
                }
            )
    best = min(search, key=lambda r: r["log_loss"])
    settings = {k: best[k] for k in ("max_features", "min_samples_leaf")}

    whole = make_forest(oob_score=True, **settings).fit(X, goal)
    out_of_bag = whole.oob_decision_function_[:, 1]
    held_tree = {}
    for count in TREE_COUNTS:
        held_tree[str(count)] = log_loss(
            cross_validated(
                lambda c=count: make_forest(c, **settings),
                X,
                goal,
                folds,
            ),
            goal,
        )
    alike = {}
    for features in FOREST_GRID["max_features"]:
        leaf = settings["min_samples_leaf"]
        trees = make_forest(30, max_features=features, min_samples_leaf=leaf)
        trees.fit(X[folds != 0], goal[folds != 0])
        p = np.array([t.predict_proba(X[folds == 0])[:, 1] for t in trees.estimators_])
        r = np.corrcoef(p)
        alike[str(features)] = float(r[np.triu_indices(len(p), 1)].mean())
    return {
        "search": search,
        "best": best,
        "out_of_bag_log_loss": log_loss(out_of_bag, goal),
        "cross_validated_log_loss_by_trees": held_tree,
        "correlation_between_trees_by_max_features": alike,
    }, settings


def importances(X, goal, folds, settings) -> dict:
    """E035: impurity importance against permutation importance, with two random decoys."""
    rng = np.random.default_rng(SEED)
    names = [*FEATURES, "random number", "random yes/no"]
    Xd = np.column_stack([X, rng.random(len(goal)), rng.integers(0, 2, len(goal))])
    impurity = np.zeros(len(names))
    permutation = np.zeros(len(names))
    matches_loss = []
    for k in range(FOLDS):
        model = make_forest(**settings).fit(Xd[folds != k], goal[folds != k])
        impurity += model.feature_importances_ / FOLDS
        held = Xd[folds == k]
        base = log_loss(model.predict_proba(held)[:, 1], goal[folds == k])
        for j in range(len(names)):
            shuffled = held.copy()
            shuffled[:, j] = rng.permutation(shuffled[:, j])
            permutation[j] += (
                log_loss(model.predict_proba(shuffled)[:, 1], goal[folds == k]) - base
            ) / FOLDS
        matches_loss.append(base)
    return {
        "impurity_share": dict(zip(names, impurity.tolist(), strict=True)),
        "permutation_log_loss_increase": dict(zip(names, permutation.tolist(), strict=True)),
    }


def pitch_maps(models: dict) -> None:
    """Chances on a grid of the attacking half, foot after a touch, open play.

    Saved to app/data/maps.json for the Lab's pitch maps.
    """
    import polars as pl

    back = np.arange(0.5, 40, 1.0)
    side = np.arange(0.5, 80, 1.0)
    bb, ss = np.meshgrid(back, side, indexing="ij")
    spots = pl.DataFrame(
        {
            "x": 120 - bb.ravel(),
            "y": ss.ravel(),
            "body_part": "Right Foot",
            "shot_type": "Open Play",
            "first_time": False,
            "play_pattern": "Regular Play",
            "aerial_won": False,
        }
    )
    X = feature_matrix(spots, FEATURES)
    content = {"rows": len(back), "columns": len(side), "unit": 1.0, "maps": {}}
    for name, predict in models.items():
        content["maps"][name] = np.round(predict(X, spots), 4).reshape(bb.shape).tolist()
    save_json(ROOT / "app" / "data" / "maps.json", content)


def main() -> None:
    train, validation = load_shots("train"), load_shots("validation")
    X, goal = feature_matrix(train, FEATURES), train["goal"].to_numpy()
    VX, vgoal = feature_matrix(validation, FEATURES), validation["goal"].to_numpy()
    folds = match_folds(train["match_id"].to_numpy(), FOLDS, SEED)
    common = {"seed": str(SEED), "features": ", ".join(FEATURES)}

    check = our_tree_check(X, goal, VX, vgoal)
    record(
        "E032",
        rounded(check, 6),
        **common,
        expected_result=EXPECTED["E032"],
        model="decision tree, ours and scikit-learn's",
        parameters=check["settings"],
        metrics=f"same chance for {check['same_chance']:.2%} of validation shots; AUC ours "
        f"{check['auc']['ours']:.4f}, scikit-learn {check['auc']['scikit_learn']:.4f}",
        conclusion="Our tree is the same algorithm. Ties are broken differently.",
    )
    trees, best_tree = single_trees(X, goal, folds)
    record(
        "E033",
        rounded(trees, 6),
        **common,
        expected_result=EXPECTED["E033"],
        model="decision tree (scikit-learn)",
        parameters=f"max_depth {DEPTHS}; then grid {TREE_GRID}",
        metrics="own shots / other matches by depth: "
        + ", ".join(
            f"{r['max_depth']}: {r['own_shots']:.3f} / {r['other_matches']:.3f}"
            for r in trees["growing"]
        )
        + f"; best tree {best_tree['log_loss']:.4f}",
        conclusion="See D-039.",
    )
    grown, settings = forests(X, goal, folds)
    record(
        "E034",
        rounded(grown, 6),
        **common,
        expected_result=EXPECTED["E034"],
        model="random forest (scikit-learn)",
        parameters=f"{TREES} trees, grid {FOREST_GRID}",
        metrics=f"best cv log loss {grown['best']['log_loss']:.5f} with {settings}; "
        f"out-of-bag {grown['out_of_bag_log_loss']:.5f}",
        conclusion="See D-039.",
    )
    found = importances(X, goal, folds, settings)
    record(
        "E035",
        rounded(found, 6),
        **common,
        expected_result=EXPECTED["E035"],
        model="random forest (scikit-learn)",
        parameters=f"{settings}, plus a random number and a random yes/no column",
        metrics="impurity share / permutation increase: "
        + ", ".join(
            f"{n} {share:.3f} / {found['permutation_log_loss_increase'][n]:.5f}"
            for n, share in found["impurity_share"].items()
        ),
        conclusion="See D-040.",
    )

    tree_settings = {k: best_tree[k] for k in ("max_depth", "min_samples_leaf")}
    tree = DecisionTreeClassifier(random_state=SEED, **tree_settings).fit(X, goal)
    forest_model = make_forest(**settings).fit(X, goal)
    chances = version_chances(validation)
    chances["tree"] = tree.predict_proba(VX)[:, 1]
    chances["forest"] = forest_model.predict_proba(VX)[:, 1]
    chances["statsbomb"] = load_benchmark("validation")["statsbomb_xg"].to_numpy()
    matches = validation["match_id"].to_numpy()
    verdict = gate(chances["forest"], chances["v2"], vgoal, matches)
    result = {
        "log_loss": {n: log_loss(p, vgoal) for n, p in chances.items() if n != "never a goal"},
        "auc": {n: roc_auc(p, vgoal) for n, p in chances.items() if n != "never a goal"},
        "gap_closed": {
            n: gap_closed(chances[n], chances["v1"], chances["statsbomb"], vgoal, matches)
            for n in ("v2", "tree", "forest")
        },
        "tree_minus_v2": mean_interval(
            losses(chances["tree"], vgoal) - losses(chances["v2"], vgoal), matches
        ),
        "gate_forest_against_v2": verdict,
        "tree_settings": tree_settings,
        "forest_settings": settings,
    }
    d = verdict["difference"]
    record(
        "E036",
        rounded(result, 6),
        **common,
        expected_result=EXPECTED["E036"],
        model="best tree and best forest against v2",
        parameters=f"tree {tree_settings}; forest {settings}, {TREES} trees; "
        "fit on all training matches",
        metrics=f"validation log loss tree {result['log_loss']['tree']:.4f}, forest "
        f"{result['log_loss']['forest']:.4f}, v2 {result['log_loss']['v2']:.4f}; "
        f"forest minus v2 {d['value']:.4f} ({d['low']:.4f} to {d['high']:.4f}), "
        f"passed {verdict['passed']}",
        conclusion="See D-041.",
    )
    v2 = json.loads((ROOT / "app" / "data" / "v2.json").read_text(encoding="utf-8"))
    from shotlab.models.logistic import published_chances

    pitch_maps(
        {
            "v2": lambda X_, spots: published_chances(v2, spots),
            "tree": lambda X_, spots: tree.predict_proba(X_)[:, 1],
            "forest": lambda X_, spots: forest_model.predict_proba(X_)[:, 1],
        }
    )
    print(
        json.dumps(
            rounded(
                {
                    "check": check,
                    "best_tree": best_tree,
                    "forest": grown,
                    "importance": found,
                    "result": result,
                },
                4,
            ),
            indent=1,
        )[:6000]
    )


if __name__ == "__main__":
    main()
