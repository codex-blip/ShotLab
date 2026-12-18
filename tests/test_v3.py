"""The published forest must give exactly scikit-learn's chances."""

import json

import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestClassifier

from shotlab.data.splits import ROOT
from shotlab.features.shot import feature_matrix
from shotlab.models.v3 import at_or_below, forest_chances, published_tree, short


def test_the_float32_threshold_gives_the_same_answers():
    rng = np.random.default_rng(0)
    threshold = rng.uniform(0, 40, 1000)
    clue = rng.uniform(0, 40, 1000).astype(np.float32)
    clue[:20] = threshold[:20].astype(np.float32)  # right at the edge
    t32 = at_or_below(threshold)
    assert np.array_equal(clue <= threshold, clue <= t32)
    assert all(np.float32(short(v)) == v for v in t32)


def test_published_trees_give_scikit_learns_chances():
    rng = np.random.default_rng(1)
    n = 3000
    shots = pl.DataFrame(
        {
            "x": rng.uniform(60, 120, n),
            "y": rng.uniform(0, 80, n),
            "body_part": rng.choice(["Head", "Right Foot"], n),
            "shot_type": rng.choice(["Open Play", "Free Kick"], n, p=[0.9, 0.1]),
            "first_time": rng.random(n) < 0.3,
            "play_pattern": rng.choice(["Regular Play", "From Counter"], n),
            "aerial_won": rng.random(n) < 0.1,
        }
    )
    names = ["distance", "angle", "header", "free_kick", "first_time", "counter", "aerial_won"]
    X = feature_matrix(shots, names)
    goal = (rng.random(n) < 1 / (1 + np.exp(0.15 * X[:, 0] - 0.5))).astype(int)
    model = RandomForestClassifier(20, min_samples_leaf=10, max_features=3, random_state=0)
    model.fit(X, goal)
    published = {"features": names, "trees": [published_tree(t) for t in model.estimators_]}
    assert np.allclose(forest_chances(published, shots), model.predict_proba(X)[:, 1], atol=1e-6)


def test_the_live_forest_file_is_complete():
    model = json.loads((ROOT / "app" / "data" / "v3.json").read_text(encoding="utf-8"))
    assert model["kind"] == "forest" and len(model["trees"]) == model["settings"]["trees"]
    for tree in model["trees"]:
        sizes = {len(tree[k]) for k in ("feature", "threshold", "right", "value")}
        assert len(sizes) == 1
        leaves = np.array(tree["feature"]) < 0
        assert all(0 <= v <= 1 for v in np.array(tree["value"])[leaves])
