"""v1 and v2 as scikit-learn pipelines: features, then standardising, then logistic regression.

A pipeline learns the averages and spreads from the training shots only, and repeats exactly the
same steps on new shots. Doing that by hand is an easy way to leak.
"""

from functools import partial

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from shotlab.features.shot import feature_matrix


def make_pipeline(names: list[str], ridge: float, shots: int) -> Pipeline:
    """Our penalty is per average shot, scikit-learn's is for the sum: alpha = 2 * shots * ridge.

    In older versions the same setting is called C, and C = 1 / alpha.
    """
    return Pipeline(
        [
            ("features", FunctionTransformer(partial(feature_matrix, names=names))),
            ("standardise", StandardScaler()),
            ("curve", LogisticRegression(alpha=2 * shots * ridge, tol=1e-8, max_iter=1000)),
        ]
    )


def fit_pipeline(shots: pl.DataFrame, names: list[str], ridge: float) -> Pipeline:
    return make_pipeline(names, ridge, len(shots)).fit(shots, shots["goal"].to_numpy())


def predict(model: Pipeline, shots: pl.DataFrame) -> np.ndarray:
    return model.predict_proba(shots)[:, 1]


def plain_weights(model: Pipeline) -> tuple[float, np.ndarray]:
    """The same curve in real units, such as per metre, instead of per standard deviation."""
    scale, curve = model["standardise"], model["curve"]
    coef = curve.coef_[0] / scale.scale_
    return float(curve.intercept_[0] - scale.mean_ @ coef), coef


def published_chances(model: dict, shots: pl.DataFrame) -> np.ndarray:
    """Chances from the weights the app uses (app/data/v1.json, v2.json): what visitors see."""
    names = list(model["weights"])
    weights = np.array([model["weights"][n] for n in names])
    z = model["start"] + feature_matrix(shots, names) @ weights
    return 1 / (1 + np.exp(-z))
