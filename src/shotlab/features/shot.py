"""Simple facts about a shot, as numbers a model can use. All are known before the strike.

Yes/no facts become 1 or 0. `app/model.js` computes the same numbers in the browser, and
tests/test_app_model.py checks that both agree.
"""

from collections.abc import Callable

import numpy as np
import polars as pl

from shotlab.features.geometry import goal_angle, metres


def _distance(shots: pl.DataFrame) -> np.ndarray:
    return metres(shots["x"].to_numpy(), shots["y"].to_numpy())


def _angle(shots: pl.DataFrame) -> np.ndarray:
    return goal_angle(shots["x"].to_numpy(), shots["y"].to_numpy())


def _is(column: str, value: str | bool) -> Callable[[pl.DataFrame], np.ndarray]:
    return lambda shots: (shots[column] == value).to_numpy().astype(float)


_header = _is("body_part", "Head")

FEATURES: dict[str, Callable[[pl.DataFrame], np.ndarray]] = {
    "distance": _distance,  # metres to the middle of the goal
    "angle": _angle,  # how wide the goal looks, in degrees
    "header": _header,
    # Extra metres count only for headers, so headers get their own effect of distance (D-018).
    "header_distance": lambda shots: _header(shots) * _distance(shots),
    "free_kick": _is("shot_type", "Free Kick"),  # struck directly
    "first_time": _is("first_time", True),  # no touch to control the ball first
    "counter": _is("play_pattern", "From Counter"),
    "aerial_won": _is("aerial_won", True),
    "dribble": _is("follows_dribble", True),
}


def feature_matrix(shots: pl.DataFrame, names: list[str]) -> np.ndarray:
    """One row per shot, one column per named feature."""
    return np.column_stack([FEATURES[name](shots) for name in names])
