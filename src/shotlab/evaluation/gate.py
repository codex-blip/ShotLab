"""The promotion gate: a new version goes live only if it is clearly better on the same matches.

Rule (plan, section 1): the new version's log loss is lower, and the 95% interval of the paired
difference, redrawing whole matches, lies entirely below zero.

Paired means: both versions are scored on the very same shots, and we look at the difference shot
by shot. Hard matches hurt both versions, so that part cancels, and the interval gets much narrower
than the intervals of the two scores on their own.

From Step 7 (D-043) a version also fails if it is clearly worse (whole interval above zero) inside
one of the kinds of shot that `kinds_of_shot` names.
"""

import numpy as np
import polars as pl

from shotlab.data.download import MATCHES_PATH
from shotlab.evaluation.bootstrap import mean_interval
from shotlab.evaluation.metrics import losses


def paired_difference(
    new: np.ndarray, old: np.ndarray, goal: np.ndarray, matches: np.ndarray, seed: int = 0
) -> dict:
    """New log loss minus old, shot by shot, averaged, with a 95% interval by match."""
    return mean_interval(losses(new, goal) - losses(old, goal), matches, seed=seed)


def kinds_of_shot(shots: pl.DataFrame) -> dict[str, np.ndarray]:
    """The five groups of D-038 and D-043, as yes/no masks over the shots."""
    competition = shots.join(
        pl.read_parquet(MATCHES_PATH).select("match_id", "competition"),
        on="match_id",
        how="left",
        maintain_order="left",
    )["competition"].to_numpy()
    la_liga, leverkusen = competition == "La Liga", competition == "1. Bundesliga"
    return {
        "World Cups and Euros": ~la_liga & ~leverkusen,
        "Bundesliga (Leverkusen)": leverkusen,
        "La Liga (Barcelona)": la_liga,
        "headers": (shots["body_part"] == "Head").to_numpy(),
        "direct free kicks": (shots["shot_type"] == "Free Kick").to_numpy(),
    }


def gate(
    new: np.ndarray,
    old: np.ndarray,
    goal: np.ndarray,
    matches: np.ndarray,
    groups: dict[str, np.ndarray] | None = None,
) -> dict:
    """Better overall, with the whole interval below zero, and (if groups are given) clearly
    worse in none of them."""
    difference = paired_difference(new, old, goal, matches)
    passed = difference["value"] < 0 and difference["high"] < 0
    result = {"difference": difference, "passed": bool(passed)}
    if groups is not None:
        parts = {
            name: paired_difference(new[rows], old[rows], goal[rows], matches[rows])
            for name, rows in groups.items()
        }
        worse = [name for name, part in parts.items() if part["low"] > 0]
        result.update(groups=parts, clearly_worse_in=worse, passed=bool(passed and not worse))
    return result
